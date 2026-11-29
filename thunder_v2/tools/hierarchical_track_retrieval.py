"""Train balanced semantic and popularity-matched track retrieval hierarchies."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

from evaluate_privileged_rank_distillation import DEV, RESERVE, VAL
from privileged_rank_distillation import guarded_device, row_digest, seed_matrix
from tail_ceiling import WEIGHTS, load


FIT = np.r_[10_000:50_000, 80_000:110_000]
PANELS = {"development": DEV, "validation": VAL, "reserve": RESERVE}
SEED = 20271
ARMS = ("semantic", "shuffled")
SOURCES = ["https://proceedings.neurips.cc/paper_files/paper/2023/hash/20dcab0f14046a5c6b02b61da9f13229-Abstract.html",
           "https://arxiv.org/abs/1801.02294"]
POSITIVE_LIMIT = 6
WIDTH = 120


def lexicographic_tree(vocabulary, code, counts, groups, leaves):
    order = np.lexsort((vocabulary, -counts[vocabulary], code[vocabulary]))
    semantic = order.reshape(groups, leaves).astype(np.int32)
    bins = np.floor(np.log2(counts[vocabulary])).astype(np.int32)
    matching = bins[semantic.ravel()]
    shuffled = semantic.ravel().copy()
    random = np.random.default_rng(SEED + 7)
    for band in np.unique(matching):
        selection = matching == band
        shuffled[selection] = random.permutation(shuffled[selection])
    shuffled = shuffled.reshape(semantic.shape)
    if not np.array_equal(bins[semantic], bins[shuffled]) or np.array_equal(semantic, shuffled):
        raise ValueError("The control must preserve each bucket's popularity histogram and change the tree.")
    return semantic, shuffled


class Catalog:
    def __init__(self, root, paths, device):
        self.root, self.device = root, device
        self.metadata_size = pq.ParquetFile(root / "proc/track_text.parquet").metadata.num_rows
        self.tracks = paths["vocabulary"]
        self.trees = {name: paths[name] for name in ARMS}
        total = len(self.tracks)
        if len(np.unique(self.tracks)) != total or self.tracks.min() < 0 or self.tracks.max() >= self.metadata_size:
            raise ValueError("Only distinct tracks in official metadata may appear in this hierarchy.")
        if any(x.ndim != 2 or x.size != total or not np.array_equal(np.sort(x.ravel()), np.arange(total)) for x in self.trees.values()):
            raise ValueError("Every official candidate in the vocabulary must appear in exactly one leaf of each arm.")
        self.inverse = np.full(self.metadata_size, -1, dtype=np.int32)
        self.inverse[self.tracks] = np.arange(total, dtype=np.int32)
        item = load(root, "nn/out_v2/item_emb.npy")
        bias = load(root, "nn/out_v2/item_bias.npy")
        if item.shape != (len(bias), 512) or len(bias) < self.metadata_size:
            raise ValueError("The B+C embedding table does not align with metadata.")
        self.item = torch.as_tensor(item[self.tracks], dtype=torch.float16, device=device)
        self.bias = torch.as_tensor(bias[self.tracks], dtype=torch.float32, device=device)
        self.seed = load(root, "proc/collab_i8.npy")
        self.scale = load(root, "proc/collab_scale.npy")

    @classmethod
    def train(cls, args, device):
        size = pq.ParquetFile(args.root / "proc/track_text.parquet").metadata.num_rows
        code = np.load(args.codes, mmap_mode="r", allow_pickle=False)[:size]
        with load(args.root, "feat/item_stats.npz") as archive:
            count = archive["cnt"][:size]
        pool = np.flatnonzero((count > 0) & (code >= 0))
        if len(pool) < args.groups * args.leaves:
            raise ValueError("The training graph does not contain enough eligible semantic tracks.")
        order = np.argsort(-count[pool], kind="stable")[:args.groups * args.leaves]
        vocabulary = pool[order].astype(np.int32)
        a, b = lexicographic_tree(vocabulary, code, count, args.groups, args.leaves)
        parts = {"vocabulary": vocabulary, "semantic": a, "shuffled": b}
        np.savez_compressed(args.output / "hierarchies.npz", **parts)
        return cls(args.root, parts, device)

    @classmethod
    def restore(cls, root, path, device):
        with np.load(path, allow_pickle=False) as parts:
            return cls(root, parts, device)

    def codes(self, ids):
        valid = (ids >= 0) & (ids < self.metadata_size)
        return np.where(valid, self.inverse[np.where(valid, ids, 0)], -1)

    def visible_context(self, seeds, scenario):
        context = np.empty((len(seeds), self.seed.shape[1]), dtype=np.float32)
        for lo in range(0, len(seeds), 2048):
            rows = slice(lo, lo + 2048)
            items = seeds[rows]
            valid = (items >= 0) & (items < self.metadata_size)
            checked = np.where(valid, items, 0)
            valid &= self.scale[checked] > 0
            quantized = self.seed[checked].astype(np.float32)
            quantized /= np.linalg.norm(quantized, axis=2, keepdims=True).clip(min=1.)
            positions = np.where(valid, np.arange(seeds.shape[1])[None], -1)
            recent = np.exp(-.08 * (positions.max(1, keepdims=True) - positions))
            weights = np.where(scenario[rows, None] == 5, 1., recent).astype(np.float32) * valid
            context[rows] = (quantized * weights[:, :, None]).sum(1) / weights.sum(1, keepdims=True).clip(min=1.)
        return context


class TrackHierarchy(nn.Module):
    def __init__(self, catalog, members):
        super().__init__()
        device = catalog.device
        groups, leaves = members.shape
        self.members = torch.as_tensor(members, dtype=torch.long, device=device)
        inverse = np.empty(members.size, dtype=np.int32)
        inverse[members.ravel()] = np.arange(members.size, dtype=np.int32)
        self.path = torch.as_tensor(inverse, dtype=torch.long, device=device)
        self.leaves = leaves
        self.gallery = catalog
        self.centroids = torch.stack([catalog.item[row].float().mean(0).half() for row in self.members])
        self.coarse_bias = catalog.bias[self.members].mean(1)
        self.encoder = nn.Sequential(nn.Linear(512 + 128 + 6, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(.10),
                                     nn.Linear(256, 128), nn.LayerNorm(128), nn.SiLU())
        self.router = nn.Linear(128, groups)
        self.query = nn.Linear(128, 64)
        self.branch = nn.Embedding(groups, 64)
        self.leaf = nn.Embedding(members.size, 64)
        self.leaf_bias = nn.Embedding(members.size, 1)
        nn.init.zeros_(self.branch.weight)
        nn.init.normal_(self.leaf.weight, std=.012)
        nn.init.zeros_(self.leaf_bias.weight)
        nn.init.normal_(self.router.weight, std=.012)
        nn.init.zeros_(self.router.bias)

    def context(self, query, observed, scene):
        features = torch.cat((F.layer_norm(query.float(), (512,)), 5 * observed.float(), F.one_hot(scene, 6)), 1)
        return self.encoder(features)

    def coarse(self, state, query):
        prior = (query.half() @ self.centroids.T).float() + self.coarse_bias
        return self.router(state).float() + .20 * prior

    def conditional(self, state, query, groups, visible, native=None):
        tracks = self.members[groups]
        private = self.query(state)[:, None] * (1. + .35 * self.branch(groups).tanh())
        learned = torch.einsum("bgk,bglk->bgl", private, self.leaf(tracks)).float() + self.leaf_bias(tracks).squeeze(-1)
        if native is None:
            base = torch.einsum("bd,bgld->bgl", query.half(), self.gallery.item[tracks]).float() + self.gallery.bias[tracks]
        else:
            base = native.gather(1, tracks.reshape(len(tracks), -1)).reshape_as(tracks)
        forbidden = (tracks[:, :, :, None] == visible[:, None, None, :]).any(3)
        return (learned + .65 * base).masked_fill(forbidden, -1e4)


def prepare(root, catalog, rows):
    with load(root, "proc/holdout.npz") as masks:
        visible = seed_matrix(masks["seed_ptr"], masks["seed_idx"], rows)
        scenario = masks["scenario"][rows]
        pointer, hidden = masks["hid_ptr"], masks["hid_idx"]
    targets = []
    for row, seeds in zip(rows, visible, strict=True):
        p, q = pointer[row:row+2]
        truth = np.setdiff1d(hidden[p:q], seeds)
        mapped = catalog.codes(truth)
        targets.append(mapped[mapped >= 0])
    return visible, scenario, targets


def selected_targets(target, rng):
    packed = np.full((len(target), POSITIVE_LIMIT), -1, dtype=np.int64)
    for i, t in enumerate(target):
        count = min(len(t), POSITIVE_LIMIT)
        packed[i, :count] = rng.choice(t, count, replace=False) if len(t) > count else t
    return packed


def fit(args, model, queries, observed, scenario, visible, targets):
    began = monotonic()
    device = model.gallery.device
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00085, weight_decay=.015, fused=True)
    random = np.random.default_rng(SEED + 1)
    empirical = (torch.bincount(scenario, minlength=6) / len(scenario)).cpu().numpy()
    weights = torch.as_tensor(WEIGHTS / empirical.clip(min=.001), dtype=torch.float32, device=device)
    history = []
    for epoch in range(args.epochs):
        truth = torch.as_tensor(selected_targets(targets, random), device=device)
        order = torch.Generator(device=device).manual_seed(SEED + epoch)
        totals = torch.zeros(2, device=device)
        batches = 0
        model.train()
        for index in torch.randperm(len(scenario), generator=order, device=device).split(args.batch):
            target = truth[index]
            active = target >= 0
            paths = model.path[target.clamp_min(0)]
            group, track = paths // model.leaves, paths % model.leaves
            q, scene = queries[index], scenario[index]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                state = model.context(q, observed[index], scene)
                parent_score = model.coarse(state, q)
                leaf_score = model.conditional(state, q, group, visible[index])
            coarse = -(parent_score.log_softmax(1).gather(1, group) * active).sum(1) / active.sum(1)
            child = -(leaf_score.log_softmax(2).gather(2, track[:, :, None]).squeeze(2) * active).sum(1) / active.sum(1)
            first, second = (coarse * weights[scene]).mean(), (child * weights[scene]).mean()
            optimizer.zero_grad(set_to_none=True)
            (first + second).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
            totals += torch.stack((first.detach(), second.detach()))
            batches += 1
        coarse, child = (totals.cpu().numpy() / batches).tolist()
        if not np.isfinite(coarse + child):
            raise FloatingPointError("The hierarchy produced a nonfinite joint track likelihood.")
        history.append({"epoch": epoch + 1, "optimizer_steps": batches, "coarse_nll": coarse, "conditional_leaf_nll": child,
                        "seconds": monotonic() - began})
        print(f"epoch {epoch+1} coarse {coarse:.5f} leaf {child:.5f} | {monotonic()-began:.1f}s", flush=True)
    return history


def train(args, device):
    args.output.mkdir(parents=True, exist_ok=False)
    began = monotonic()
    catalog = Catalog.train(args, device)
    rows = np.sort(np.random.default_rng(SEED).choice(FIT, args.fit, replace=False))
    seeds, scenario, truth = prepare(args.root, catalog, rows)
    uses = np.array([len(target) > 0 for target in truth])
    rows, seeds, scenario = rows[uses], seeds[uses], scenario[uses]
    targets = [target for target, present in zip(truth, uses, strict=True) if present]
    q = torch.as_tensor(load(args.root, "nn/out_v2/q_holdout.npy")[rows], device=device)
    context = torch.as_tensor(catalog.visible_context(seeds, scenario), device=device)
    scene = torch.as_tensor(scenario, dtype=torch.long, device=device)
    visible = torch.as_tensor(catalog.codes(seeds), device=device)
    print(f"Using {len(rows):,}/{args.fit:,} masks and {len(catalog.tracks):,} tracks | {monotonic()-began:.1f}s", flush=True)
    traces = {}
    for name in ARMS:
        torch.manual_seed(SEED)
        model = TrackHierarchy(catalog, catalog.trees[name]).to(device)
        print(f"Fitting {name}", flush=True)
        traces[name] = fit(args, model, q, context, scene, visible, targets)
        torch.save({"state": {k: v.cpu() for k, v in model.state_dict().items()}, "arm": name, "fit_rows_sha256": row_digest(rows)},
                   args.output / f"{name}.pt")
        del model
    report = {"papers": SOURCES, "eligible_metadata": catalog.metadata_size, "output_tracks": len(catalog.tracks), "beam": args.beam,
              "groups": args.groups, "leaves_per_group": args.leaves, "fit_windows": [[10000, 50000], [80000, 110000]],
              "drawn_queries": args.fit, "supported_queries": len(rows), "training_rows_sha256": row_digest(rows),
              "popularity_control": "shuffle within integer log2 incidence bands, preserving every bucket histogram",
              "training": traces, "seconds": monotonic() - began}
    (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


@torch.inference_mode()
def proposals(catalog, models, queries, seeds, scenario, beam, batch):
    device = catalog.device
    result = {name: [] for name in ("flat_ids", "flat_scores", *(f"{arm}_{part}" for arm in ARMS for part in ("ids", "scores", "beam")))}
    observed = catalog.visible_context(seeds, scenario)
    visible = catalog.codes(seeds)
    gallery = torch.as_tensor(catalog.tracks, device=device)
    for lo in range(0, len(seeds), batch):
        window = slice(lo, lo+batch)
        q = torch.as_tensor(queries[window], device=device)
        context = torch.as_tensor(observed[window], device=device)
        choice = torch.as_tensor(scenario[window], dtype=torch.long, device=device)
        known = torch.as_tensor(visible[window], device=device)
        native = (q.half() @ catalog.item.T).float() + catalog.bias
        flat = native.clone()
        forbidden = known >= 0
        rows = torch.arange(len(native), device=device)[:, None].expand_as(known)
        flat[rows[forbidden], known[forbidden]] = -1e4
        values, ids = flat.topk(WIDTH, dim=1)
        result["flat_ids"].append(gallery[ids].cpu().numpy())
        result["flat_scores"].append(values.cpu().numpy())
        del flat
        for arm, model in models.items():
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                state = model.context(q, context, choice)
                root_score, groups = model.coarse(state, q).log_softmax(1).topk(beam, dim=1)
                leaves = model.conditional(state, q, groups, known, native=native).log_softmax(2)
            joint = (root_score[:, :, None] + leaves).flatten(1)
            scores, placement = joint.topk(WIDTH, dim=1)
            compact = model.members[groups].flatten(1).gather(1, placement)
            result[f"{arm}_ids"].append(gallery[compact].cpu().numpy())
            result[f"{arm}_scores"].append(scores.cpu().numpy())
            result[f"{arm}_beam"].append(groups.cpu().numpy())
    decoded = {key: np.concatenate(value) for key, value in result.items()}
    for name in ("flat", *ARMS):
        ids = decoded[f"{name}_ids"]
        if (ids.min() < 0 or ids.max() >= catalog.metadata_size or not np.isfinite(decoded[f"{name}_scores"]).all()
                or np.any((ids[:, :, None] == seeds[:, None, :]).any(2))):
            raise ValueError("Beam retrieval returned an out-of-metadata or already-visible leaf.")
    return decoded


def render(args, device):
    catalog = Catalog.restore(args.root, args.output / "hierarchies.npz", device)
    height, width = catalog.trees[ARMS[0]].shape
    if not 0 < args.beam <= height or args.beam * width < WIDTH + 25:
        raise ValueError("The frozen hierarchy cannot supply the requested number of leaves per query.")
    models = {}
    for name in ARMS:
        raw = torch.load(args.output / f"{name}.pt", map_location="cpu", weights_only=True)
        if raw["arm"] != name:
            raise ValueError("Saved checkpoint does not match its semantic or control indexing tree.")
        model = TrackHierarchy(catalog, catalog.trees[name]).to(device)
        model.load_state_dict(raw["state"])
        models[name] = model.eval()
    args.proposals.mkdir(parents=True, exist_ok=True)
    if args.test_heads:
        with np.load(args.test_heads, allow_pickle=False) as data:
            rows = data["rows"]
            if not np.array_equal(rows, np.arange(7000)):
                raise ValueError("The official test head roster is not in row order.")
            seeds = seed_matrix(data["seed_ptr"], data["seed_idx"], rows)
            scene = data["scenario"]
        query = load(args.root, "nn/out_v2/q_test.npy")
        pred = proposals(catalog, models, query, seeds, scene, args.beam, args.inference_batch)
        np.savez_compressed(args.proposals / "test.npz", rows=rows, **pred)
        return
    query = load(args.root, "nn/out_v2/q_holdout.npy")
    with load(args.root, "proc/holdout.npz") as masks:
        for name, rows in PANELS.items():
            seeds = seed_matrix(masks["seed_ptr"], masks["seed_idx"], rows)
            pred = proposals(catalog, models, query[rows], seeds, masks["scenario"][rows], args.beam, args.inference_batch)
            np.savez_compressed(args.proposals / f"{name}.npz", rows=rows, **pred)
            print(f"Rendered {len(rows):,} exact-leaf proposals for {name}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    p.add_argument("--codes", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--proposals", type=Path)
    p.add_argument("--test-heads", type=Path)
    p.add_argument("--fit", type=int, default=48_000)
    p.add_argument("--groups", type=int, default=768)
    p.add_argument("--leaves", type=int, default=256)
    p.add_argument("--beam", type=int, default=32)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=192)
    p.add_argument("--inference-batch", type=int, default=96)
    p.add_argument("--threads", type=int, choices=(1, 2), default=2)
    p.add_argument("--min-free-gib", type=float, default=55.)
    args = p.parse_args()
    if (not 1000 <= args.fit <= len(FIT) or not 0 < args.beam <= args.groups or args.beam * args.leaves < WIDTH + 25
            or min(args.epochs, args.batch, args.inference_batch) <= 0):
        p.error("Invalid fit rows, bucket capacity or beam width.")
    device = guarded_device(args.threads, args.min_free_gib)
    if args.codes is not None:
        train(args, device)
    elif args.proposals:
        render(args, device)
    else:
        p.error("Provide the semantic codes for training or a proposal destination for replay.")


if __name__ == "__main__":
    main()
