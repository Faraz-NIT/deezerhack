"""Compare matched B+C adapters on old masks and newly labeled title-plus-ten prefixes."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from adapt_neural_retrieval import retrieve
from tail_ceiling import load


SOURCE = "https://arxiv.org/abs/2007.00808"
NATIVE = "nn/out_v2"
OLD_FIT = np.r_[10_000:50_000, 80_000:110_000]
SCENARIO = 4
SEED = 20270
ARMS = ("old_masks", "fresh_matched", "fresh_diverse")
POSITIVES = 12
NEGATIVES = 128
DEPTH = 256


@dataclass
class Examples:
    rows: np.ndarray
    queries: np.ndarray
    visible: np.ndarray
    hidden: list
    shortlist: np.ndarray | None = None


def split_playlist(tracks):
    if len(tracks) <= 10:
        raise ValueError("A raw prefix needs ten visible tracks and at least one remaining track.")
    visible = tracks[:10]
    return visible, np.setdiff1d(tracks[10:], visible)


def digest(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def source_fit(root, draws, epochs):
    first, last = (load(root, f"proc/train_{kind}.npy") for kind in ("indptr", "indices"))
    raw = load(root, f"{NATIVE}/p_train_pref10.npy")
    frozen = load(root, f"{NATIVE}/q_holdout.npy")
    hard = load(root, f"{NATIVE}/holdout_ix.npy")
    metadata = json.loads((root / NATIVE / "metrics.json").read_text(encoding="utf-8"))
    checkpoints = [str(path) for path in metadata["ckpt"]]
    if (raw.shape != (len(first) - 1, 512) or frozen.shape != (110_000, 512) or raw.dtype != np.float16
            or metadata["d"] != raw.shape[1] or [Path(path).parent.name for path in checkpoints] != ["runB", "runC"]
            or hard.shape[0] != len(frozen) or hard.shape[1] < DEPTH or first[0] or first[-1] != len(last)):
        raise ValueError("Archived B+C prefix, ordinary query, and candidate arrays disagree.")
    with load(root, "proc/holdout.npz") as data:
        masked = {name: data[name] for name in ("pl", "scenario", "seed_ptr", "seed_idx", "hid_ptr", "hid_idx")}
    withheld = masked["pl"]
    if len(np.unique(withheld)) != 110_000:
        raise ValueError("The raw pool must exclude all 110,000 distinct masked IDs.")
    old_pool = OLD_FIT[(masked["scenario"][OLD_FIT] == SCENARIO) & (np.diff(masked["seed_ptr"])[OLD_FIT] == 10)]
    if len(old_pool) < draws:
        raise ValueError("Request no more old masks per epoch than the dedicated fit split has.")
    random = np.random.default_rng(SEED)
    old = np.sort(random.choice(old_pool, draws, replace=False))
    observed, held = [], []
    for i in old:
        lo, hi = masked["seed_ptr"][i:i + 2]
        a, b = masked["hid_ptr"][i:i + 2]
        seeds = masked["seed_idx"][lo:hi]
        truth = np.setdiff1d(masked["hid_idx"][a:b], seeds)
        if not len(truth):
            raise ValueError(f"Empty legacy continuation at holdout row {i}.")
        observed.append(seeds)
        held.append(truth)
    old_seeds = np.stack(observed)
    audit = old[::max(draws // 400, 1)]
    audit_indices = withheld[audit]
    known = old_seeds[::max(draws // 400, 1)]
    prefixes = last[first[audit_indices, None] + np.arange(10)]
    if not np.array_equal(known, prefixes):
        raise ValueError("Legacy title+10 inputs are not aligned with the raw prefix arrays.")
    archive_checks, old_checks = raw[audit_indices].astype(np.float32), frozen[audit].astype(np.float32)
    relative_error = np.linalg.norm(archive_checks - old_checks, axis=1) / np.linalg.norm(old_checks, axis=1).clip(min=1e-5)
    if np.max(relative_error) > .012:
        raise ValueError("The archived raw prefix model does not match the B+C title+10 queries.")

    allowed = np.diff(first) > 10
    allowed[withheld] = False
    raw_pool = np.flatnonzero(allowed)
    chosen, observed, continuation = [], [], []
    for row in random.permutation(raw_pool):
        lo, hi = first[row:row + 2]
        seeds, truth = split_playlist(last[lo:hi])
        if len(truth):
            chosen.append(row)
            observed.append(seeds)
            continuation.append(truth)
        if len(chosen) == draws * epochs:
            break
    chosen = np.asarray(chosen, dtype=np.int64)
    if len(chosen) != draws * epochs or np.intersect1d(withheld, chosen).size or len(np.unique(chosen)) != len(chosen):
        raise ValueError("Fresh playlists must provide the requested number of disjoint training continuations.")
    report = {"raw_eligible_count_before_empty_filter": len(raw_pool), "raw_split_excluded_mask_ids": len(withheld),
              "raw_sample_count": len(chosen), "old_fit_count_available": len(old_pool), "raw_rows_sha256": digest(chosen),
              "older_rows_sha256": digest(old), "archived_prefix_shape": list(raw.shape), "archive_checkpoints": checkpoints,
              "audited_matching_query_count": len(audit), "maximum_prefix_relative_l2": float(relative_error.max()),
              "independence_note": "Frozen B+C was trained on the raw permissible pool, including sampled fresh prefixes. All masked playlists were excluded from B+C fit and from the fresh adapter arm. Test and evaluation masks are excluded from all adapter fitting."}
    return (Examples(old, frozen[old], old_seeds, held, hard[old, :DEPTH]),
            Examples(chosen, raw[chosen], np.stack(observed), continuation), report)


class Catalog:
    def __init__(self, root, device):
        source = root / NATIVE
        self.items = torch.as_tensor(np.load(source / "item_emb.npy", mmap_mode="c", allow_pickle=False), device=device)
        self.bias = torch.as_tensor(np.load(source / "item_bias.npy", allow_pickle=False), device=device).half()
        self.device = device
        if self.items.dtype != torch.float16 or self.items.shape != (len(self.bias), 512):
            raise ValueError("The archived B+C item gallery does not match its catalog bias.")


class PrefixAdapter(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.dimension = dimension
        self.layers = nn.Sequential(nn.Linear(3 * dimension, 384), nn.LayerNorm(384), nn.SiLU(),
                                    nn.Dropout(.12), nn.Linear(384, dimension))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)
        self.register_buffer("recency", torch.linspace(.5, 1.5, 10) / 10)

    def forward(self, query, visible):
        seeds = F.normalize(visible.float(), dim=2)
        average = (seeds * self.recency[None, :, None]).sum(1)
        context = torch.cat([F.layer_norm(item.float(), (self.dimension,)) for item in (query, average, seeds[:, -1])], dim=1)
        unit = torch.tanh(self.layers(context).float())
        return .55 * unit * (query.float().norm(dim=1, keepdim=True) / self.dimension ** .5)


def mine(raw, gallery, batch):
    started = monotonic()
    results = []
    for i in range(0, len(raw.rows), 6000):
        block = slice(i, i + 6000)
        queries = torch.as_tensor(raw.queries[block], device=gallery.device)
        ids, _ = retrieve(queries, gallery.items, gallery.bias, raw.visible[block], DEPTH, batch)
        if np.any(ids < 0):
            raise ValueError("Exact B+C search did not return a full hard-negative pool.")
        results.append(ids)
        print(f"Exact B+C raw candidates {min(i+len(ids),len(raw.rows)):,}/{len(raw.rows):,} | {monotonic()-started:.1f}s", flush=True)
    return np.concatenate(results)


def hard_samples(data, chosen, random):
    output = np.full((len(chosen), POSITIVES + NEGATIVES), -1, dtype=np.int64)
    for i, row in enumerate(chosen):
        positives = data.hidden[row]
        count = min(len(positives), POSITIVES)
        output[i, :count] = random.choice(positives, count, replace=False)
        native = data.shortlist[row]
        excluded = np.r_[positives, data.visible[row]]
        candidates = native[(native >= 0) & ~np.isin(native, excluded)]
        candidates = candidates[np.sort(np.unique(candidates, return_index=True)[1])]
        front = candidates[:NEGATIVES//2]
        remaining = candidates[len(front):]
        final = random.choice(remaining, min(NEGATIVES - len(front), len(remaining)), replace=False)
        negative = np.r_[front, final]
        output[i, POSITIVES:POSITIVES+len(negative)] = negative
    return output


def contrastive(queries, correction, candidate, gallery):
    active = candidate >= 0
    tracks = candidate.clamp_min(0)
    multipliers = (queries + correction).half()
    logits = (gallery.items[tracks] @ multipliers[:, :, None]).squeeze(2).float() + gallery.bias[tracks].float()
    logits = (logits / 1.4).masked_fill(~active, -1e4)
    positive = active[:, :POSITIVES]
    log_p = F.log_softmax(logits, dim=1)[:, :POSITIVES]
    recall_proxy = (-(log_p * positive).sum(1) / positive.sum(1).clamp_min(1)).mean()
    relative = correction.norm(dim=1) / queries.norm(dim=1).clamp_min(.1)
    return recall_proxy + .10 * relative.square().mean()


def fit_arm(args, arm, data, gallery):
    started = monotonic()
    device = gallery.device
    torch.manual_seed(SEED)
    random = np.random.default_rng(SEED + 4)
    model = PrefixAdapter(gallery.items.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00055, weight_decay=.02)
    queries = torch.as_tensor(data.queries, dtype=torch.float32, device=device)
    seeds = torch.as_tensor(data.visible, dtype=torch.int64, device=device)
    history = []
    for i in range(args.epochs):
        lo = i * args.draws if arm == "fresh_diverse" else 0
        epoch = np.arange(lo, lo + args.draws)
        ids = hard_samples(data, epoch, random)
        if np.any(~(ids[:, POSITIVES:] >= 0).any(1)):
            raise ValueError("A mined training slate does not contain any hard negatives.")
        tracks = torch.as_tensor(ids, device=device)
        permutation = torch.Generator(device=device).manual_seed(SEED + i)
        order = torch.randperm(len(epoch), generator=permutation, device=device)
        total = torch.zeros((), device=device)
        steps = 0
        model.train()
        for batch in order.split(args.train_batch):
            fitted = lo + batch
            q = queries[fitted]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                delta = model(q, gallery.items[seeds[fitted]])
            objective = contrastive(q, delta, tracks[batch], gallery)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            steps += 1
            total += objective.detach()
        loss = float(total / steps)
        if not np.isfinite(loss):
            raise FloatingPointError("Prefix training produced nonfinite likelihood.")
        history.append({"draws": len(epoch), "steps": steps, "objective": loss,
                        "mean_hard_negatives": float((ids[:, POSITIVES:] >= 0).sum(1).mean()), "seconds": monotonic() - started})
        print(f"{arm} epoch {i+1} | {steps:,} steps | objective {loss:.5f} | {monotonic()-started:.1f}s", flush=True)
    return model, history


def run(args):
    started = monotonic()
    device = guarded_device(args.threads, args.min_free_gib)
    args.output.mkdir(parents=True, exist_ok=False)
    older, raw, provenance = source_fit(args.root, args.draws, args.epochs)
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Verified B+C prefix provenance and {len(raw.rows):,} unique fresh rows | {monotonic()-started:.1f}s", flush=True)
    gallery = Catalog(args.root, device)
    raw.shortlist = mine(raw, gallery, args.mine_batch)
    history = {}
    for arm in ARMS:
        dataset = older if arm == "old_masks" else raw
        model, trace = fit_arm(args, arm, dataset, gallery)
        unique = len(raw.rows) if arm == "fresh_diverse" else args.draws
        history[arm] = {"unique_playlists": unique, "fit_steps": sum(epoch["steps"] for epoch in trace), "epochs": trace}
        torch.save({"state": {key: value.cpu() for key, value in model.state_dict().items()}, "arm": arm, "width": 512,
                    "unique_playlists": unique, "seed": SEED, "scenario": SCENARIO}, args.output / f"{arm}.pt")
        del model
    if len({trace["fit_steps"] for trace in history.values()}) != 1:
        raise ValueError("The raw and legacy arms must have identical optimizer step counts.")
    report = {"paper": SOURCE, "source": NATIVE, "hard_pool": DEPTH, "negatives_per_query": NEGATIVES, "positives_per_query": POSITIVES,
              "scenarios": [SCENARIO], "fit_draws_per_epoch": args.draws, "history": history, "provenance": provenance, "seconds": monotonic() - started}
    (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def guarded_device(threads, free):
    device = torch.device("cuda")
    if torch.cuda.mem_get_info(device)[0] < free * 2 ** 30:
        raise RuntimeError("Insufficient free GPU memory for the B+C prefix trial.")
    torch.set_num_threads(threads)
    torch.set_float32_matmul_precision("high")
    return device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=30_000)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--train-batch", type=int, default=320)
    parser.add_argument("--mine-batch", type=int, default=256)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--min-free-gib", type=float, default=55.)
    args = parser.parse_args()
    if not (1000 <= args.draws <= 34_000 and min(args.epochs, args.train_batch, args.mine_batch) > 0):
        parser.error("Invalid prefix training sizes.")
    run(args)


if __name__ == "__main__":
    main()
