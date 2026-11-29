"""Compare trainable shared audio IDs against permuted code tuples with matched metadata."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from denoise import CATALOG, masks, score, write


K = 256
STAGES = 4
BUCKETS = 65536
NAMES = ("metadata", "shuffled", "semantic")


def nearest(v, c):
    return (v @ c.T - 0.5 * c.square().sum(1)).argmax(1)


@torch.no_grad()
def codes(args):
    proc = args.root / "proc"
    raw = np.load(proc / "audio_pca128.npy", mmap_mode="r")
    has = np.load(proc / "audio_has.npy", mmap_mode="r")
    rng = np.random.default_rng(63311)
    valid = np.flatnonzero(has[:CATALOG])
    taken = rng.choice(valid, 65536, replace=False)
    x = F.normalize(
        torch.as_tensor(raw[taken].astype(np.float32), device="cuda"), dim=-1
    )
    centers = []
    for _ in range(STAGES):
        center = x[rng.choice(len(x), K, replace=False)].clone()
        for _ in range(8):
            labels = nearest(x, center)
            sums = torch.zeros_like(center).index_add_(0, labels, x)
            n = torch.bincount(labels, minlength=K)
            center = torch.where(n[:, None] > 0, sums / n.clamp_min(1)[:, None], center)
        labels = nearest(x, center)
        centers.append(center)
        x = x - center[labels]
    result = np.zeros((CATALOG + 1, STAGES), np.int16)
    for st in range(0, len(valid), 32768):
        ids = valid[st : st + 32768]
        v = F.normalize(
            torch.as_tensor(raw[ids].astype(np.float32), device="cuda"), dim=-1
        )
        for k, center in enumerate(centers):
            label = nearest(v, center)
            v -= center[label]
            result[ids, k] = label.cpu().numpy() + 1
    np.save(args.out / "centroids.npy", torch.stack(centers).cpu().numpy())
    permutation = rng.permutation(valid)
    keys = {
        k: torch.as_tensor(result, device="cuda").to(torch.int32)
        for k in ("semantic", "shuffled")
    }
    keys["shuffled"][torch.as_tensor(valid, device="cuda")] = keys["semantic"][
        torch.as_tensor(permutation, device="cuda")
    ]
    return keys, len(valid)


def metadata(proc):
    m = []
    for k in ("artist", "album"):
        codes = np.load(proc / f"track_{k}.npy", mmap_mode="r")[:CATALOG]
        m.append(
            np.r_[
                np.where(codes < 0, 0, 1 + codes.astype("int64") % BUCKETS), 0
            ].astype("int32")
        )
    return torch.as_tensor(np.column_stack(m), device="cuda")


class Model(nn.Module):
    def __init__(self, extra):
        super().__init__()
        self.meta = nn.ModuleList(
            nn.Embedding(BUCKETS + 1, 32, padding_idx=0) for _ in range(2)
        )
        self.extra = (
            nn.ModuleList(nn.Embedding(K + 1, 32, padding_idx=0) for _ in range(STAGES))
            if extra
            else None
        )
        self.proj = nn.Linear(32, 32, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(32))

    def item(self, ids, meta, code):
        keys = meta[ids].long()
        z = self.meta[0](keys[..., 0]) + self.meta[1](keys[..., 1])
        if self.extra is not None:
            c = code[ids].long()
            z = z + 0.5 * sum(table(c[..., i]) for i, table in enumerate(self.extra))
        return F.normalize(z, dim=-1)

    def query(self, ids, m, c):
        return F.normalize(self.proj(self.item(ids, m, c).sum(dim=1)), dim=-1)


def train(args, meta, key, donors, ptr, tracks):
    models, opt = {}, {}
    for k in NAMES:
        torch.manual_seed(6322)
        models[k] = Model(k != "metadata").cuda()
        opt[k] = torch.optim.AdamW(models[k].parameters(), lr=0.008, weight_decay=0.005)
    rng = np.random.default_rng(75417)
    losses = {k: [] for k in NAMES}
    for epoch in range(4):
        seed, pos = masks(rng.permutation(donors), ptr, tracks, rng)
        seeds = torch.as_tensor(seed, device="cuda")
        positive = torch.as_tensor(pos, device="cuda")
        loss_epoch = {k: [] for k in NAMES}
        for j in range(0, len(pos), 256):
            s = seeds[j : j + 256]
            p = positive[j : j + 256]
            duplicates = (p[:, None] == p[None, :]).fill_diagonal_(False)
            for k, net in models.items():
                c = key.get(k)
                val = net.query(s, meta, c) @ net.item(p, meta, c).T
                loss = F.cross_entropy(
                    (val * 9.0).masked_fill(duplicates, -1e5),
                    torch.arange(len(p), device="cuda"),
                )
                opt[k].zero_grad(set_to_none=True)
                loss.backward()
                opt[k].step()
                loss_epoch[k].append(loss.detach())
        for k in NAMES:
            losses[k].append(torch.stack(loss_epoch[k]).mean().item())
        print("epoch", epoch, losses, flush=True)
    torch.save(
        {k: net.state_dict() for k, net in models.items()}, args.out / "models.pt"
    )
    return models, losses


def norm(values):
    lo, hi = np.quantile(values, [0.1, 0.9], axis=1)
    return (values - values.mean(axis=1, keepdims=True)) / (hi - lo).clip(min=1e-6)[
        :, None
    ]


@torch.no_grad()
def run_eval(args, models, meta, key, h, count):
    summary = {}
    chosen = None
    diagnostic = 0.025
    for part in ("development", "fixed", "reserve"):
        with np.load(args.heads / (part + ".npz")) as f:
            rows, items, base, inc, scene = (
                f[k]
                for k in ("rows", "broad_ids", "broad_scores", "final_ids", "scenario")
            )
        assert np.array_equal(items[:, :50], inc)
        seed = np.full((len(rows), 25), CATALOG, "int32")
        truth = []
        for j, i in enumerate(rows):
            s = h["seed_idx"][h["seed_ptr"][i] : h["seed_ptr"][i + 1]]
            s = s[s < CATALOG]
            seed[j, : len(s)] = s
            truth.append(h["hid_idx"][h["hid_ptr"][i] : h["hid_ptr"][i + 1]])
        present = seed[:, 0] != CATALOG
        vals = {k: np.zeros((len(rows), 120), np.float32) for k in NAMES}
        for st in range(0, len(rows), 256):
            sl = slice(st, st + 256)
            cand = torch.as_tensor(items[sl], device="cuda")
            obs = torch.as_tensor(seed[sl], device="cuda")
            for k, model in models.items():
                emb = model.item(cand, meta, key.get(k))
                q = model.query(obs, meta, key.get(k))
                vals[k][sl] = (q[:, None] * emb).sum(dim=-1).cpu().numpy()

        def mix(k, w):
            other = norm(vals[k]) - norm(vals["metadata"])
            rx = (
                base
                + w
                * np.clip(other, -2.0, 2.0)
                * (base[:, 0] - base[:, 49]).clip(min=1e-5)[:, None]
            )
            out = np.take_along_axis(
                items, np.argsort(-rx, axis=1, kind="stable")[:, :50], axis=1
            )
            out[~present] = inc[~present]
            return out

        def result(ranks, mask):
            ix = np.flatnonzero(mask)
            return score(ranks[ix], inc[ix], [truth[i] for i in ix], scene[ix])

        if part == "development":
            selection = rows < 63500
            grid = {
                w: result(mix("semantic", w), selection)
                for w in (0, 0.005, 0.015, 0.025, 0.05)
            }
            chosen = max(grid, key=lambda w: (grid[w]["harmonic"], -w))
            write(args.out / "lock.json", dict(weight=chosen, grid=grid))
            summary["chosen"] = chosen
        groups = (
            {"selection": rows < 63500, "confirmation": rows >= 63500}
            if part == "development"
            else {part: np.ones(len(rows), bool)}
        )
        for label, use in groups.items():
            ranks = dict(
                parent=inc,
                locked=mix("semantic", chosen),
                random_matched=mix("shuffled", chosen),
                semantic_025=mix("semantic", diagnostic),
                random_025=mix("shuffled", diagnostic),
            )
            out = {k: result(v, use) for k, v in ranks.items()}
            diag = {}
            cold_hits = {}
            for k in NAMES:
                top = np.take_along_axis(
                    items, np.argsort(-vals[k], axis=1, kind="stable")[:, :50], axis=1
                )
                top[~present] = inc[~present]
                ranks[k + "_standalone"] = top
                diag[k] = result(top, use)
                cold = n_pos = 0
                for i in np.flatnonzero(use & present):
                    hidden = np.asarray(truth[i])
                    eligible = hidden[hidden < CATALOG]
                    eligible = eligible[count[eligible] == 0]
                    n_pos += len(eligible)
                    cold += len(np.intersect1d(top[i], eligible))
                cold_hits[k] = dict(
                    zero_fit_track_hits=cold, zero_fit_hidden_count=n_pos
                )
            out["scorer_on_r16_head"] = diag
            out["cold"] = cold_hits
            summary[label] = out
            np.savez_compressed(
                args.out / (label + "_ranks.npz"),
                rows=rows[use],
                **{k: v[use] for k, v in ranks.items()},
            )
            write(args.out / "metrics.json", summary)
            print(
                label,
                chosen,
                [
                    (k, out[k]["harmonic"])
                    for k in ("parent", "locked", "semantic_025", "random_025")
                ],
                cold_hits,
                flush=True,
            )


def run(args):
    started = monotonic()
    args.out.mkdir(parents=True, exist_ok=False)
    proc = args.root / "proc"
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    with np.load(proc / "holdout.npz") as z:
        h = dict(z)
    donors = np.load(args.donors)
    assert len(np.unique(donors)) == len(donors) == 32768
    assert len(np.intersect1d(donors, h["pl"])) == 0
    ptr, idx = [
        np.load(proc / (n + ".npy"), mmap_mode="r")
        for n in ("train_indptr", "train_indices")
    ]
    count = np.zeros(CATALOG, np.int32)
    for r in donors:
        tracks = np.unique(idx[ptr[r] : ptr[r + 1]])
        count[tracks[tracks < CATALOG]] += 1
    meta = metadata(proc)
    c, n = codes(args)
    print("audio codebooks", n, flush=True)
    with torch.enable_grad():
        models, loss = train(args, meta, c, donors, ptr, idx)
    run_eval(args, models, meta, c, h, count)
    write(
        args.out / "recipe.json",
        dict(
            paper="https://arxiv.org/html/2507.18800v1",
            audio_tracks=n,
            codebook_size=K,
            quantizer="four residual K-means stages; 65536 unlabeled audio vectors; 8 Lloyd steps per stage",
            random_control="permute full four-tuples among audio-present tracks",
            train_aliases=len(donors),
            fit_zero="No occurrence in any of the 32768 ranker-fit donor playlists",
            hash_buckets_per_metadata=BUCKETS,
            heldout_aliases_excluded=len(h["pl"]),
            loss=loss,
            elapsed=monotonic() - started,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    p.add_argument(
        "--heads", type=Path, default=Path("/dev/shm/deezer_nonparam_gc/heads")
    )
    p.add_argument("--donors", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
