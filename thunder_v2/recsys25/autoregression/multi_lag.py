"""Compare a lag-dependent linear playlist model to a matched lag-tied control."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from trial import measure, order


LAGS = 5
DIM = 128
STEPS = 6
WEIGHTS = (0.0, 0.01, 0.025, 0.05, 0.1)


class Gallery:
    def __init__(self, proc):
        self.codes = np.load(proc / "collab_i8.npy", mmap_mode="r")
        self.scale = np.load(proc / "collab_scale.npy", mmap_mode="r")

    def get(self, ids):
        ok = (ids >= 0) & (self.scale[ids.clip(min=0)] > 0)
        units = torch.from_numpy(self.codes[ids.clip(min=0)]).cuda().float()
        return (
            F.normalize(units, dim=-1) * torch.as_tensor(ok, device="cuda")[..., None]
        )


def fit(proc, gallery, out):
    rng = np.random.default_rng(392883)
    ptr = np.load(proc / "train_indptr.npy", mmap_mode="r")
    tracks = np.load(proc / "train_indices.npy", mmap_mode="r")
    with np.load(proc / "holdout.npz") as h:
        excluded = h["pl"]
    available = np.diff(ptr) >= 12
    available[excluded] = False
    donors = rng.choice(np.flatnonzero(available), 120000, replace=False)
    if np.intersect1d(donors, excluded).size:
        raise ValueError("Fit donor occurs in the evaluation library")
    gram, cross = {}, {}
    for name, size in (("ordered", LAGS * DIM + 1), ("tied", DIM + 1)):
        gram[name] = torch.zeros((size, size), dtype=torch.float64, device="cuda")
        cross[name] = torch.zeros((size, DIM), dtype=torch.float64, device="cuda")
    kept = 0
    for width in (1, 2):
        k = width * LAGS
        for start in range(0, len(donors), 1536):
            rows = donors[start : start + 1536]
            # Half start at the playlist opening, half sample a later valid window.
            positions = ptr[rows + 1] - ptr[rows] - k - width + 1
            offsets = (rng.random(len(rows)) * positions).astype(int)
            offsets[rng.random(len(rows)) < 0.5] = 0
            ids = tracks[(ptr[rows] + offsets)[:, None] + np.arange(k + width)]
            vector = gallery.get(ids)
            contexts = vector[:, :k].reshape(-1, LAGS, width, DIM).mean(2)
            future = ids[:, k:]
            novel = ~(future[:, :, None] == ids[:, None, :k]).any(-1)
            y = vector[:, k:] * torch.as_tensor(novel, device="cuda")[:, :, None]
            counts = (y.abs().sum(-1) > 0).sum(-1)
            use = (counts > 0) & (contexts.abs().sum((1, 2)) > 0)
            y = (y.sum(1) / counts.clamp(min=1)[:, None])[use].double()
            contexts = contexts[use]
            for name, features in (
                ("ordered", contexts.flatten(1)),
                ("tied", contexts.mean(1)),
            ):
                x = F.pad(features, (0, 1), value=1).double()
                gram[name] += x.T @ x
                cross[name] += x.T @ y
            kept += len(y)
    models = {}
    for name in gram:
        size = len(gram[name])
        ridge = gram[name].diagonal()[:-1].mean() * 0.06
        reg = torch.eye(size, dtype=torch.float64, device="cuda") * ridge
        reg[-1, -1] = 0
        models[name] = torch.linalg.solve(gram[name] + reg, cross[name]).float()
    np.savez_compressed(
        out / "linear_maps.npz",
        donors=donors,
        **{k: v.cpu().numpy() for k, v in models.items()},
    )
    return models, kept


def forecast(history, matrix, lagged):
    result = []
    for _ in range(STEPS):
        x = history.flatten(1) if lagged else history.mean(1)
        y = F.pad(x, (0, 1), value=1) @ matrix
        result.append(y)
        history = torch.cat((history[:, 1:], y[:, None, :]), dim=1)
    return torch.stack(result).mean(0)


def render(frame, gallery, models):
    ids = frame["broad_ids"]
    out = {
        k: np.zeros_like(ids, dtype=np.float64) for k in ("ordered", "tied", "reversed")
    }
    for count in (5, 10):
        support = np.flatnonzero((frame["seeds"] >= 0).sum(1) == count)
        for start in range(0, len(support), 256):
            ix = support[start : start + 256]
            ctx = (
                gallery.get(frame["seeds"][ix, :count])
                .reshape(-1, LAGS, count // LAGS, DIM)
                .mean(2)
            )
            tracks = gallery.get(ids[ix])
            valid = (tracks.abs().sum(-1) > 0).cpu().numpy()
            for method in out:
                rev = method == "reversed"
                q = forecast(
                    ctx.flip([1]) if rev else ctx,
                    models["ordered" if rev else method],
                    method != "tied",
                )
                z = (
                    torch.einsum("id,ijd->ij", F.normalize(q, dim=-1), tracks)
                    .cpu()
                    .numpy()
                )
                for row, v, mask in zip(ix, z, valid, strict=True):
                    if mask.sum() < 2:
                        continue
                    low, mid, high = np.quantile(v[mask], [0.1, 0.5, 0.9])
                    out[method][row, mask] = (
                        (v[mask] - mid) / max(high - low, 1e-6)
                    ).clip(-2, 2)
    return out


def main(args):
    t = monotonic()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    proc = args.root / "proc"
    gallery = Gallery(proc)
    models, count = fit(proc, gallery, args.out)
    with np.load(proc / "holdout.npz") as h:
        hp, hi = h["hid_ptr"], h["hid_idx"]
    report = dict(
        fit_playlists=120000,
        fit_examples=count,
        lags=LAGS,
        steps=STEPS,
        paper="https://ink.library.smu.edu.sg/sis_research/10417/",
        primary="R16 + ordered-minus-tied residual, 5/10 visible tracks only",
        grid=WEIGHTS,
    )
    for part in ("development", "fixed", "reserve"):
        with np.load(args.heads / (part + ".npz")) as z:
            f = dict(z)
        rows = f["rows"]
        truth = [hi[hp[i] : hp[i + 1]] for i in rows]
        f["hid_ptr"] = np.r_[0, np.cumsum([len(y) for y in truth])]
        f["hid_idx"] = np.concatenate(truth)
        if not np.array_equal(f["final_ids"], f["broad_ids"][:, :50]):
            raise ValueError("R16 first 50 differ")
        e = render(f, gallery, models)
        span = np.maximum(f["broad_scores"][:, 0] - f["broad_scores"][:, 49], 1e-7)
        signals = {
            **e,
            "residual": e["ordered"] - e["tied"],
            "reverse_residual": e["reversed"] - e["tied"],
        }

        def rank(name, w):
            if w == 0:
                return f["final_ids"]
            return order(f, f["broad_scores"] + w * span[:, None] * signals[name])

        if part == "development":
            sel = rows < 63500
            grid = {w: measure(f, sel, rank("residual", w)) for w in WEIGHTS}
            selected = max(grid, key=lambda w: (grid[w]["harmonic"], -w))
            report["selected"] = selected
            (args.out / "lock.json").write_text(
                json.dumps({"strength": selected, "grid": grid}, indent=2)
            )
        use = rows >= 63500 if part == "development" else np.ones(len(rows), bool)
        role = "confirmation" if part == "development" else part
        w = selected or 0.025
        ranks = {
            "parent": f["final_ids"],
            "selected": rank("residual", selected),
            **{name: rank(name, w) for name in signals},
        }
        report[role] = {k: measure(f, use, v) for k, v in ranks.items()}
        report[role]["supported"] = int(
            (np.isin((f["seeds"] >= 0).sum(1), [5, 10]) & use).sum()
        )
        print(
            role,
            selected,
            report[role]["selected"],
            report[role]["residual"],
            flush=True,
        )
        np.savez_compressed(
            args.out / (role + "_ranks.npz"),
            rows=rows[use],
            **{k: v[use] for k, v in ranks.items()},
        )
        report["seconds"] = monotonic() - t
        (args.out / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path.home() / "dz")
    cli.add_argument(
        "--heads", type=Path, default=Path("/dev/shm/deezer_nonparam_gc/heads")
    )
    cli.add_argument("--out", type=Path, required=True)
    main(cli.parse_args())
