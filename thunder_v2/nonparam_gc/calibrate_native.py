"""Fit the frozen B+C score to observed inclusion probabilities on a separate panel."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from r16_frozen_head_fusion import aggregate_head


def fit(args):
    with np.load(args.dense) as dense, np.load(args.original) as original:
        rows = dense["rows"]
        if not np.array_equal(rows, original["rows"]):
            raise ValueError("Mismatched development panel")
        selected = (rows >= 60000) & (rows < 62000)
        source = {
            k: original[k][selected]
            for k in ("near_ids", "near_scores", "near_weights")
        }
        heads = [
            aggregate_head(ids, s, near, votes, w)[0]
            for ids, s, near, votes, w in zip(
                dense["ids"][selected],
                dense["scores"][selected],
                source["near_ids"],
                source["near_scores"],
                source["near_weights"],
                strict=True,
            )
        ]
        heads = np.stack(heads)
        if not np.array_equal(heads[:, :50], dense["final_ids"][selected]):
            raise ValueError("Calibration parent differs from the released model")
        rows = rows[selected]
        if not np.array_equal(rows, np.arange(60000, 62000)):
            raise ValueError("Calibration roster differs from its declared range")
    nn = args.root / "nn/out_v2"
    query, emb, bias = (
        np.load(nn / (k + ".npy"), mmap_mode="r")
        for k in ("q_holdout", "item_emb", "item_bias")
    )
    with np.load(args.root / "proc/holdout.npz") as hold:
        ptr, hid = hold["hid_ptr"], hold["hid_idx"]
    logits, labels = [], []
    for start in range(0, len(rows), 64):
        indices = rows[start : start + 64]
        ids = heads[start : start + 64]
        logits.extend(
            np.einsum("ij,ikj->ik", query[indices], emb[ids].astype(np.float32))
            + bias[ids]
        )
        labels.extend(
            np.isin(track, hid[ptr[i] : ptr[i + 1]])
            for i, track in zip(indices, ids, strict=True)
        )
    x, y = np.ravel(logits).astype(np.float64), np.ravel(labels).astype(np.float64)
    mean, sd = x.mean(), x.std()
    inputs = np.column_stack([(x - mean) / sd, np.ones_like(x)])

    def loss(ab):
        z = inputs @ ab
        return (np.logaddexp(0.0, z) - y * z).mean(), inputs.T @ (expit(z) - y) / len(y)

    result = minimize(loss, np.array([1.0, -2.0]), method="BFGS", jac=True)
    if not result.success or result.x[0] <= 0:
        raise ValueError(result.message)
    a = float(result.x[0] / sd)
    b = float(result.x[1] - mean * a)
    report = dict(
        rows=[60000, 62000],
        playlists=len(rows),
        pairs=len(y),
        positive_pairs=int(y.sum()),
        logit_percentiles=np.quantile(x, [0, 0.1, 0.5, 0.9, 1]).tolist(),
        scale=a,
        intercept=b,
        calibrated_probability="sigmoid(scale * (query dot song + song_bias) + intercept)",
        mean_predicted=float(expit(a * x + b).mean()),
        observed=float(y.mean()),
    )
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path.home() / "dz")
    cli.add_argument(
        "--dense",
        type=Path,
        default=Path("/dev/shm/deezer_native_cutoff_pairs/r16/development_head.npz"),
    )
    cli.add_argument(
        "--original",
        type=Path,
        default=Path(
            "/dev/shm/deezer_native_sl001_round13_heads/development_60000_65000.npz"
        ),
    )
    cli.add_argument("--out", type=Path, required=True)
    fit(cli.parse_args())
