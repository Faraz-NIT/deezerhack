"""Recompute one-swap scores and legality from raw challenge holdout labels."""

import argparse
import json
from pathlib import Path

import numpy as np


def audit(run, holdout, reference):
    with np.load(holdout) as f:
        scene, hp, hidden, sp, seeds = (
            f[k] for k in ("scenario", "hid_ptr", "hid_idx", "seed_ptr", "seed_idx")
        )
    metrics = json.loads((run / "metrics.json").read_text())
    discount = 1 / np.log2(np.arange(2, 52))
    weight = np.array([702, 682, 710, 722, 3500, 684]) / 7000
    output = {}
    for part, start, n in (
        ("fixed", 0, 10000),
        ("confirmation", 63500, 1500),
        ("reserve", 65000, 5000),
    ):
        with np.load(reference / (part + "_ranks.npz")) as z:
            fixed_parent = z["parent"]
        with np.load(run / (part + "_ranks.npz")) as f:
            rows = f["rows"]
            np.testing.assert_array_equal(rows, np.arange(start, start + n))
            np.testing.assert_array_equal(f["parent"], fixed_parent)
            stats = {}
            delta_counts = {}
            for key in set(f.files) - {"rows"}:
                tracks = f[key]
                changed = tracks != fixed_parent
                assert not changed[:, :42].any() and not changed[scene[rows] != 4].any()
                assert (changed.sum(1) <= 1).all() and (
                    np.diff(np.sort(tracks, axis=1), axis=1) > 0
                ).all()
                assert tracks.min() >= 0 and tracks.max() < 8249131
                st = np.zeros((n, 2))
                gained = lost = 0
                for i, row in enumerate(rows):
                    gt = set(hidden[hp[row] : hp[row + 1]].tolist())
                    assert not set(seeds[sp[row] : sp[row + 1]].tolist()).intersection(
                        tracks[i]
                    )
                    hit = np.fromiter((int(t) in gt for t in tracks[i]), bool)
                    st[i] = hit @ discount / discount[
                        : min(len(gt), 50)
                    ].sum(), hit.sum() / len(gt)
                    if changed[i].any():
                        j = int(changed[i].argmax())
                        gained += int(int(tracks[i, j]) in gt)
                        lost += int(int(fixed_parent[i, j]) in gt)
                ndcg, recall = weight @ np.stack(
                    [st[scene[rows] == s].mean(0) for s in range(6)]
                )
                observed = dict(
                    harmonic=float(2 * ndcg * recall / (ndcg + recall)),
                    ndcg=float(ndcg),
                    recall=float(recall),
                    swaps=int(changed.sum()),
                    gained=gained,
                    displaced=lost,
                )
                for k, v in observed.items():
                    np.testing.assert_allclose(
                        v, metrics[part][key][k], rtol=0, atol=1e-12
                    )
                stats[key] = st
                delta_counts[key] = observed
            rng = np.random.default_rng(88561)
            arms = (
                "parent",
                "pair_locked",
                "item_matched",
                "pair_active20",
                "item_active20",
            )
            boot = np.zeros((600, len(arms), 2))
            for s in range(6):
                idx = np.flatnonzero(scene[rows] == s)
                for lo in range(0, len(boot), 40):
                    take = rng.choice(idx, (40, len(idx)))
                    for j, key in enumerate(arms):
                        boot[lo : lo + 40, j] += weight[s] * stats[key][take].mean(
                            axis=1
                        )
            harm = 2 * boot.prod(2) / boot.sum(2)
            for a, b in ((1, 0), (1, 2), (3, 0), (3, 4)):
                key = "paired_delta_vs_" + arms[b]
                delta_counts[arms[a]][key] = np.quantile(
                    harm[:, a] - harm[:, b], [0.025, 0.975]
                ).tolist()
            output[part] = delta_counts
    (run / "independent_audit.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--holdout", type=Path, required=True)
    cli.add_argument("--reference", type=Path, required=True)
    args = cli.parse_args()
    audit(args.run, args.holdout, args.reference)
