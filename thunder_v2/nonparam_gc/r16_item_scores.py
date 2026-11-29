"""Test item-side graph smoothing using R16's own scores wherever it scored the neighbor."""

import argparse
import json
from pathlib import Path

import numpy as np

from trial import measure, order


def corrections(frame, items, neighbors, weight):
    ids = frame["broad_ids"]
    baseline = frame["broad_scores"].astype(np.float64)
    rows = np.searchsorted(items, ids)
    if np.any(rows == len(items)) or not np.array_equal(items[rows], ids):
        raise ValueError("Neighbor index is missing a scored candidate")
    delta = np.zeros_like(baseline)
    coverage = np.zeros(ids.shape, bool)
    for j, (slate, v) in enumerate(zip(ids, baseline, strict=True)):
        sorted_pos = np.argsort(slate)
        sorted_slate = slate[sorted_pos]
        pair = neighbors[rows[j]]
        positions = np.searchsorted(sorted_slate, pair).clip(max=len(slate) - 1)
        available = sorted_slate[positions] == pair
        # An unscored neighbor contributes the candidate's original R16 score.
        values = np.where(available, v[sorted_pos[positions]], v[:, None])
        w = weight[rows[j]] / 3
        delta[j] = (1 - w) * (values[:, 0] - v) + w * (values[:, 1] - v)
        coverage[j] = (available[:, 0] & (pair[:, 0] != slate)) | (
            available[:, 1] & (pair[:, 1] != slate) & (w > 0)
        )
    return delta, coverage


def run(args):
    with np.load(args.graph) as g:
        items, neighbors, weight = (
            g[k] for k in ("items", "neighbors", "second_weight")
        )
    with np.load(args.proc / "holdout.npz") as h:
        all_ptr, all_truth = h["hid_ptr"], h["hid_idx"]
    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "variant": "item-side R16 scores within top 120; original score for missing neighbor",
        "grid": [0, 0.025, 0.1, 0.25, 1],
        "selection": "highest harmonic on rows 62000:63500; weaker weight on tie",
    }
    for part in ("development", "fixed", "reserve"):
        with np.load(args.heads / (part + ".npz")) as z:
            f = dict(z)
        truth = [all_truth[all_ptr[i] : all_ptr[i + 1]] for i in f["rows"]]
        f["hid_ptr"] = np.r_[0, np.cumsum([len(y) for y in truth])]
        f["hid_idx"] = np.concatenate(truth)
        if not np.array_equal(f["broad_ids"][:, :50], f["final_ids"]):
            raise ValueError("Incumbent ranking mismatch")
        delta, covered = corrections(f, items, neighbors, weight)

        def rank(alpha):
            return (
                order(f, f["broad_scores"] + alpha * delta) if alpha else f["final_ids"]
            )

        if part == "development":
            use = f["rows"] < 63500
            grid = {a: measure(f, use, rank(a)) for a in report["grid"]}
            selected = max(grid, key=lambda a: (grid[a]["harmonic"], -a))
            report.update(selected=selected, development=grid)
            (args.out / "lock.json").write_text(json.dumps(report, indent=2))
        use = (
            f["rows"] >= 63500
            if part == "development"
            else np.ones(len(f["rows"]), bool)
        )
        role = "confirmation" if part == "development" else part
        arms = {
            "parent": f["final_ids"],
            "locked": rank(selected),
            "diagnostic_0.1": rank(0.1),
        }
        report[role] = {k: measure(f, use, v) for k, v in arms.items()}
        report[role]["covered_slots"] = int(covered[use].sum())
        report[role]["total_slots"] = int(covered[use].size)
        np.savez_compressed(
            args.out / f"{role}_ranks.npz",
            rows=f["rows"][use],
            **{k: v[use] for k, v in arms.items()},
        )
        (args.out / "metrics.json").write_text(json.dumps(report, indent=2))
        print(role, report[role]["locked"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("proc", "graph", "heads", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    run(p.parse_args())
