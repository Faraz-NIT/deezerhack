"""Recompute fixed and reserve scores of both wide-ranker experiments from raw holdout."""

import argparse
import json
from pathlib import Path

import numpy as np


SCENARIO_COUNTS = (702, 682, 710, 722, 3500, 684)
DISCOUNT = 1 / np.log2(np.arange(2, 52))
IDEAL = np.r_[0.0, DISCOUNT.cumsum()]


def audit(root, output):
    report = json.loads((output / "metrics.json").read_text())
    with np.load(root / "dz/proc/holdout.npz") as raw:
        masks = {
            k: raw[k]
            for k in ("hid_idx", "hid_ptr", "seed_idx", "seed_ptr", "scenario")
        }
    audit_result = {}
    for part, expected in (
        ("fixed", np.arange(10_000)),
        ("reserve", np.arange(65_000, 70_000)),
    ):
        with np.load(output / (part + "_ranks.npz")) as archive:
            rows = archive["rows"]
            systems = {k: archive[k] for k in archive if k != "rows"}
        if set(systems) != set(report[part]) or not np.array_equal(rows, expected):
            raise ValueError("Ranking archive differs from the plan")
        truth = []
        for row in rows:
            begin, end = masks["hid_ptr"][row : row + 2]
            start, stop = masks["seed_ptr"][row : row + 2]
            truth.append(
                (
                    set(masks["hid_idx"][begin:end].tolist()),
                    set(masks["seed_idx"][start:stop].tolist()),
                )
            )
        scenarios = masks["scenario"][rows]
        audit_result[part] = {}
        row_metrics = []
        for name, ranking in systems.items():
            if (
                ranking.shape != (len(rows), 50)
                or ranking.min() < 0
                or ranking.max() >= 8_249_131
            ):
                raise ValueError("Invalid candidate range or width")
            if np.any(np.diff(np.sort(ranking, axis=1), axis=1) == 0):
                raise ValueError("Duplicate track")
            values = np.zeros((len(rows), 2))
            for i, ((hidden, seeds), top) in enumerate(
                zip(truth, ranking, strict=True)
            ):
                predicted = top.tolist()
                if seeds.intersection(predicted):
                    raise ValueError("Visible seed in prediction")
                hits = np.asarray([track in hidden for track in predicted])
                values[i] = (
                    hits @ DISCOUNT / IDEAL[min(50, len(hidden))],
                    hits.sum() / len(hidden),
                )
            ndcg, recall = np.average(
                [values[scenarios == j].mean(axis=0) for j in range(6)],
                axis=0,
                weights=SCENARIO_COUNTS,
            )
            total = 2 * ndcg * recall / (ndcg + recall)
            if abs(report[part][name]["score"] - total) > 1e-12:
                raise ValueError("Independent score differs by more than tolerance")
            audit_result[part][name] = {"ndcg": ndcg, "recall": recall, "score": total}
            row_metrics.append(values)
        # The same resampled playlists score every arm, preserving their correlation.
        data = np.stack(row_metrics, axis=1)
        indexes = [np.flatnonzero(scenarios == j) for j in range(6)]
        generator = np.random.default_rng(61781)
        draws = np.empty((600, len(systems)))
        for b in range(len(draws)):
            ndcg, recall = np.average(
                [
                    data[generator.choice(idx, size=len(idx))].mean(axis=0)
                    for idx in indexes
                ],
                axis=0,
                weights=SCENARIO_COUNTS,
            ).T
            draws[b] = 2 * ndcg * recall / (ndcg + recall)
        delta = draws - draws[:, [list(systems).index("parent")]]
        for name, interval in zip(
            systems, np.quantile(delta, [0.025, 0.975], axis=0).T, strict=True
        ):
            audit_result[part][name]["paired_95pct"] = interval.tolist()
    (output / "independent_audit.json").write_text(json.dumps(audit_result, indent=2))
    print("Verified", len(systems), "systems for fixed and reserve", output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    audit(args.root, args.output)
