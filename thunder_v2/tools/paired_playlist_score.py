"""Audit ranked playlist predictions and estimate paired uncertainty by scenario."""

import argparse
import json
from pathlib import Path

import numpy as np

from tail_ceiling import DISCOUNT, IDEAL, SCENARIOS, WEIGHTS, summarize


def evaluate(panel, predictions, samples=1000, seed=5461):
    baseline = panel["final_ids"]
    if predictions.shape != baseline.shape or predictions.shape[1] != 50:
        raise ValueError("A complete rank-50 prediction is required for every reference row")
    if np.any(predictions < 0) or np.any(np.diff(np.sort(predictions, axis=1), axis=1) == 0):
        raise ValueError("Negative or duplicate track indices in predicted ranks")
    performance = np.empty((len(baseline), 2, 2), dtype=np.float64)
    for row, (old, new) in enumerate(zip(baseline, predictions, strict=True)):
        lo, hi = panel["seed_ptr"][row:row + 2]
        if np.isin(new, panel["seed_idx"][lo:hi]).any():
            raise ValueError(f"Predictions contain a visible track on row {row}")
        lo, hi = panel["hid_ptr"][row:row + 2]
        truth = np.unique(panel["hid_idx"][lo:hi])
        if not len(truth):
            raise ValueError("Empty hidden truth")
        hits = np.isin(np.stack((old, new)), truth)
        performance[row, :, 0] = hits @ DISCOUNT / IDEAL[min(50, len(truth))]
        performance[row, :, 1] = hits.sum(axis=1) / len(truth)
    scenarios = panel["scenario"]
    rng = np.random.default_rng(seed)
    boot = np.zeros((samples, 2, 2))
    for scenario in range(len(SCENARIOS)):
        scores = performance[scenarios == scenario]
        if not len(scores):
            raise ValueError("All six challenge scenarios are required")
        for start in range(0, samples, 40):
            end = min(samples, start + 40)
            sampled = rng.integers(len(scores), size=(end - start, len(scores)))
            boot[start:end] += WEIGHTS[scenario] * scores[sampled].mean(axis=1)
    harmonic = 2 * boot[:, :, 0] * boot[:, :, 1] / np.maximum(boot.sum(axis=2), 1e-12)
    delta = harmonic[:, 1] - harmonic[:, 0]
    old = summarize(performance[:, 0], scenarios)
    new = summarize(performance[:, 1], scenarios)
    return {"parent": old, "challenger": new, "changed_lists": int((baseline != predictions).any(axis=1).sum()),
            "score_difference": new["overall"]["score"] - old["overall"]["score"],
            "paired_bootstrap_95pct": np.quantile(delta, [.025, .975]).tolist(),
            "bootstrap_draws": samples, "bootstrap_seed": seed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--key", default="top50")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.panel, allow_pickle=False) as ref, np.load(args.predictions, allow_pickle=False) as output:
        if not np.array_equal(ref["rows"], output["rows"]):
            raise ValueError("Prediction playlist row order differs from the frozen panel")
        panel = {key: ref[key] for key in ("scenario", "final_ids", "hid_ptr", "hid_idx", "seed_ptr", "seed_idx")}
        result = evaluate(panel, output[args.key])
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(result["score_difference"], result["paired_bootstrap_95pct"])
