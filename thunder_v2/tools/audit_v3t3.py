"""Independently score the archived Thunder validation predictions."""

import argparse
import json
from pathlib import Path

import numpy as np


TAG = "v3+cooc+nn+ver+seqsc+xenc+xenc2+prf+nn2+nn2s+dnn+dhy_t3"
SCENARIOS = {
    "title_only": 702,
    "title_first_1": 682,
    "first_5": 710,
    "first_10": 722,
    "title_first_10": 3500,
    "title_random_25": 684,
}
M = 10_000
K = 50


def harmonic(ndcg, recall):
    return 2 * ndcg * recall / (ndcg + recall + 1e-12)


def audit(root):
    features = root / "feat"
    candidates = np.load(features / f"{TAG}_val_cand.npy", mmap_mode="r", allow_pickle=False)
    scores = np.load(features / f"{TAG}_val_pred.npy", mmap_mode="r", allow_pickle=False)
    if candidates.shape != (M, 300) or scores.shape != candidates.shape:
        raise ValueError("The archive does not contain the original 10,000 validation slates.")
    with np.load(root / "proc/holdout.npz", allow_pickle=False) as hidden:
        pointers, tracks, scenarios = (hidden[name] for name in ("hid_ptr", "hid_idx", "scenario"))
    if len(scenarios) != 110_000 or len(pointers) != len(scenarios) + 1:
        raise ValueError("The original held-out dataset must have 110,000 masks.")
    order_file = root / "replay/v3t3_order.npz"
    if order_file.is_file():
        with np.load(order_file, allow_pickle=False) as tie_order:
            order = tie_order["validation_order"]
        if (order.shape != scores.shape or not np.array_equal(np.sort(order, axis=1),
                np.broadcast_to(np.arange(scores.shape[1]), scores.shape))):
            raise ValueError("The archived validation order is not a permutation of the candidate rows.")
        ordered_scores = np.take_along_axis(scores, order, axis=1)
        if np.any(ordered_scores[:, 1:] > ordered_scores[:, :-1]):
            raise ValueError("The archived validation order disagrees with the saved model scores.")
    else:
        order = np.argsort(-scores, axis=1)
    selected = np.take_along_axis(candidates, order[:, :K], axis=1)
    discounts = np.reciprocal(np.log2(np.arange(2, K + 2)))
    ndcg = np.zeros(M)
    recall = np.zeros(M)
    for row, recommendations in enumerate(selected):
        actual = tracks[pointers[row]:pointers[row + 1]]
        if not len(actual):
            raise ValueError(f"No hidden tracks for validation row {row}.")
        hits = np.isin(recommendations, actual)
        ndcg[row] = np.sum(hits * discounts) / sum(discounts[:min(K, len(actual))])
        recall[row] = np.count_nonzero(hits) / len(actual)
    report = {}
    mean_ndcg = mean_recall = 0.0
    for key, (scenario, test_count) in enumerate(SCENARIOS.items()):
        mask = scenarios[:M] == key
        if not mask.any():
            raise ValueError(f"The original validation set lacks scenario {scenario}.")
        mean_n, mean_r = float(ndcg[mask].mean()), float(recall[mask].mean())
        report[scenario] = {"playlists": int(mask.sum()), "ndcg_at_50": mean_n,
                            "recall_at_50": mean_r, "score": harmonic(mean_n, mean_r)}
        mean_ndcg += test_count * mean_n / 7_000
        mean_recall += test_count * mean_r / 7_000
    report["overall"] = {"playlists": M, "ndcg_at_50": mean_ndcg, "recall_at_50": mean_recall,
                         "score": harmonic(mean_ndcg, mean_recall)}
    expected = json.loads((features / f"{TAG}_r3_metrics.json").read_text(encoding="utf-8"))
    calculated = [mean_ndcg, mean_recall, report["overall"]["score"]]
    archived = expected["detail"]["overall"]
    if not np.allclose(calculated, archived, atol=1e-12, rtol=0):
        raise ValueError(f"Validation replay differs. Calculated {calculated}, archived {archived}.")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "dz")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit(args.root)
    if args.output:
        temp = args.output.with_suffix(args.output.suffix + ".part")
        temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temp.replace(args.output)
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
