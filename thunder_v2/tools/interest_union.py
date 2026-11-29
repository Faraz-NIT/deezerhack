"""Test seeded multi-interest features on the archived dense-union ranker."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import xgboost as xgb

from train_neural_union import Store, WEIGHTS, build, evaluate, unit


def interests(vectors):
    """Find distinct, well-supported directions with deterministic spherical clustering."""
    vectors = unit(vectors.astype(np.float32))
    mean = unit(vectors.mean(axis=0))
    count = min(3, len(vectors) // 3)
    if count < 2:
        return mean, mean[None, :], np.ones(1, dtype=np.float32)
    affinity = vectors @ vectors.T
    a, b = np.unravel_index(np.argmin(affinity), affinity.shape)
    centers = [vectors[a], vectors[b]]
    if count == 3:
        centers.append(vectors[(affinity[a] + affinity[b]).argmin()])
    centers = np.asarray(centers)
    assignments = np.zeros(len(vectors), dtype=np.int32)
    for _ in range(5):
        assignments = (vectors @ centers.T).argmax(axis=1)
        for i in range(count):
            members = vectors[assignments == i]
            if len(members):
                centers[i] = unit(members.mean(axis=0))
    assignments = (vectors @ centers.T).argmax(axis=1)
    sizes = np.bincount(assignments, minlength=count)
    supported = sizes >= 2
    if supported.sum() < 2:
        return mean, mean[None, :], np.ones(1, dtype=np.float32)
    return mean, centers[supported], sizes[supported].astype(np.float32) / sizes[supported].sum()


class InterestStore(Store):
    def __init__(self, root):
        super().__init__(root, dense=True)

    def features(self, ranked, seeds, row):
        ids, frame = super().features(ranked, seeds, row)
        columns = []
        for _, embeddings, _ in self.towers:
            if len(seeds) < 6:
                columns.append(np.full((len(ids), 7), np.nan, dtype=np.float32))
                continue
            mean, centers, mass = interests(embeddings[seeds])
            candidates = unit(embeddings[ids].astype(np.float32))
            similarity = candidates @ centers.T
            center_score = candidates @ mean
            choice = similarity.argmax(axis=1)
            best = similarity[np.arange(len(ids)), choice]
            average = similarity @ mass
            weighted_soft_max = np.log(np.exp(7 * similarity) @ mass) / 7
            columns.append(np.column_stack((best, best - center_score, best - average, weighted_soft_max,
                                            mass[choice], similarity.min(axis=1), np.full(len(ids), len(mass)))))
        return ids, np.column_stack((frame, *columns)).astype(np.float32, copy=False)


def verify_reference(report, metadata, key):
    reference = metadata["validation"][key]["overall"]["score"]
    score = report["overall"]["score"]
    if not np.isclose(score, reference, atol=1e-8, rtol=0):
        raise ValueError(f"Archived dense-union validation changed from {reference:.10f} to {score:.10f}.")


def render(results):
    return {f"{count}_{strength:.2f}": report for (count, strength), report in results.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Thread count must be positive.")
    timer = monotonic()
    path = args.root / "experiment_parallel/goal026/neural/dense-union"
    metadata = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
    baseline_key = metadata["selected"]
    trees, weight = baseline_key.split("_")
    baseline_trees, baseline_weight = int(trees), float(weight)
    fit = np.arange(*metadata["fit"])
    dev = np.arange(*metadata["development_rows"])
    ranker = InterestStore(args.root)
    frame, _, labels, indptr = build(ranker, fit, targets=True)
    counts = ranker.masks["hid_ptr"][fit + 1] - ranker.masks["hid_ptr"][fit]
    group_weight = np.clip((35 / counts) ** .3, .35, 2.7)
    train = xgb.QuantileDMatrix(frame, label=labels, qid=np.repeat(np.arange(len(fit)), np.diff(indptr)),
                                weight=group_weight, max_bin=64, nthread=args.threads)
    del frame, labels
    print(f"Built {len(fit):,} fit queries with multi-interest features in {monotonic() - timer:.1f}s", flush=True)
    settings = dict(tree_method="hist", objective="rank:ndcg", eta=.11, max_depth=5, min_child_weight=24,
                    max_bin=64, nthread=args.threads, reg_lambda=5., subsample=.85, colsample_bytree=.83,
                    lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=24, seed=2117)
    model = xgb.train(settings, train, num_boost_round=baseline_trees)
    del train
    args.output.mkdir(parents=True, exist_ok=False)
    model.save_model(args.output / "model.ubj")
    print(f"Trained {baseline_trees} trees in {monotonic() - timer:.1f}s", flush=True)
    development = evaluate(ranker, dev, model, (baseline_trees // 2, baseline_trees), WEIGHTS)
    choice = max(development, key=lambda setting: (development[setting]["overall"]["score"], -setting[1]))
    print(f"Development selected {choice} with score {development[choice]['overall']['score']:.8f}", flush=True)
    holdout = np.arange(10_000)
    validation = evaluate(ranker, holdout, model, (choice[0],), sorted({choice[1], baseline_weight, 0.}), original=True)
    verify_reference(validation[(choice[0], 0.)], metadata, f"{baseline_trees}_0.00")
    reference = metadata["validation"][baseline_key]
    selected = validation[choice]
    report = dict(fit=metadata["fit"], development_rows=metadata["development_rows"],
                  selected=f"{choice[0]}_{choice[1]:.2f}", development=render(development),
                  validation=render(validation), archived_reference=reference,
                  elapsed_seconds=monotonic() - timer)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"reference": reference["overall"], "multi_interest": selected["overall"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
