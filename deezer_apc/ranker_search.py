"""Compare ranking objectives and score blends on the shared Deezer candidate cache."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from .__main__ import DISCOUNTS, IDEAL, K, scores_for, summarize


@dataclass(frozen=True)
class CachedSplit:
    features: np.ndarray
    ids: np.ndarray
    labels: np.ndarray
    offsets: np.ndarray
    target_count: np.ndarray
    scenario: np.ndarray
    fusion: np.ndarray
    reference: np.ndarray

    @classmethod
    def read(cls, directory, split):
        return cls(*(np.load(directory / f"{split}_{name}.npy", mmap_mode="r", allow_pickle=False)
                     for name in cls.__dataclass_fields__))


def validation_metrics(split, scores):
    grouped = defaultdict(list)
    for scenario, count, start, end in zip(split.scenario, split.target_count,
                                           split.offsets[:-1], split.offsets[1:], strict=True):
        labels = split.labels[start:end]
        order = np.lexsort((split.ids[start:end], -scores[start:end]))[:K]
        metrics = (*scores_for(labels[order], int(count)), labels.sum() / count)
        grouped["overall"].append(metrics)
        grouped[str(scenario)].append(metrics)
    return {name: summarize(values) for name, values in grouped.items()}


def evaluate_blend(scores_by_name, mixture, offsets, calibration="cutoff"):
    if len(mixture) == 1:
        return scores_by_name[mixture[0][0]]
    blended = np.empty(len(next(iter(scores_by_name.values()))), np.float64)
    for lo, hi in zip(offsets[:-1], offsets[1:], strict=True):
        size = hi - lo
        cutoff = size - min(K, size)
        chunk = blended[lo:hi]
        chunk.fill(0)
        for name, weight in mixture:
            values = scores_by_name[name][lo:hi]
            if calibration == "reciprocal_rank":
                # Average rank positions when raw scores disagree in scale or shape.
                order = np.argsort(-values, kind="stable")
                chunk[order] += weight / (19 + np.arange(1, size + 1))
                continue
            if calibration == "central_range":
                lower, upper = size - min(100, size), size - min(10, size)
                partition = np.partition(values, (lower, cutoff, upper))
                boundary = partition[cutoff]
                scale = max(float(partition[upper] - partition[lower]), 1e-8)
            else:
                # Match each ranker's score range between the cutoff and rank one.
                boundary = np.partition(values, cutoff)[cutoff]
                scale = max(float(values.max()) - boundary, 1e-8)
            chunk += weight * ((values - boundary) / scale)
    return blended


def load_predictor(spec_path: Path):
    """Return a predictor over a single playlist's cached candidate features."""
    recipe = json.loads(spec_path.read_text(encoding="utf-8"))
    model_files = recipe["models"]
    mixture = recipe["mixture"]
    calibration = recipe.get("calibration", "cutoff")
    boosters = {name: lgb.Booster(model_file=str(spec_path.parent / model_files[name]))
                for name, _ in mixture if name != "reference"}
    for model in boosters.values():
        if model.feature_name() != recipe["feature_names"]:
            raise ValueError("The saved ranker has unexpected features.")

    def predict(ids, features, fusion, scenario, reference):
        if features.shape[1] != len(recipe["feature_names"]):
            raise ValueError("Test feature count does not match the ranker search cache.")
        scores = {name: model.predict(features, num_threads=1, raw_score=True)
                  for name, model in boosters.items()}
        scores["reference"] = reference
        return evaluate_blend(scores, mixture, (0, len(ids)), calibration)

    return predict


def training_sample(split, hard_limit, random_limit, seed, priority):
    rng = np.random.default_rng(seed)
    selected, groups, positives, counts = [], [], [], []
    for lo, hi, count in zip(split.offsets[:-1], split.offsets[1:], split.target_count, strict=True):
        labels = split.labels[lo:hi]
        positive = np.flatnonzero(labels)
        negative = np.flatnonzero(labels == 0)
        if not len(positive) or not len(negative):
            continue
        if len(negative) > hard_limit + random_limit:
            order = np.lexsort((split.ids[lo:hi][negative], -priority[lo:hi][negative]))
            hard, remainder = negative[order[:hard_limit]], negative[order[hard_limit:]]
            sampled = rng.choice(remainder, size=random_limit, replace=False)
            negative = np.r_[hard, sampled]
        query_rows = np.sort(np.r_[positive, negative]) + lo
        selected.append(query_rows)
        groups.append(len(query_rows))
        positives.append(len(positive))
        counts.append(count)
    if not selected:
        raise ValueError("No training queries contained both relevant and irrelevant candidates.")
    return np.concatenate(selected), np.asarray(groups), np.asarray(positives), np.asarray(counts)


class CutoffObjective:
    def __init__(self, labels, initial, offsets, target_count):
        self.offsets = offsets
        self.values = [DISCOUNTS / IDEAL[min(K, count)] + 1.5 / count for count in target_count]
        positive_rows, negative_rows = [], []
        for lo, hi in zip(offsets[:-1], offsets[1:], strict=True):
            positive = np.flatnonzero(labels[lo:hi]) + lo
            negative = np.flatnonzero(labels[lo:hi] == 0) + lo
            # Focus pair updates on candidates with plausible top-50 positions.
            order = np.argsort(-initial[negative], kind="stable")[:96]
            negative = negative[order]
            positive_rows.append(np.repeat(positive, len(negative)))
            negative_rows.append(np.tile(negative, len(positive)))
        self.positive = np.concatenate(positive_rows).astype(np.int32)
        self.negative = np.concatenate(negative_rows).astype(np.int32)

    def __call__(self, raw, _dataset):
        gain = np.zeros(len(raw), dtype=np.float64)
        for lo, hi, values in zip(self.offsets[:-1], self.offsets[1:], self.values, strict=True):
            ranked = np.argsort(-raw[lo:hi], kind="stable")[:K]
            gain[lo + ranked] = values[:len(ranked)]
        change = np.abs(gain[self.positive] - gain[self.negative])
        delta = np.clip(raw[self.positive] - raw[self.negative], -35, 35)
        miss = 1 / (1 + np.exp(delta))
        step = miss * change
        gradient = (np.bincount(self.negative, weights=step, minlength=len(raw))
                    - np.bincount(self.positive, weights=step, minlength=len(raw)))
        curvature = (1 - miss) * step
        hessian = (np.bincount(self.negative, weights=curvature, minlength=len(raw))
                   + np.bincount(self.positive, weights=curvature, minlength=len(raw)))
        return gradient, hessian


def train_model(split, spec, feature_names, threads, seed, iterations, reference, negative_sample):
    hard_limit, random_limit = negative_sample
    priority = split.reference if spec == "cutoff_metric" else split.fusion
    selected, group_sizes, positives, counts = training_sample(split, hard_limit, random_limit, seed, priority)
    parameters = {
        "max_bin": 127, "force_col_wise": True, "num_threads": threads, "verbosity": -1,
        "seed": seed, "learning_rate": 0.055, "num_leaves": 47, "min_data_in_leaf": 45,
        "feature_fraction": 0.9, "lambda_l2": 1.0,
    }
    weights, initial_model = None, None
    if spec == "cutoff_metric":
        if reference.feature_name() != list(feature_names):
            raise ValueError("The cutoff objective requires the original reference features.")
        initial_model = reference
        offsets = np.r_[0, group_sizes.cumsum()]
        objective = CutoffObjective(split.labels[selected], split.reference[selected], offsets, counts)
        parameters.update(objective=objective, learning_rate=0.025, num_leaves=31, min_data_in_leaf=70,
                          lambda_l2=2.0, feature_fraction=0.85)
    elif spec == "listwise":
        parameters.update(objective="rank_xendcg", num_leaves=47, learning_rate=0.07)
    elif spec == "standard":
        parameters.update(objective="lambdarank", metric="ndcg", ndcg_eval_at=[50],
                          lambdarank_truncation_level=60, learning_rate=0.06, min_data_in_leaf=40)
    else:
        objective_weight = np.clip(np.sqrt(40 / counts) * (0.7 + 0.3 * np.sqrt(positives / counts)), 0.25, 2.0)
        weights = np.repeat(objective_weight / objective_weight.mean(), group_sizes)
        parameters.update(objective="lambdarank", lambdarank_truncation_level=80, num_leaves=59,
                          lambda_l2=2.0, feature_fraction=0.83)
        if spec == "continuation":
            if reference.feature_name() != list(feature_names):
                raise ValueError("Continuing the reference model requires the original features.")
            initial_model = reference
            parameters.update(learning_rate=0.025, num_leaves=31, lambdarank_truncation_level=65)
    dataset = lgb.Dataset(split.features[selected], label=split.labels[selected], group=group_sizes,
                          weight=weights, feature_name=list(feature_names))
    print(f"Fitting {spec} with {len(selected):,} tracks across {len(group_sizes):,} playlists", flush=True)
    return lgb.train(parameters, dataset, num_boost_round=iterations, init_model=initial_model)


def score_cache(model, split, threads):
    scores = np.empty(len(split.ids), dtype=np.float64)
    for lo in range(0, len(scores), 65_536):
        hi = min(lo + 65_536, len(scores))
        scores[lo:hi] = model.predict(split.features[lo:hi, :model.num_feature()],
                                      num_threads=threads, raw_score=True)
    return scores


def run(args):
    meta = json.loads((args.cache / "meta.json").read_text(encoding="utf-8"))
    names = meta["feature_names"]
    train = None if args.reuse else CachedSplit.read(args.cache, "train")
    validation = CachedSplit.read(args.cache, "validation")
    args.output.mkdir(parents=True, exist_ok=True)
    reference = lgb.Booster(model_file=str(args.reference))
    if names[:reference.num_feature()] != reference.feature_name():
        raise ValueError("Reference ranker features do not align with the candidate cache.")

    history = {}
    model_paths = {"reference": str(args.reference)}
    scores = {"reference": validation.reference}
    best_score, best_name = -1.0, None

    def assess(name, mixture, calibration="cutoff"):
        nonlocal best_score, best_name
        values = evaluate_blend(scores, mixture, validation.offsets, calibration)
        metrics = validation_metrics(validation, values)
        score = metrics["overall"]["score"]
        history[name] = {"mixture": mixture, "calibration": calibration, "validation": metrics}
        print(f"{name}: {score:.6f}", flush=True)
        if score > best_score:
            best_score, best_name = score, name
            np.save(args.output / "validation_scores.npy", values)
            recipe = {"selected": best_name, "feature_names": names, "models": model_paths.copy(),
                      "mixture": mixture, "calibration": calibration, "validation_score": score}
            (args.output / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
        progress = {"selected": best_name, "score": best_score, "experiments": history}
        (args.output / "metrics.json").write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")

    assess("reference", [("reference", 1.0)])
    for model_name in args.models:
        model_name_file = f"{model_name}.txt"
        model_path = args.output / model_name_file
        if args.reuse:
            model = lgb.Booster(model_file=str(model_path))
            if model.feature_name() != names:
                raise ValueError(f"Cached model features do not match {model_path}.")
        else:
            iterations = max(10, args.iterations // 3) if model_name in ("continuation", "cutoff_metric") else args.iterations
            model = train_model(train, model_name, names, args.threads, args.seed, iterations, reference,
                                (args.hard_negatives, args.random_negatives))
            model.save_model(str(model_path))
        model_paths[model_name] = model_name_file
        scores[model_name] = score_cache(model, validation, args.threads)
        assess(model_name, [(model_name, 1.0)])
        for calibration in args.calibration:
            for weight in (0.25, 0.5, 0.75):
                assess(f"reference_{model_name}_{weight:.2f}_{calibration}",
                       [("reference", 1 - weight), (model_name, weight)], calibration)
    if len(args.models) > 1:
        alternatives = [(name, 0.5 / len(args.models)) for name in args.models]
        for calibration in args.calibration:
            assess(f"reference_all_alternatives_{calibration}", [("reference", 0.5), *alternatives], calibration)
    for prefix in args.reference_prefixes:
        if not 1 <= prefix < reference.num_trees() or reference.feature_name() != names:
            raise ValueError("Reference prefixes require fewer than the saved trees and matching cache features.")
        key = f"reference_prefix_{prefix}"
        filename = f"{key}.txt"
        reference.save_model(str(args.output / filename), num_iteration=prefix)
        model_paths[key] = filename
        scores[key] = score_cache(lgb.Booster(model_file=str(args.output / filename)), validation, args.threads)
        assess(key, [(key, 1.0)])
        for calibration in args.calibration:
            assess(f"reference_{prefix}_half_{calibration}", [("reference", 0.5), (key, 0.5)], calibration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/parallel/cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/parallel/ranker-search"))
    parser.add_argument("--reference", type=Path, default=Path("artifacts/ensemble/ranker.txt"))
    parser.add_argument("--models", choices=("listwise", "weighted", "continuation", "cutoff_metric", "standard"), nargs="*",
                        default=("listwise", "weighted"))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=120)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--hard-negatives", type=int, default=145)
    parser.add_argument("--random-negatives", type=int, default=96)
    parser.add_argument("--reuse", action="store_true", help="Score previously fitted models in the output directory.")
    parser.add_argument("--reference-prefixes", type=int, nargs="*", default=())
    parser.add_argument("--calibration", choices=("cutoff", "central_range", "reciprocal_rank"), nargs="+",
                        default=("cutoff",))
    args = parser.parse_args()
    if min(args.threads, args.iterations, args.hard_negatives) < 1 or args.random_negatives < 0:
        parser.error("Use positive thread, iteration and hard-negative counts, and a nonnegative random count.")
    run(args)


if __name__ == "__main__":
    main()
