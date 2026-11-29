"""Fit and compare rankers on the pattern-enhanced candidate shortlist."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from .__main__ import K, scores_for
from .boosted_retrieval import PatternKNN
from .ranker_search import CachedSplit, evaluate_blend, validation_metrics


def pattern_features(values, selected=None):
    pattern = values[:, -len(PatternKNN.feature_names):]
    scale = np.maximum(pattern.max(axis=0), 1e-8)
    if selected is not None:
        values, pattern = values[selected], pattern[selected]
    return np.column_stack((values, pattern / scale))


def sample_training(split, seed, full_set=False):
    rng = np.random.default_rng(seed)
    features, labels, sizes, target_counts = [], [], [], []
    for lo, hi, count in zip(split.offsets[:-1], split.offsets[1:], split.target_count, strict=True):
        target = split.labels[lo:hi]
        positive = np.flatnonzero(target)
        negative = np.flatnonzero(target == 0)
        if not len(positive) or not len(negative):
            continue

        block = split.features[lo:hi]
        if full_set:
            features.append(pattern_features(block))
            labels.append(target)
        else:
            track_ids = split.ids[lo:hi]
            negative = negative[np.lexsort((track_ids[negative], -split.fusion[lo:hi][negative]))]
            core, remainder = negative[:135], negative[135:]
            motif = block[:, -len(PatternKNN.feature_names):]
            priority = (motif / np.maximum(motif.max(axis=0), 1e-8)).sum(axis=1)
            remainder = remainder[np.lexsort((track_ids[remainder], -priority[remainder]))]
            strongest, remainder = remainder[:65], remainder[65:]
            random = rng.choice(remainder, min(85, len(remainder)), replace=False)
            chosen = np.sort(np.r_[positive, core, strongest, random])
            features.append(pattern_features(block, chosen))
            labels.append(target[chosen])
        sizes.append(len(labels[-1]))
        target_counts.append(count)
    if not sizes:
        raise ValueError("No training playlist had a relevant and an irrelevant candidate.")
    return np.concatenate(features), np.concatenate(labels), np.asarray(sizes), np.asarray(target_counts)


def fit_ranker(kind, features, labels, group_sizes, target_counts, feature_names, args):
    parameters = {"max_bin": 95, "force_col_wise": True, "num_threads": args.threads, "verbosity": -1,
                  "seed": args.seed, "learning_rate": 0.055, "num_leaves": 45, "min_data_in_leaf": 55,
                  "feature_fraction": 0.85, "lambda_l2": 2.0}
    group, weight = None, None
    if kind == "full":
        group = group_sizes
        parameters.update(objective="lambdarank", lambdarank_truncation_level=60, max_bin=127,
                          learning_rate=0.06, num_leaves=47, min_data_in_leaf=40, feature_fraction=0.9,
                          lambda_l2=1.0)
    elif kind == "lambda":
        group = group_sizes
        parameters.update(objective="lambdarank", lambdarank_truncation_level=68)
    else:
        # Fewer hidden items put more per-track weight on a playlist's recall.
        playlist_weights = np.clip(np.sqrt(35.0 / target_counts), 0.40, 2.2)
        weight = np.repeat(playlist_weights / playlist_weights.mean(), group_sizes)
        parameters.update(objective="binary", num_leaves=51, min_data_in_leaf=70)
    data = lgb.Dataset(features, label=labels, group=group, weight=weight, feature_name=feature_names)
    print(f"Training pattern {kind} on {len(labels):,} candidates from {len(group_sizes):,} playlists", flush=True)
    return lgb.train(parameters, data, num_boost_round=args.iterations)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def persist_winner(output, split, scores, recipe):
    selected, records = [], []
    for lo, hi, total in zip(split.offsets[:-1], split.offsets[1:], split.target_count, strict=True):
        ids, labels = split.ids[lo:hi], split.labels[lo:hi]
        order = np.lexsort((ids, -scores[lo:hi]))[:K]
        selected.append(ids[order])
        records.append((*scores_for(labels[order], int(total)), labels.sum() / total))
    np.save(output / "validation_scores.npy", scores, allow_pickle=False)
    np.save(output / "validation_top50.npy", np.stack(selected), allow_pickle=False)
    np.save(output / "validation_query_metrics.npy", np.asarray(records), allow_pickle=False)
    write_json(output / "recipe.json", recipe)


def load_predictor(spec_path):
    """Load the saved model mixture for one playlist at inference time."""
    recipe = json.loads(spec_path.read_text(encoding="utf-8"))
    models = {name: lgb.Booster(model_file=str(spec_path.parent / recipe["models"][name]))
              for name, _ in recipe["mixture"] if name != "reference"}
    if any(model.feature_name() != recipe["feature_names"] for model in models.values()):
        raise ValueError("The boosted model has unexpected feature names.")

    def predict(ids, features, fusion, scenario, reference):
        if not models:
            return reference
        if features.shape[1] + len(PatternKNN.feature_names) != len(recipe["feature_names"]):
            raise ValueError("Prediction requires candidates from the boosted retrieval cache.")
        data = pattern_features(features)
        scores = {name: model.predict(data, raw_score=True, num_threads=1) for name, model in models.items()}
        scores["reference"] = reference
        return evaluate_blend(scores, recipe["mixture"], (0, len(ids)))

    return predict


def run(args):
    names = json.loads((args.cache / "meta.json").read_text(encoding="utf-8"))["feature_names"]
    if tuple(names[-len(PatternKNN.feature_names):]) != PatternKNN.feature_names:
        raise ValueError("Pattern search requires the boosted retrieval cache.")
    names += [f"{name}_relative" for name in PatternKNN.feature_names]
    train = CachedSplit.read(args.cache, "train")
    validation = CachedSplit.read(args.cache, "validation")
    args.output.mkdir(parents=True, exist_ok=True)
    experiments, models = {}, {}
    scores_by_kind = {"reference": validation.reference}
    best_name, best_score = None, -1.0

    def assess(name, mixture):
        nonlocal best_name, best_score
        scores = evaluate_blend(scores_by_kind, mixture, validation.offsets)
        metrics = validation_metrics(validation, scores)
        score = metrics["overall"]["score"]
        experiments[name] = {"validation": metrics, "mixture": mixture}
        if score > best_score:
            best_name, best_score = name, score
            recipe = {"selected": name, "validation_score": score, "models": models.copy(),
                      "mixture": mixture, "feature_names": names}
            persist_winner(args.output, validation, scores, recipe)
        print(f"{name}: {score:.6f}", flush=True)
        write_json(args.output / "metrics.json", {"selected": best_name, "score": best_score, "experiments": experiments})

    assess("boosted_reference", [("reference", 1.0)])
    valid_features = np.concatenate([pattern_features(validation.features[lo:hi])
                                     for lo, hi in zip(validation.offsets[:-1], validation.offsets[1:], strict=True)])
    train_mode = None
    for kind in args.models:
        full_set = kind == "full"
        if train_mode != full_set:
            features, labels, group_sizes, target_counts = sample_training(train, args.seed, full_set)
            train_mode = full_set
        ranker = fit_ranker(kind, features, labels, group_sizes, target_counts, names, args)
        model_file = f"pattern_{kind}.txt"
        ranker.save_model(str(args.output / model_file))
        scores = ranker.predict(valid_features, raw_score=True, num_threads=args.threads)
        np.save(args.output / f"validation_{kind}_scores.npy", scores, allow_pickle=False)
        models[kind], scores_by_kind[kind] = model_file, scores
        assess(f"pattern_{kind}", [(kind, 1.0)])
        for weight in (0.20, 0.40, 0.60, 0.80):
            assess(f"pattern_{kind}_{weight:.2f}", [("reference", 1 - weight), (kind, weight)])
    if len(models) > 1:
        for weight in (0.40, 0.65, 0.90):
            mixture = [("reference", 1 - weight), *((name, weight / len(models)) for name in models)]
            assess(f"pattern_combined_{weight:.2f}", mixture)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/parallel/boosted"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/parallel/boosted-search"))
    parser.add_argument("--models", nargs="+", choices=("lambda", "binary", "full"), default=("lambda", "binary"))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=120)
    parser.add_argument("--seed", type=int, default=2028)
    args = parser.parse_args()
    if min(args.threads, args.iterations) <= 0:
        parser.error("Thread and iteration counts must be positive.")
    run(args)


if __name__ == "__main__":
    main()
