"""Fit an independent CatBoost query ranker on the head of a Deezer candidate slate."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

from .boosted_search import persist_winner, write_json
from .ranker_search import CachedSplit, evaluate_blend, validation_metrics
from .union_head_ranker import training_boundary
from .wide_ranker import FeaturePlan, PRIOR_FEATURES, ranker_head, relative_defaults, replace_head


OBJECTIVES = {
    "query-softmax": "QuerySoftMax",
    "yeti-ndcg": "YetiRank:mode=NDCG;top=50;dcg_denominator=LogPosition;permutations=3",
}


def catboost_bindings(deps):
    if deps is not None:
        sys.path.append(str(deps.resolve()))
    try:
        from catboost import CatBoostRanker, Pool
    except ImportError as error:
        raise ImportError("CatBoost must be available in the optional dependency folder or current environment.") from error
    return CatBoostRanker, Pool


def build_training(split, plan, first_group, limit, scale):
    features, labels, lengths = [], [], []
    for lo, hi in zip(split.offsets[first_group:-1], split.offsets[first_group + 1:], strict=True):
        rows, values, _ = ranker_head(split.ids[lo:hi], split.features[lo:hi], split.reference[lo:hi], plan, limit, scale)
        target = split.labels[lo:hi][rows]
        if not target.any() or target.all():
            continue
        features.append(values)
        labels.append(target)
        lengths.append(len(rows))
    if not lengths:
        raise ValueError("The prior-unseen groups have no relevant and irrelevant candidates in their heads.")
    return np.concatenate(features), np.concatenate(labels), np.asarray(lengths, dtype=np.int32)


def head_score(reference, rows, prior, prediction, weight):
    if weight == 1.0:
        return replace_head(reference, rows, prediction)
    values = evaluate_blend({"reference": prior, "catboost": prediction},
                            [("reference", 1 - weight), ("catboost", weight)], (0, len(rows)), "cutoff")
    return replace_head(reference, rows, values)


def load_predictor(spec_path):
    """Return the project's standard single-slate scoring callable."""
    path = Path(spec_path)
    recipe = json.loads(path.read_text(encoding="utf-8"))
    if recipe["model"] is None:
        return lambda ids, features, fusion, scenario, reference: reference
    deps = path.parent / recipe["dependencies"] if recipe["dependencies"] else None
    CatBoostRanker, _ = catboost_bindings(deps)
    plan = FeaturePlan(tuple(recipe["raw_feature_names"]), tuple(recipe["relative_features"]))
    model = CatBoostRanker()
    model.load_model(str(path.parent / recipe["model"]))
    if model.feature_names_ != [*plan.feature_names, *PRIOR_FEATURES]:
        raise ValueError("The saved CatBoost model does not match the slate feature schema.")

    def predict(ids, features, fusion, scenario, reference):
        rows, values, prior = ranker_head(ids, features, reference, plan, recipe["top"], recipe["prior_scale"])
        prediction = np.asarray(model.predict(values, thread_count=1))
        return head_score(reference, rows, prior, prediction, recipe["model_weight"])

    return predict


def run(args):
    CatBoostRanker, Pool = catboost_bindings(args.dependencies)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((args.cache / "meta.json").read_text(encoding="utf-8"))
    names = tuple(metadata["feature_names"])
    plan = FeaturePlan(names, relative_defaults(names))
    train = CachedSplit.read(args.cache, "train")
    original_group_count = training_boundary(train, metadata)
    values, labels, lengths = build_training(train, plan, original_group_count, args.top, args.prior_scale)
    print(f"Training {args.objective} on {len(labels):,} head candidates from {len(lengths):,} unseen playlists",
          flush=True)
    pool = Pool(values, label=labels, group_id=np.repeat(np.arange(len(lengths), dtype=np.int32), lengths),
                feature_names=[*plan.feature_names, *PRIOR_FEATURES], thread_count=args.threads)
    del values, labels

    validation = CachedSplit.read(args.cache, "validation")
    spans = list(zip(validation.offsets[:-1], validation.offsets[1:], strict=True))
    prepared = [ranker_head(validation.ids[lo:hi], validation.features[lo:hi], validation.reference[lo:hi],
                            plan, args.top, args.prior_scale) for lo, hi in spans]
    validation_values = np.concatenate([values for _, values, _ in prepared])
    dependencies = os.path.relpath(args.dependencies.resolve(), args.output.resolve()) if args.dependencies else None
    report = {"objective": args.objective, "excluded_groups": original_group_count,
              "training_groups": len(lengths), "training_candidates": int(lengths.sum()), "trials": {}}
    best = (-np.inf, None)

    def assess(name, scores, model_file=None, weight=0.0):
        nonlocal best
        metrics = validation_metrics(validation, scores)
        score = metrics["overall"]["score"]
        print(f"{name}: {score:.8f}", flush=True)
        report["trials"][name] = metrics
        if score > best[0]:
            best = score, name
            recipe = {"selected": name, "validation_score": score, "model": model_file,
                      "model_weight": weight, "raw_feature_names": names, "relative_features": plan.relative_names,
                      "top": args.top, "prior_scale": args.prior_scale, "dependencies": dependencies}
            persist_winner(args.output, validation, scores, recipe)
        report["selected"], report["score"] = best[1], best[0]

    assess("reference", validation.reference)
    write_json(args.output / "metrics.json", report)
    model, fitted = None, 0
    for checkpoint in sorted({count for count in (50, 100, args.iterations) if count <= args.iterations}):
        print(f"Fitting trees {fitted + 1}–{checkpoint}", flush=True)
        challenger = CatBoostRanker(iterations=checkpoint - fitted, loss_function=OBJECTIVES[args.objective],
                                    learning_rate=0.08, depth=6, l2_leaf_reg=7.0, border_count=32,
                                    bootstrap_type="Bernoulli", subsample=0.85, sampling_unit="Group", rsm=0.65,
                                    thread_count=args.threads, random_seed=2026 + fitted,
                                    allow_writing_files=False, verbose=25)
        challenger.fit(pool, init_model=model)
        model, fitted = challenger, checkpoint
        if model.tree_count_ != checkpoint:
            raise RuntimeError("CatBoost continuation produced an unexpected tree count.")
        model_file = f"catboost_{checkpoint}.cbm"
        model.save_model(str(args.output / model_file))
        prediction = np.asarray(model.predict(validation_values, thread_count=args.threads))
        for weight in (0.40, 0.70, 1.0):
            scores = np.empty(len(validation.reference), dtype=np.float64)
            first = 0
            for (lo, hi), (rows, _, prior) in zip(spans, prepared, strict=True):
                last = first + len(rows)
                scores[lo:hi] = head_score(validation.reference[lo:hi], rows, prior, prediction[first:last], weight)
                first = last
            assess(f"catboost_{checkpoint}_{weight:.2f}", scores, model_file, weight)
        write_json(args.output / "metrics.json", report)
    print(f"Selected {best[1]} at {best[0]:.8f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/highscore/cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore/catboost"))
    parser.add_argument("--dependencies", type=Path, default=Path("artifacts/highscore/catboost-deps"))
    parser.add_argument("--objective", choices=tuple(OBJECTIVES), default="query-softmax")
    parser.add_argument("--top", type=int, default=192)
    parser.add_argument("--prior-scale", type=float, default=2.5)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=160)
    args = parser.parse_args()
    if args.top < 50 or min(args.threads, args.iterations) < 1 or args.prior_scale <= 0:
        parser.error("Use at least 50 head tracks, positive threads and iterations, and positive prior scaling.")
    run(args)


if __name__ == "__main__":
    main()
