"""Fit a streamed XGBoost learning-to-rank model on existing candidate slates."""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np

from .boosted_search import persist_winner, write_json
from .ranker_search import CachedSplit, validation_metrics
from .tail_ranker import split_groups
from .union_head_ranker import slate, training_boundary
from .wide_ranker import FeaturePlan, PRIOR_FEATURES, ranker_head, replace_head


def xgb_module(dependencies):
    if dependencies is not None:
        sys.path.append(str(dependencies.resolve()))
    try:
        import xgboost as xgb
    except ImportError as error:
        raise ImportError("Install optional xgboost-cpu in the requested dependency directory.") from error
    return xgb


def eligible_groups(split, groups, top):
    kept, sizes = [], []
    for group in groups:
        ids, _, reference, labels = slate(split, group)
        rows = np.lexsort((ids, -reference))[:top]
        target = labels[rows]
        if target.any() and not target.all():
            kept.append(group)
            sizes.append(len(rows))
    if not kept:
        raise ValueError("No independently labeled queries have both positive and negative head candidates.")
    return np.asarray(kept), np.asarray(sizes, dtype=np.uint32)


def quantile_training(xgb, split, groups, sizes, plan, args):
    class GroupBatches(xgb.DataIter):
        def __init__(self):
            super().__init__(release_data=True)
            self.start = 0

        def reset(self):
            self.start = 0

        def next(self, input_data):
            selected = groups[self.start:self.start + args.batch_groups]
            if not len(selected):
                return False
            rows, targets, prior = [], [], []
            for group in selected:
                ids, features, reference, labels = slate(split, group)
                head, values, margin = ranker_head(ids, features, reference, plan, args.top, args.prior_scale)
                rows.append(values)
                targets.append(labels[head])
                prior.append(margin.astype(np.float32))
            input_data(data=np.concatenate(rows), label=np.concatenate(targets), base_margin=np.concatenate(prior),
                       feature_names=[*plan.feature_names, *PRIOR_FEATURES])
            self.start += len(selected)
            return True

    data = xgb.QuantileDMatrix(GroupBatches(), max_bin=args.max_bin, nthread=args.threads)
    if data.num_row() != int(sizes.sum()):
        raise ValueError("The streamed row count does not match the training group boundaries.")
    data.set_group(sizes)
    if args.recall_weight:
        targets = split.target_count[groups].astype(np.float32)
        weights = np.clip((np.median(targets) / targets) ** args.recall_weight, 0.4, 2.5)
        data.set_weight(weights / weights.mean())
    return data


@dataclass(frozen=True)
class EvaluationHead:
    split: CachedSplit
    selected: tuple[np.ndarray, ...]
    values: np.ndarray
    margin: np.ndarray


def prepare_eval(split, groups, plan, top, prior_scale):
    ids, labels, reference, selected, values, margin, lengths = [], [], [], [], [], [], []
    for group in groups:
        tracks, features, prior, target = slate(split, group)
        chosen, matrix, baseline = ranker_head(tracks, features, prior, plan, top, prior_scale)
        ids.append(tracks)
        labels.append(target)
        reference.append(prior)
        selected.append(chosen)
        values.append(matrix)
        margin.append(baseline.astype(np.float32))
        lengths.append(len(tracks))
    offsets = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
    # Score evaluation needs the full slate IDs/labels, but only the head features.
    evaluation = CachedSplit(np.empty((0, 0)), np.concatenate(ids), np.concatenate(labels), offsets,
                             split.target_count[groups], split.scenario[groups], np.empty(0), np.concatenate(reference))
    return EvaluationHead(evaluation, tuple(selected), np.concatenate(values), np.concatenate(margin))


def blend_head(reference, head, margin, fitted, weight):
    combined = margin.astype(np.float64) + weight * (fitted.astype(np.float64) - margin)
    return replace_head(reference, head, combined)


def score_evaluation(model, evaluation, weight):
    initial = evaluation.margin
    fitted = model.inplace_predict(evaluation.values, base_margin=initial)
    original = evaluation.split.reference
    scores = np.empty(len(original), dtype=np.float64)
    start = 0
    for lo, hi, head in zip(evaluation.split.offsets[:-1], evaluation.split.offsets[1:], evaluation.selected, strict=True):
        end = start + len(head)
        scores[lo:hi] = blend_head(original[lo:hi], head, initial[start:end], fitted[start:end], weight)
        start = end
    return scores


def load_predictor(spec_path):
    """Return the project's single-slate scoring callable."""
    path = Path(spec_path)
    recipe = json.loads(path.read_text(encoding="utf-8"))
    dependencies = path.parent / recipe["dependencies"] if recipe["dependencies"] else None
    xgb = xgb_module(dependencies)
    plan = FeaturePlan(tuple(recipe["raw_feature_names"]), ())
    model = xgb.Booster(params={"nthread": 1}, model_file=str(path.parent / recipe["model"]))
    if model.feature_names != [*plan.feature_names, *PRIOR_FEATURES]:
        raise ValueError("The XGBoost model does not match the recipe's feature schema.")
    model.set_param({"nthread": 1})

    def predict(ids, features, fusion, scenario, reference):
        head, values, margin = ranker_head(ids, features, reference, plan, recipe["top"], recipe["prior_scale"])
        margin = margin.astype(np.float32)
        fitted = model.inplace_predict(values, base_margin=margin)
        return blend_head(reference, head, margin, fitted, recipe["model_weight"])

    return predict


def run(args):
    xgb = xgb_module(args.dependencies)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((args.cache / "meta.json").read_text(encoding="utf-8"))
    names = tuple(metadata["feature_names"])
    plan = FeaturePlan(names, ())
    training = CachedSplit.read(args.cache, "train")
    start = training_boundary(training, metadata)
    fitting, development_groups = split_groups(training, start, args.development_fraction, args.seed)
    groups, sizes = eligible_groups(training, fitting, args.top)
    development = prepare_eval(training, development_groups, plan, args.top, args.prior_scale)
    print(f"Binning {int(sizes.sum()):,} candidates across {len(plan.feature_names) + len(PRIOR_FEATURES)} "
          f"features for {args.objective}", flush=True)
    binning_started = monotonic()
    data = quantile_training(xgb, training, groups, sizes, plan, args)
    print(f"Binned in {monotonic() - binning_started:.1f}s. Fit on {len(groups):,} playlists with "
          f"{len(development_groups):,} independent development playlists", flush=True)

    report = {"objective": args.objective, "training_groups": len(groups), "training_candidates": data.num_row(),
              "development_groups": len(development_groups), "development_split_seed": args.seed,
              "development_fraction": args.development_fraction, "prior_seen_groups_excluded": start,
              "fit_groups_without_ranking_pairs": len(fitting) - len(groups), "max_bin": args.max_bin,
              "recall_query_weight_exponent": args.recall_weight,
              "development_reference": validation_metrics(development.split, development.split.reference),
              "development_trials": {}}
    best = (-np.inf, None, None)
    marks = {max(1, args.iterations // 3), max(1, 2 * args.iterations // 3), args.iterations}
    checkpoint = args.output / "ranker.ubj"
    started = monotonic()

    class SelectOnDevelopment(xgb.callback.TrainingCallback):
        def after_iteration(self, model, epoch, evals_log):
            nonlocal best
            iteration = epoch + 1
            if iteration not in marks:
                if iteration % 25 == 0:
                    print(f"Trained {iteration} rounds in {monotonic() - started:.1f}s", flush=True)
                return False
            for weight in (0.5, 1.0):
                scores = score_evaluation(model, development, weight)
                metrics = validation_metrics(development.split, scores)
                score = metrics["overall"]["score"]
                name = f"round_{iteration}_weight_{weight:.2f}"
                report["development_trials"][name] = metrics
                if score > best[0]:
                    best = score, iteration, weight
                    model.save_model(str(checkpoint))
                print(f"Development {name}: {score:.8f}", flush=True)
            write_json(args.output / "metrics.json", report)
            return False

    params = {"objective": args.objective, "tree_method": "hist", "device": "cpu", "max_bin": args.max_bin,
              "nthread": args.threads, "seed": args.seed, "learning_rate": 0.055, "max_depth": 7,
              "min_child_weight": 12, "reg_lambda": 5.0, "subsample": 0.9, "colsample_bytree": 0.8,
              "lambdarank_pair_method": "topk", "lambdarank_num_pair_per_sample": 50, "verbosity": 0}
    xgb.train(params, data, num_boost_round=args.iterations, callbacks=[SelectOnDevelopment()])
    del data, training, development

    # The original benchmark is opened only after the experiment's selection is frozen.
    recipe = {"model": checkpoint.name, "raw_feature_names": names, "top": args.top, "rerank_top": args.top,
              "cache_sources": metadata.get("sources", []), "prior_scale": args.prior_scale, "rounds": best[1],
              "model_weight": best[2], "objective": args.objective, "development_score": best[0],
              "dependencies": os.path.relpath(args.dependencies.resolve(), args.output.resolve())
                              if args.dependencies is not None else None}
    write_json(args.output / "recipe.json", recipe)
    validation = CachedSplit.read(args.cache, "validation")
    evaluation = prepare_eval(validation, np.arange(len(validation.scenario)), plan, args.top, args.prior_scale)
    selected = xgb.Booster(params={"nthread": args.threads}, model_file=str(checkpoint))
    selected.set_param({"nthread": args.threads})
    scores = score_evaluation(selected, evaluation, best[2])
    report["validation"] = {"reference": validation_metrics(evaluation.split, evaluation.split.reference),
                            "xgboost": validation_metrics(evaluation.split, scores)}
    recipe["validation_score"] = report["validation"]["xgboost"]["overall"]["score"]
    persist_winner(args.output, evaluation.split, scores, recipe)
    write_json(args.output / "metrics.json", report)
    print(f"Selected on development: {best[1]} rounds, ranker weight {best[2]:.2f}. "
          f"Original holdout score {recipe['validation_score']:.8f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/highscore-large-seeds/cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore-large-seeds/xgb-ranker"))
    parser.add_argument("--dependencies", type=Path)
    parser.add_argument("--objective", choices=("rank:map", "rank:ndcg", "rank:pairwise"), default="rank:map")
    parser.add_argument("--top", type=int, default=300)
    parser.add_argument("--prior-scale", type=float, default=2.5)
    parser.add_argument("--iterations", type=int, default=168)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-bin", type=int, default=63)
    parser.add_argument("--batch-groups", type=int, default=192)
    parser.add_argument("--development-fraction", type=float, default=0.125)
    parser.add_argument("--recall-weight", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    if (args.top < 50 or args.prior_scale <= 0 or args.max_bin < 2 or args.recall_weight < 0
            or min(args.iterations, args.threads, args.batch_groups) < 1 or not 0 < args.development_fraction < 1):
        parser.error("Use at least 50 head candidates, valid training counts and a nonempty development fraction.")
    run(args)


if __name__ == "__main__":
    main()
