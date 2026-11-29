"""Train a two-slate stack from out-of-fold candidate predictions."""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np

from .boosted_search import persist_winner, write_json
from .ranker_search import CachedSplit, evaluate_blend, validation_metrics
from .union_head_ranker import UnionPlan, joined_labels, load_predictor as load_union, slate, training_boundary
from .wide_ranker import FeaturePlan, PRIOR_FEATURES, ranker_head, relative_defaults, replace_head, score_model


STACK_FEATURES = tuple(f"stack_{side}_{signal}" for side in ("left", "right")
                       for signal in ("score", "rank", "in_head", "spread"))


@dataclass
class PreparedHeads:
    features: np.ndarray
    labels: np.ndarray
    prior: np.ndarray
    offsets: np.ndarray
    original_rows: list[np.ndarray]


def feature_plan(names):
    return FeaturePlan(tuple(names), relative_defaults(names))


def prepare_heads(split, plan, first, top):
    features, labels, prior, rows = [], [], [], []
    for group in range(first, len(split.scenario)):
        ids, values, reference, target = slate(split, group)
        selected, head, score = ranker_head(ids, values, reference, plan, top, 2.5)
        rows.append(selected)
        features.append(head)
        labels.append(target[selected])
        prior.append(score)
    offsets = np.r_[0, np.cumsum([len(row) for row in rows], dtype=np.int64)]
    return PreparedHeads(np.concatenate(features), np.concatenate(labels), np.concatenate(prior), offsets, rows)


def assign_folds(scenarios, folds, seed):
    assigned = np.empty(len(scenarios), dtype=np.int8)
    rng = np.random.default_rng(seed)
    for scenario in np.unique(scenarios):
        rows = rng.permutation(np.flatnonzero(scenarios == scenario))
        assigned[rows] = np.arange(len(rows)) % folds
    if len(np.unique(assigned)) != folds:
        raise ValueError("There are too few independent playlists for all stacking folds.")
    return assigned


def group_rows(offsets, groups):
    # These query blocks stay contiguous and in the same order for the ranking objective.
    return np.concatenate([np.arange(offsets[group], offsets[group + 1]) for group in groups])


def base_parameters(threads):
    return {"objective": "lambdarank", "lambdarank_truncation_level": 55, "num_leaves": 31,
            "learning_rate": 0.06, "min_data_in_leaf": 64, "max_bin": 127, "feature_fraction": 0.85,
            "lambda_l2": 2.0, "force_col_wise": True, "num_threads": threads, "verbosity": -1, "seed": 2026}


def fit_base(heads, included, plan, args):
    lengths = np.diff(heads.offsets)
    positives = np.add.reduceat(heads.labels, heads.offsets[:-1], dtype=np.int64)
    groups = np.flatnonzero(included & (positives > 0) & (positives < lengths))
    if not len(groups):
        raise ValueError("A stacking fold has no relevant-irrelevant ranking pairs.")
    rows = group_rows(heads.offsets, groups)
    dataset = lgb.Dataset(heads.features[rows], label=heads.labels[rows], init_score=heads.prior[rows],
                          group=lengths[groups].astype(np.int32), feature_name=[*plan.feature_names, *PRIOR_FEATURES])
    return lgb.train(base_parameters(args.threads), dataset, num_boost_round=args.base_trees), len(groups)


def get_oof(split, first, plan, assigned, side, args):
    heads = prepare_heads(split, plan, first, args.base_top)
    residual = np.full(len(heads.labels), np.nan, dtype=np.float64)
    for fold in range(args.folds):
        heldout = assigned == fold
        model, fitted_groups = fit_base(heads, ~heldout, plan, args)
        rows = group_rows(heads.offsets, np.flatnonzero(heldout))
        residual[rows] = score_model(model, heads.features[rows], args.threads, model.num_trees())
        print(f"{side} fold {fold + 1}/{args.folds}: fitted {fitted_groups:,}, scored {heldout.sum():,} playlists",
              flush=True)
    if not np.isfinite(residual).all():
        raise ValueError("The base learner did not produce one finite OOF score for every candidate.")
    predictions = []
    for group, rows in enumerate(heads.original_rows):
        lo, hi = heads.offsets[group:group + 2]
        _, _, prior, _ = slate(split, group + first)
        predictions.append(replace_head(prior, rows, heads.prior[lo:hi] + residual[lo:hi]))
    model, fitted_groups = fit_base(heads, np.ones(len(assigned), dtype=bool), plan, args)
    model.save_model(str(args.output / f"{side}.txt"))
    print(f"{side} full refit: {fitted_groups:,} playlists", flush=True)
    return model, predictions


def base_predictions(ids, features, reference, plan, top, model):
    rows, values, prior = ranker_head(ids, features, reference, plan, top, 2.5)
    correction = model.predict(values, raw_score=True, num_threads=1)
    return replace_head(reference, rows, prior + correction)


def stacked_group(plan, left, right, left_base, right_base):
    ids, rows, prior, left_indices, right_indices = plan.join(*left, *right)
    left_score, (left_rank, _, left_head, left_spread) = plan.signals(left[0], left_base, left_indices)
    right_score, (right_rank, _, right_head, right_spread) = plan.signals(right[0], right_base, right_indices)
    stacked = np.column_stack((rows, left_score.astype(np.float32), left_rank, left_head, left_spread,
                               right_score.astype(np.float32), right_rank, right_head, right_spread))
    initial = 0.4 * prior + 0.75 * (left_score + right_score)
    return ids, stacked, initial, left_indices, right_indices


def verify_groups(left, left_start, right, right_start):
    if (not np.array_equal(left.scenario[left_start:], right.scenario[right_start:])
            or not np.array_equal(left.target_count[left_start:], right.target_count[right_start:])):
        raise ValueError("The two caches do not have aligned scenario masks and hidden-track counts.")


def stack_cache(left, right, left_start, right_start, plan, predictions, anchor=None, training=False):
    ids, features, prior, labels, lengths, scenarios, target_counts, anchors = [], [], [], [], [], [], [], []
    for group, (left_base, right_base) in enumerate(zip(*predictions, strict=True)):
        left_ids, left_features, left_prior, left_labels = slate(left, left_start + group)
        right_ids, right_features, right_prior, right_labels = slate(right, right_start + group)
        left_row, right_row = (left_ids, left_features, left_prior), (right_ids, right_features, right_prior)
        tracks, values, initial, left_rows, right_rows = stacked_group(plan, left_row, right_row, left_base, right_base)
        group_labels = joined_labels(left_labels, left_rows, right_labels, right_rows)
        if training and (not group_labels.any() or group_labels.all()):
            continue
        scenario = left.scenario[left_start + group]
        ids.append(tracks)
        features.append(values)
        prior.append(initial)
        labels.append(group_labels)
        lengths.append(len(tracks))
        scenarios.append(scenario)
        target_counts.append(left.target_count[left_start + group])
        if anchor is not None:
            anchor_ids, anchor_scores = anchor(*left_row, *right_row, scenario)
            if not np.array_equal(anchor_ids, tracks):
                raise ValueError("The inference-only anchor must use the same union candidate IDs.")
            anchors.append(anchor_scores)
    if not lengths:
        raise ValueError("There are no eligible groups for the stacking model.")
    offsets = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
    split = CachedSplit(np.concatenate(features), np.concatenate(ids), np.concatenate(labels), offsets,
                        np.asarray(target_counts), np.asarray(scenarios), np.zeros(offsets[-1], dtype=np.float32),
                        np.concatenate(prior))
    return split, np.concatenate(anchors) if anchors else None


def evaluation_predictions(split, plan, model, top):
    values = []
    for group in range(len(split.scenario)):
        ids, rows, prior, _ = slate(split, group)
        values.append(base_predictions(ids, rows, prior, plan, top, model))
    return values


def load_predictor(spec_path, left_feature_names=None, right_feature_names=None):
    """Return a callable accepting two candidate slates and the playlist scenario."""
    path = Path(spec_path)
    recipe = json.loads(path.read_text(encoding="utf-8"))
    names = tuple(recipe["left_names"]), tuple(recipe["right_names"])
    if ((left_feature_names is not None and tuple(left_feature_names) != names[0])
            or (right_feature_names is not None and tuple(right_feature_names) != names[1])):
        raise ValueError("The input slates do not match the saved stack's feature schema.")
    anchor = load_union(path.parent / recipe["anchor_recipe"], *names) if recipe["anchor_recipe"] else None
    if recipe["stack_weight"] == 0.0:
        return anchor
    plan = UnionPlan(*names, recipe["top"])
    left_plan, right_plan = map(feature_plan, names)
    left_model, right_model = [lgb.Booster(model_file=str(path.parent / name)) for name in recipe["base_models"]]
    meta = lgb.Booster(model_file=str(path.parent / recipe["meta_model"])) if recipe["meta_model"] else None
    if (left_model.feature_name() != [*left_plan.feature_names, *PRIOR_FEATURES]
            or right_model.feature_name() != [*right_plan.feature_names, *PRIOR_FEATURES]
            or (meta is not None and meta.feature_name() != [*plan.feature_names, *STACK_FEATURES])):
        raise ValueError("A saved model does not match the stack feature schema.")

    def predict(left_ids, left_features, left_scores, right_ids, right_features, right_scores, scenario):
        left, right = (left_ids, left_features, left_scores), (right_ids, right_features, right_scores)
        left_base = base_predictions(*left, left_plan, recipe["base_top"], left_model)
        right_base = base_predictions(*right, right_plan, recipe["base_top"], right_model)
        ids, values, initial, _, _ = stacked_group(plan, left, right, left_base, right_base)
        correction = meta.predict(values, raw_score=True, num_threads=1) if meta is not None else 0.0
        predicted = initial + correction
        if anchor is None:
            return ids, predicted
        anchor_ids, anchor_scores = anchor(*left, *right, scenario)
        if not np.array_equal(anchor_ids, ids):
            raise ValueError("The serving anchor emitted different candidate IDs.")
        weight = recipe["stack_weight"]
        scores = evaluate_blend({"anchor": anchor_scores, "stack": predicted},
                                [("anchor", 1 - weight), ("stack", weight)], (0, len(ids)), "cutoff")
        return ids, scores

    return predict


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    paths = args.left_cache, args.right_cache
    metadata = [json.loads((path / "meta.json").read_text(encoding="utf-8")) for path in paths]
    names = tuple(meta["feature_names"] for meta in metadata)
    plan = UnionPlan(*names, args.top)
    plans = tuple(map(feature_plan, names))
    left, right = [CachedSplit.read(path, "train") for path in paths]
    starts = training_boundary(left, metadata[0]), training_boundary(right, metadata[1])
    verify_groups(left, starts[0], right, starts[1])
    assigned = assign_folds(left.scenario[starts[0]:], args.folds, seed=2026)
    left_model, left_oof = get_oof(left, starts[0], plans[0], assigned, "left", args)
    right_model, right_oof = get_oof(right, starts[1], plans[1], assigned, "right", args)
    training, _ = stack_cache(left, right, *starts, plan, (left_oof, right_oof), training=True)
    del left_oof, right_oof
    print(f"Stack fit: {len(training.ids):,} candidates from {len(training.scenario):,} OOF playlists", flush=True)

    left, right = [CachedSplit.read(path, "validation") for path in paths]
    verify_groups(left, 0, right, 0)
    anchor = load_union(args.anchor_recipe, *names) if args.anchor_recipe else None
    left_eval = evaluation_predictions(left, plans[0], left_model, args.base_top)
    right_eval = evaluation_predictions(right, plans[1], right_model, args.base_top)
    validation, anchor_scores = stack_cache(left, right, 0, 0, plan, (left_eval, right_eval), anchor=anchor)
    del left_eval, right_eval
    report = {"oof_fold_sizes": np.bincount(assigned).tolist(), "training_groups": len(training.scenario),
              "training_candidates": len(training.ids), "trials": {}}
    best = (-np.inf, None)
    saved = set()

    def assess(name, values, weight, model=None, iteration=0):
        nonlocal best
        if weight == 0.0:
            scores = anchor_scores
        elif weight == 1.0:
            scores = values
        else:
            scores = evaluate_blend({"anchor": anchor_scores, "stack": values},
                                    [("anchor", 1 - weight), ("stack", weight)], validation.offsets, "cutoff")
        metrics = validation_metrics(validation, scores)
        score = metrics["overall"]["score"]
        print(f"{name}: {score:.8f}", flush=True)
        report["trials"][name] = metrics
        if score > best[0]:
            best = (score, name)
            model_file = f"stack_{iteration}.txt" if model is not None else None
            if model_file and model_file not in saved:
                model.save_model(str(args.output / model_file), num_iteration=iteration)
                saved.add(model_file)
            anchor_path = os.path.relpath(args.anchor_recipe.resolve(), args.output.resolve()) if weight < 1 else None
            recipe = {"selected": name, "validation_score": score, "stack_weight": weight,
                      "left_names": names[0], "right_names": names[1], "top": args.top, "base_top": args.base_top,
                      "base_models": ["left.txt", "right.txt"], "meta_model": model_file, "anchor_recipe": anchor_path}
            persist_winner(args.output, validation, scores, recipe)
        report["selected"], report["score"] = best[1], best[0]

    if anchor is not None:
        assess("anchor", 0.0, 0.0)
    assess("base_stack", validation.reference, 1.0)
    write_json(args.output / "metrics.json", report)
    data = lgb.Dataset(training.features, label=training.labels, init_score=training.reference,
                       group=np.diff(training.offsets).astype(np.int32), feature_name=[*plan.feature_names, *STACK_FEATURES])
    checkpoints = {args.iterations, min(60, args.iterations)}

    def checkpoint(environment):
        iteration = environment.iteration + 1
        if iteration not in checkpoints:
            return
        residual = score_model(environment.model, validation.features, args.threads, iteration)
        for weight in (0.5, 1.0) if anchor is not None else (1.0,):
            assess(f"stack_{iteration}_{weight:.2f}", validation.reference + residual, weight,
                   environment.model, iteration)
        write_json(args.output / "metrics.json", report)

    parameters = base_parameters(args.threads)
    parameters.update(num_leaves=47, learning_rate=0.048, min_data_in_leaf=52, lambda_l2=3.0)
    lgb.train(parameters, data, num_boost_round=args.iterations, callbacks=[checkpoint])
    print(f"Selected {best[1]} at {best[0]:.8f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left-cache", type=Path, default=Path("artifacts/highscore/cache"))
    parser.add_argument("--right-cache", type=Path, default=Path("artifacts/highscore-metadata/cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore/stacked-slates"))
    parser.add_argument("--anchor-recipe", type=Path, default=Path("artifacts/highscore/union-head-extended/recipe.json"))
    parser.add_argument("--top", type=int, default=150)
    parser.add_argument("--base-top", type=int, default=200)
    parser.add_argument("--base-trees", type=int, default=55)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=120)
    args = parser.parse_args()
    if (args.top < 50 or args.base_top < args.top or not 2 <= args.folds <= 20
            or min(args.base_trees, args.threads, args.iterations) < 1):
        parser.error("Use heads of at least 50 tracks, a base covering the union head, 2–20 folds, and positive counts.")
    run(args)


if __name__ == "__main__":
    main()
