"""Train a boundary classifier on cross-fitted C+pair residual scores."""

import argparse
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import lightgbm as lgb
import numpy as np

from .boosted_search import persist_winner, write_json
from .ranker_search import CachedSplit, validation_metrics
from .stacked_slates import assign_folds, group_rows
from .tail_ranker import (DROP_START, PROMOTE_END, TOP, Policy, TailPlan, TailSpecialist, possible_moves,
                          probabilities_for, promotion_order, select_policy, split_groups, train_model)
from .union_head_ranker import slate, training_boundary
from .wide_ranker import (PRIOR_FEATURES, FeaturePlan, SlateSequence, load_predictor as load_wide,
                          ranker_head, replace_head)


@dataclass(frozen=True)
class PreparedHeads:
    features: np.ndarray
    labels: np.ndarray
    margins: np.ndarray
    offsets: np.ndarray
    source_rows: np.ndarray


def prepare_heads(split, first, plan, top, scale, staging):
    counts = np.minimum(np.diff(split.offsets)[first:], top)
    if np.any(counts <= 0):
        raise ValueError("Cross-fitting needs a nonempty candidate slate for each appended playlist.")
    offsets = np.r_[0, np.cumsum(counts, dtype=np.int64)]
    width = len(plan.feature_names) + len(PRIOR_FEATURES)
    features = np.lib.format.open_memmap(staging, mode="w+", dtype=np.float32, shape=(int(offsets[-1]), width))
    labels = np.empty(offsets[-1], dtype=np.uint8)
    margins = np.empty(offsets[-1], dtype=np.float64)
    rows = np.empty(offsets[-1], dtype=np.int32)
    for index, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:], strict=True), first):
        ids, values, reference, target = slate(split, index)
        chosen, head, prior = ranker_head(ids, values, reference, plan, top, scale)
        features[lo:hi], margins[lo:hi] = head, prior
        labels[lo:hi], rows[lo:hi] = target[chosen], chosen
    features.flush()
    return PreparedHeads(features, labels, margins, offsets, rows)


def train_base(heads, indices, names, counts, args):
    rows = SlateSequence(heads, indices, FeaturePlan(names, ()))
    selected = group_rows(heads.offsets, indices)
    hidden = np.maximum(counts[indices], 1)
    group_weights = np.clip((np.median(hidden) / hidden) ** 0.45, 0.35, 2.5)
    weights = np.repeat((group_weights / group_weights.mean()).astype(np.float32), rows.sizes)
    data = lgb.Dataset(rows, label=heads.labels[selected], init_score=heads.margins[selected],
                       group=rows.sizes.astype(np.int32), weight=weights, feature_name=list(names))
    params = {"objective": "lambdarank", "lambdarank_truncation_level": 65, "learning_rate": 0.055,
              "num_leaves": 63, "min_data_in_leaf": 64, "max_bin": 127, "lambda_l2": 2.0,
              "feature_fraction": 0.9, "data_sample_strategy": "goss", "force_col_wise": True,
              "num_threads": args.threads, "verbosity": -1, "seed": args.seed}
    started = monotonic()

    def progress(state):
        iteration = state.iteration + 1
        if iteration % 40 == 0 and iteration < args.base_trees:
            print(f"Base fold: {iteration}/{args.base_trees} trees in {monotonic() - started:.1f}s", flush=True)

    return lgb.train(params, data, num_boost_round=args.base_trees, callbacks=[progress])


def predict_rows(model, features, indices, threads):
    result = np.empty(len(indices), dtype=np.float64)
    for start in range(0, len(indices), 32_768):
        end = start + 32_768
        batch = np.asarray(features[indices[start:end]], order="C")
        result[start:end] = model.predict(batch, raw_score=True, num_threads=threads)
    return result


def cross_fit(split, first, fitting, development, blueprint, args):
    feature_plan = FeaturePlan(tuple(blueprint["raw_feature_names"]), tuple(blueprint["relative_features"]))
    names = (*feature_plan.feature_names, *PRIOR_FEATURES)
    groups = fitting - first
    dev = development - first
    assignments = assign_folds(split.scenario[fitting], args.folds, args.seed)
    reference = np.array(split.reference, dtype=np.float64, copy=True)
    print(f"Staging top-{args.base_top} residual training rows for {len(groups) + len(dev):,} appended playlists",
          flush=True)
    with TemporaryDirectory(dir=args.output, prefix="base-features-") as temporary:
        heads = prepare_heads(split, first, feature_plan, args.base_top, blueprint["prior_scale"],
                              Path(temporary) / "heads.npy")
        positives = np.add.reduceat(heads.labels, heads.offsets[:-1], dtype=np.int64)
        eligible = (positives > 0) & (positives < np.diff(heads.offsets))
        corrections = np.full(len(heads.labels), np.nan, dtype=np.float64)
        dev_rows = group_rows(heads.offsets, dev)
        dev_corrections = np.zeros(len(dev_rows), dtype=np.float64)
        fold_report = []
        for fold in range(args.folds):
            fit = groups[(assignments != fold) & eligible[groups]]
            test = groups[assignments == fold]
            if not len(fit):
                raise ValueError(f"Base fold {fold + 1} has no independently labeled ranking pairs.")
            started = monotonic()
            model = train_base(heads, fit, names, split.target_count[first:], args)
            held_rows = group_rows(heads.offsets, test)
            corrections[held_rows] = predict_rows(model, heads.features, held_rows, args.threads)
            dev_corrections += predict_rows(model, heads.features, dev_rows, args.threads)
            fold_report.append({"fit_groups": len(fit), "oof_groups": len(test)})
            print(f"Base fold {fold + 1}/{args.folds}: {len(fit):,} fit, {len(test):,} OOF, "
                  f"{len(dev):,} development playlists in {monotonic() - started:.1f}s", flush=True)
        corrections[dev_rows] = dev_corrections / args.folds
        if not np.isfinite(corrections).all():
            raise ValueError("The fold models did not cover every appended candidate head.")

        for local, (lo, hi) in enumerate(zip(heads.offsets[:-1], heads.offsets[1:], strict=True), first):
            start, end = split.offsets[local:local + 2]
            strong_head = heads.margins[lo:hi] + blueprint["wide_weight"] * corrections[lo:hi]
            reference[start:end] = replace_head(split.reference[start:end], heads.source_rows[lo:hi], strong_head)
        del heads
    return replace(split, reference=reference), fold_report


def boundary_moves(ids, features, prior, order, specialist):
    known_ids, probabilities = specialist.probabilities(ids, features, prior)
    ordered = order[:PROMOTE_END + 1]
    likelihood = probabilities_for(ids[ordered], known_ids, probabilities)
    values = prior[ordered]
    tied = np.flatnonzero(values[1:] == values[:-1])
    likelihood[tied] = np.nan
    likelihood[tied + 1] = np.nan
    return possible_moves(likelihood[:PROMOTE_END])


def revised_scores(ids, features, prior, scenario, specialist):
    policy = specialist.policy
    if not policy.replacements or (policy.scenario is not None and policy.scenario != scenario):
        return prior
    order = np.lexsort((ids, -prior))
    moves = boundary_moves(ids, features, prior, order, specialist)
    positions = promotion_order(len(order), moves, scenario, policy)
    changed = np.flatnonzero(positions != np.arange(len(order)))
    if not len(changed):
        return prior
    result = prior.copy()
    # Exchange the original scores so downstream slate fusion keeps the same score scale.
    result[order[positions[changed]]] = prior[order[changed]]
    return result


def development_records(split, groups, specialist):
    for group in groups:
        ids, features, prior, labels = slate(split, group)
        order = np.lexsort((ids, -prior))
        moves = boundary_moves(ids, features, prior, order, specialist)
        yield split.scenario[group], split.target_count[group], labels[order[:PROMOTE_END]], moves


def load_predictor(spec_path):
    """Load a single-slate scorer using the saved C+pair model and boundary classifier."""
    path = Path(spec_path)
    recipe = json.loads(path.read_text(encoding="utf-8"))
    base = load_wide(path.parent / recipe["base_recipe"])
    plan = TailPlan(recipe["raw_feature_names"], recipe["train_first"], recipe["train_last"])
    model = lgb.Booster(model_file=str(path.parent / recipe["boundary_model"]))
    if model.feature_name() != list(plan.feature_names):
        raise ValueError("The saved boundary classifier has different columns from its recipe.")
    classifier = TailSpecialist(model, plan, Policy(**recipe["policy"]))

    def predict(ids, features, fusion, scenario, reference):
        prior = base(ids, features, fusion, scenario, reference)
        return revised_scores(ids, features, prior, scenario, classifier)

    return predict


def evaluate(args, classifier, recipe, blueprint):
    holdout = CachedSplit.read(args.cache, "validation")
    base = load_wide(args.base_recipe)
    prior = np.empty(len(holdout.ids), dtype=np.float64)
    predicted = np.empty_like(prior)
    for row, (lo, hi) in enumerate(zip(holdout.offsets[:-1], holdout.offsets[1:], strict=True)):
        ids, features, reference, _ = slate(holdout, row)
        scenario = str(holdout.scenario[row])
        strong = base(ids, features, holdout.fusion[lo:hi], scenario, reference)
        prior[lo:hi] = strong
        predicted[lo:hi] = revised_scores(ids, features, strong, scenario, classifier)
    frozen = validation_metrics(holdout, prior)
    if ("validation_score" in blueprint
            and not np.isclose(frozen["overall"]["score"], blueprint["validation_score"], rtol=0, atol=1e-10)):
        raise ValueError("The frozen C+pair validation score did not reproduce on the supplied candidate cache.")
    changed = validation_metrics(holdout, predicted)
    recipe["validation_score"] = changed["overall"]["score"]
    persist_winner(args.output, holdout, predicted, recipe)
    return {"frozen_pair": frozen, "boundary": changed,
            "changed_playlists": int(np.count_nonzero(np.logical_or.reduceat(prior != predicted, holdout.offsets[:-1])))}


def run(args):
    metadata = json.loads((args.cache / "meta.json").read_text(encoding="utf-8"))
    blueprint = json.loads(args.base_recipe.read_text(encoding="utf-8"))
    names = tuple(metadata["feature_names"])
    if (tuple(blueprint.get("raw_feature_names", ())) != names or blueprint["cache_sources"] != metadata["sources"]
            or not blueprint.get("model") or blueprint.get("rerank_top", 0) < args.base_top):
        raise ValueError("Use the single frozen residual C+pair recipe matching the candidate cache.")
    args.output.mkdir(parents=True, exist_ok=False)
    training = CachedSplit.read(args.cache, "train")
    first = training_boundary(training, metadata)
    fitting, dev = split_groups(training, first, args.development_fraction, args.seed)
    strong, folds = cross_fit(training, first, fitting, dev, blueprint, args)
    plan = TailPlan(names, args.train_first, args.train_last)
    model = train_model(strong, fitting, plan, args.tail_trees, args.threads)
    classifier = TailSpecialist(model, plan, Policy(0, 0.0, None))
    policy, policies = select_policy(list(development_records(strong, dev, classifier)))
    classifier.policy = policy
    model.save_model(str(args.output / "boundary.txt"))
    recipe = {"boundary_model": "boundary.txt",
              "base_recipe": os.path.relpath(args.base_recipe.resolve(), args.output.resolve()),
              "raw_feature_names": names, "cache_sources": metadata["sources"],
              "rerank_top": blueprint["rerank_top"], "train_first": args.train_first, "train_last": args.train_last,
              "policy": policy.__dict__, "split_seed": args.seed, "folds": args.folds,
              "base_top": args.base_top, "base_trees": args.base_trees, "tail_trees": args.tail_trees}
    write_json(args.output / "recipe.json", recipe)
    print(f"Development-only policy frozen: {policy}", flush=True)
    result = evaluate(args, classifier, recipe, blueprint)
    report = {"fit_playlists": len(fitting), "development_playlists": len(dev), "folds": folds,
              "development_policies": policies, "policy": policy.__dict__, "holdout": result}
    write_json(args.output / "metrics.json", report)
    print(f"Frozen C+pair {result['frozen_pair']['overall']['score']:.8f}; "
          f"boundary {result['boundary']['overall']['score']:.8f} on {result['changed_playlists']:,} "
          "changed playlists", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/highscore-large-joint-pairs/cache"))
    parser.add_argument("--base-recipe", type=Path, default=Path("artifacts/highscore-large-joint-pairs/ranker/recipe.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore-large-joint-pairs/crossfit-boundary"))
    parser.add_argument("--base-top", type=int, default=200)
    parser.add_argument("--base-trees", type=int, default=160)
    parser.add_argument("--tail-trees", type=int, default=96)
    parser.add_argument("--folds", type=int, choices=(2, 3), default=3)
    parser.add_argument("--train-first", type=int, default=25)
    parser.add_argument("--train-last", type=int, default=140)
    parser.add_argument("--development-fraction", type=float, default=0.15)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    if (not 1 <= args.train_first <= DROP_START or not PROMOTE_END <= args.train_last <= args.base_top
            or not 0 < args.development_fraction < 1 or min(args.base_trees, args.tail_trees, args.threads) < 1):
        parser.error("Use positive training budgets and a boundary band that covers ranks 41 through 100.")
    run(args)


if __name__ == "__main__":
    main()
