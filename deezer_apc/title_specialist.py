"""Fit a supervised title specialist on disjoint appended C ranking playlists."""

import argparse
from collections import defaultdict
from dataclasses import replace
import json
from os.path import relpath
from pathlib import Path
from time import monotonic

import lightgbm as lgb
import numpy as np

from .__main__ import K, scores_for, summarize
from .augment_supervised_title import FEATURE_NAMES
from .c_raw_fusion import verify_alignment
from .ranker_search import CachedSplit, evaluate_blend, validation_metrics
from .slate_fusion import Slate, order_by_score
from .supervised_title import SCENARIOS
from .wide_ranker import (PRIOR_FEATURES, FeaturePlan, load_predictor as load_pair, make_head_training,
                          ranker_head, replace_head)


STRENGTHS = (0.0, 0.20, 0.35, 0.50)


def split_groups(scenarios, excluded, development, seed):
    blocked = np.asarray(excluded)
    if (blocked.ndim != 1 or not len(blocked) or blocked.dtype.kind not in "iu" or blocked.min() < 0
            or blocked.max() >= len(scenarios) or len(np.unique(blocked)) != len(blocked)
            or not np.isin(scenarios[blocked], SCENARIOS).all()):
        raise ValueError("The supervised title checkpoint needs its exact development group indices.")
    rng = np.random.default_rng(seed)
    fitting, heldout = [], []
    for scenario in SCENARIOS:
        available = np.setdiff1d(np.flatnonzero(scenarios == scenario), blocked, assume_unique=True)
        if len(available) <= development:
            raise ValueError(f"Too few disjoint appended groups for {scenario}.")
        groups = rng.permutation(available)
        heldout.extend(groups[:development])
        fitting.extend(groups[development:])
    return np.sort(fitting), np.sort(heldout)


def take_groups(split, groups):
    starts, ends = split.offsets[groups], split.offsets[groups + 1]
    rows = np.concatenate([np.arange(lo, hi, dtype=np.intp) for lo, hi in zip(starts, ends, strict=True)])
    return CachedSplit(split.features[rows], split.ids[rows], split.labels[rows],
                       np.r_[0, np.cumsum(ends - starts, dtype=np.int64)], split.target_count[groups],
                       split.scenario[groups], split.fusion[rows], split.reference[rows])


def fit(split, plan, head, prior_scale, args):
    start = monotonic()
    data, groups, candidates, objective = make_head_training(split, plan, head, prior_scale, 0, .45)
    config = {"objective": objective, "lambdarank_truncation_level": 55,
              "num_leaves": 31, "learning_rate": .055, "min_data_in_leaf": 50,
              "max_bin": 127, "lambda_l2": 3., "feature_fraction": .9,
              "data_sample_strategy": "goss", "top_rate": .2, "other_rate": .1,
              "force_col_wise": True, "num_threads": args.threads, "verbosity": -1, "seed": args.seed}
    model = lgb.train(config, data, num_boost_round=args.iterations)
    print(f"Fit {len(plan.raw_names)} inputs on {groups:,} playlists and {candidates:,} candidates in "
          f"{monotonic() - start:.1f}s", flush=True)
    return model, {"groups": groups, "candidates": candidates}


def expert_scores(model, plan, head, scale, ids, features, reference):
    rows, values, prior = ranker_head(ids, features, reference, plan, head, scale)
    residual = model.predict(values, raw_score=True, num_threads=1)
    return replace_head(reference, rows, prior + residual)


def mix_scores(pair, specialist, strength):
    if not strength:
        return pair
    return evaluate_blend({"pair": pair, "title": specialist},
                          (("pair", 1 - strength), ("title", strength)), (0, len(pair)), "cutoff")


def choose_strengths(split, groups, control, title, control_plan, title_plan, head, scale):
    results = defaultdict(lambda: defaultdict(list))
    base_width = len(control_plan.raw_names)
    for row in groups:
        lo, hi = split.offsets[row:row + 2]
        ids, features, prior = split.ids[lo:hi], split.features[lo:hi], split.reference[lo:hi]
        labels, hidden = split.labels[lo:hi], int(split.target_count[row])
        controls = expert_scores(control, control_plan, head, scale, ids, features[:, :base_width], prior)
        specialty = expert_scores(title, title_plan, head, scale, ids, features, prior)
        scenario = str(split.scenario[row])
        for strength in STRENGTHS:
            values = mix_scores(controls, specialty, strength)
            hits = labels[order_by_score(ids, values, K)]
            results[scenario][strength].append((*scores_for(hits, hidden), labels.sum() / hidden))
    metrics = {scenario: {str(weight): summarize(rows) for weight, rows in policies.items()}
               for scenario, policies in results.items()}
    strengths = {scenario: max(STRENGTHS, key=lambda w: (metrics[scenario][str(w)]["score"], -w))
                 for scenario in SCENARIOS}
    return strengths, metrics


def scoped_scores(split, pair, title, plan, head, scale, strengths):
    output = np.array(pair, dtype=np.float64, copy=True)
    for row, scenario in enumerate(split.scenario):
        strength = strengths.get(str(scenario), 0.)
        if strength:
            lo, hi = split.offsets[row:row + 2]
            values = expert_scores(title, plan, head, scale, split.ids[lo:hi], split.features[lo:hi], split.reference[lo:hi])
            output[lo:hi] = mix_scores(pair[lo:hi], values, strength)
    return output


def verify_pair_scores(spec_path, validation, pair_scores, base_width):
    predictor = load_pair(spec_path)
    for row in np.unique(validation.scenario, return_index=True)[1]:
        lo, hi = validation.offsets[row:row + 2]
        expected = predictor(validation.ids[lo:hi], validation.features[lo:hi, :base_width],
                             validation.fusion[lo:hi], validation.scenario[row], validation.reference[lo:hi])
        if not np.allclose(pair_scores[lo:hi], expected, rtol=1e-11, atol=1e-12):
            raise ValueError(f"Pair validation scores do not replay from the frozen recipe for row {row}.")


def load_predictor(spec_path):
    """Score frozen pair candidates with the development-selected title mixture."""
    path = Path(spec_path)
    spec = json.loads(path.read_text(encoding="utf-8"))
    pair = load_pair(path.parent / spec["pair_recipe"])
    plan = FeaturePlan(tuple(spec["raw_feature_names"]), tuple(spec["relative_features"]))
    title = lgb.Booster(model_file=str(path.parent / spec["model"]))
    if title.feature_name() != [*plan.feature_names, *PRIOR_FEATURES]:
        raise ValueError("The saved title specialist does not match its feature schema.")
    base_width = len(plan.raw_names) - len(FEATURE_NAMES)

    def predict(ids, features, fusion, scenario, reference):
        if features.shape[1] != len(plan.raw_names):
            raise ValueError("The official shortlist lacks the supervised title features.")
        incumbent = pair(ids, features[:, :base_width], fusion, scenario, reference)
        strength = spec["strengths"].get(str(scenario), 0.)
        if not strength:
            return incumbent
        values = expert_scores(title, plan, spec["rerank_top"], spec["prior_scale"], ids, features, reference)
        return mix_scores(incumbent, values, strength)

    return predict


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Use a new title specialist destination: {args.output}")
    meta = json.loads((args.cache / "meta.json").read_text(encoding="utf-8"))
    pair_recipe = json.loads(args.pair_recipe.read_text(encoding="utf-8"))
    names, base = tuple(meta["feature_names"]), tuple(pair_recipe["raw_feature_names"])
    if names != (*base, *FEATURE_NAMES) or pair_recipe["cache_sources"] != meta.get("sources"):
        raise ValueError("The title cache is not an exact feature extension of the frozen pair recipe.")
    width, scale = int(pair_recipe["rerank_top"]), float(pair_recipe["prior_scale"])
    if not K <= width <= int(meta["training_head"]) or not scale > 0:
        raise ValueError("The title cache cannot reconstruct the frozen pair head and prior.")
    if meta.get("original_training_groups") != 0 or meta.get("extra_rank_playlists") != 16000:
        raise ValueError("Use C's appended-only training cache.")
    relative = tuple(pair_recipe["relative_features"])
    control_plan, title_plan = FeaturePlan(base, relative), FeaturePlan(names, relative)
    training = CachedSplit.read(args.cache, "train")
    if len(training.scenario) != 16000 or training.features.shape[1] != len(names):
        raise ValueError("The scoped training cache does not match its metadata.")
    checkpoint = meta["supervised_title"]
    fitting, development = split_groups(training.scenario, checkpoint.get("development_groups", ()),
                                        args.development, args.seed)
    fit_split = take_groups(training, fitting)
    control, control_fit = fit(replace(fit_split, features=fit_split.features[:, :len(base)]),
                               control_plan, width, scale, args)
    title, title_fit = fit(fit_split, title_plan, width, scale, args)
    del fit_split
    strengths, development_metrics = choose_strengths(training, development, control, title,
                                                     control_plan, title_plan, width, scale)
    print(f"Frozen title strengths from appended development: {strengths}", flush=True)
    del training, control

    # Only the frozen policy is evaluated on the original validation split.
    validation = CachedSplit.read(args.cache, "validation")
    if len(validation.scenario) != 1000 or validation.features.shape[1] != len(names):
        raise ValueError("The original validation masks do not match the title cache metadata.")
    pair = Slate.read(args.pair_cache, args.pair_scores)
    verify_alignment(validation, pair, "pair")
    verify_pair_scores(args.pair_recipe, validation, pair.scores, len(base))
    selected = scoped_scores(validation, pair.scores, title, title_plan, width, scale, strengths)
    metrics = {"pair": validation_metrics(validation, pair.scores),
               "specialist": validation_metrics(validation, selected)}
    changed = np.flatnonzero(np.add.reduceat(selected != pair.scores, validation.offsets[:-1]))
    spec = {"model": "title_specialist.txt", "pair_recipe": Path(relpath(args.pair_recipe.resolve(),
                                                                          args.output.resolve())).as_posix(),
            "raw_feature_names": names, "relative_features": relative, "cache_sources": meta["sources"],
            "rerank_top": width, "prior_scale": scale, "strengths": strengths,
            "supervised_title_sha256": checkpoint["checkpoint_sha256"],
            "validation_score": metrics["specialist"]["overall"]["score"]}
    report = {"fit_groups": len(fitting), "development_groups": len(development),
              "excluded_title_development_groups": len(checkpoint["development_groups"]),
              "control_fit": control_fit, "title_fit": title_fit, "strengths": strengths,
              "development_seed": args.seed, "development": development_metrics,
              "validation": metrics, "changed_validation_score_groups": len(changed)}
    args.output.mkdir(parents=True)
    title.save_model(str(args.output / spec["model"]))
    np.save(args.output / "validation_scores.npy", selected, allow_pickle=False)
    for filename, data in (("recipe.json", spec), ("metrics.json", report)):
        (args.output / filename).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    for name, values in metrics.items():
        print(f"{name}: {values['overall']['score']:.8f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/highscore-large-joint-pairs-title/cache"))
    parser.add_argument("--pair-cache", type=Path, default=Path("artifacts/highscore-large-joint-pairs/cache"))
    parser.add_argument("--pair-recipe", type=Path, default=Path("artifacts/highscore-large-joint-pairs/ranker/recipe.json"))
    parser.add_argument("--pair-scores", type=Path, default=Path("artifacts/highscore-large-joint-pairs/ranker/validation_scores.npy"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore-large-joint-pairs-title/specialist"))
    parser.add_argument("--development", type=int, default=256, help="Independent development groups per scenario")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2055)
    args = parser.parse_args()
    if min(args.development, args.iterations, args.threads) <= 0 or args.seed < 0:
        parser.error("Use positive model and development budgets and a nonnegative seed.")
    run(args)


if __name__ == "__main__":
    main()
