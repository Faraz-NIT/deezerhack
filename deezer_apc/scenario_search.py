"""Test a query-calibrated pointwise ranker and scenario-specific blending."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from .__main__ import K, scores_for, summarize


RANK_FEATURES = (
    "cooccurrence", "strongest_cooccurrence", "playlist_knn", "title_score", "artist_source", "album_source",
    "seed_embedding_source", "centroid_embedding_source", "fusion", "collaborative_centroid", "sequence_neighbors",
    "track_transitions", "rp3beta", "canonical_title_matches", "fm_transformer_similarity",
    "expanded_fm_transformer_similarity",
)
SCALE_FEATURES = ("cooccurrence", "playlist_knn", "title_score", "seed_embedding_source", "sequence_neighbors", "rp3beta")
MIX_WEIGHTS = (0.0, 0.15, 0.30, 0.50, 0.70, 1.0)


class QueryCalibration:
    def __init__(self, feature_names):
        self.rank_indices = [feature_names.index(name) for name in RANK_FEATURES if name in feature_names]
        self.scale_indices = [feature_names.index(name) for name in SCALE_FEATURES if name in feature_names]
        self.feature_names = (*feature_names,
                              *(f"query_rank_{feature_names[idx]}" for idx in self.rank_indices),
                              *(f"query_scale_{feature_names[idx]}" for idx in self.scale_indices),
                              "query_top_support", "query_top_three_signal")

    def transform(self, features):
        ranks = np.empty((len(features), len(self.rank_indices)), dtype=np.float32)
        scale = features[:, self.scale_indices].copy()
        scale /= np.maximum(np.max(scale, axis=0), 1e-9)
        for output, idx in zip(ranks.T, self.rank_indices, strict=True):
            values = features[:, idx]
            output[:] = np.searchsorted(np.sort(values), values, side="left") / max(len(features) - 1, 1)
        support = np.sum(ranks >= 0.95, axis=1)
        top_count = min(3, ranks.shape[1])
        if top_count:
            strongest = np.partition(ranks, -top_count, axis=1)[:, -top_count:].mean(axis=1)
        else:
            strongest = np.zeros(len(ranks), dtype=np.float32)
        return np.column_stack((features, ranks, scale, support.astype(np.float32), strongest))


@dataclass
class Fold:
    features: np.ndarray
    ids: np.ndarray
    labels: np.ndarray
    offsets: np.ndarray
    target_count: np.ndarray
    scenario: np.ndarray
    fusion: np.ndarray
    reference: np.ndarray

    @classmethod
    def read(cls, root, prefix):
        return cls(*(np.load(root / f"{prefix}_{key}.npy", mmap_mode="r") for key in (
            "features", "ids", "labels", "offsets", "target_count", "scenario", "fusion", "reference",
        )))

    def span(self, group):
        return slice(int(self.offsets[group]), int(self.offsets[group + 1]))


def dev_split(scenarios, seed):
    rng = np.random.default_rng(seed)
    development = []
    for name in np.unique(scenarios):
        group = np.flatnonzero(scenarios == name)
        size = min(len(group) - 1, max(1, round(len(group) * 0.20)))
        development.extend(rng.choice(group, size=size, replace=False))
    development = np.sort(np.asarray(development, dtype=np.int32))
    return np.setdiff1d(np.arange(len(scenarios)), development), development


def training_rows(fold, groups, calibration, cap):
    features, labels, weights, sizes = [], [], [], []
    for group in groups:
        section = fold.span(group)
        target = fold.labels[section]
        # Keep the hard negatives and sample the remaining fusion ranks evenly.
        negative = np.flatnonzero(~target.astype(bool))
        positive = np.flatnonzero(target)
        if not len(positive) or not len(negative):
            continue
        remaining = max(1, cap - len(positive))
        if len(negative) > remaining:
            order = np.lexsort((fold.ids[section][negative], -fold.fusion[section][negative]))
            hard = remaining * 2 // 3
            tail = hard + np.linspace(0, len(negative) - hard - 1, remaining - hard, dtype=np.int64)
            negative = negative[order[np.r_[np.arange(hard), tail]]]
        selected = np.sort(np.r_[positive, negative])
        features.append(calibration.transform(fold.features[section])[selected])
        labels.append(target[selected])
        weight = np.clip((30.0 / max(fold.target_count[group], 1)) ** 0.50, 0.45, 2.5)
        weights.append(np.full(len(selected), weight, dtype=np.float32))
        sizes.append(len(selected))
    if not sizes:
        raise ValueError("The rank-training slice needs positive and negative examples in at least one playlist.")
    return np.concatenate(features), np.concatenate(labels), np.concatenate(weights), sizes


def fit(features, labels, weights, sizes, names, objective, threads, rounds, seed):
    pointwise = objective == "binary"
    train = lgb.Dataset(features, label=labels, weight=weights if pointwise else None,
                        group=None if pointwise else sizes, feature_name=list(names))
    print(f"Fitting {objective} on {len(sizes):,} playlists and {len(labels):,} tracks", flush=True)
    params = {"objective": objective, "metric": "None", "learning_rate": 0.06, "max_bin": 95,
              "num_leaves": 47, "min_data_in_leaf": 60, "feature_fraction": 0.85, "lambda_l2": 2.0,
              "num_threads": threads, "force_col_wise": True, "verbosity": -1, "seed": seed}
    if not pointwise:
        params["lambdarank_truncation_level"] = 60
    return lgb.train(params, train, num_boost_round=rounds)


def model_predictions(model, fold, groups, threads, calibration=None):
    for group in groups:
        section = fold.span(group)
        values = fold.features[section]
        if calibration is not None:
            values = calibration.transform(values)
        yield model.predict(values, raw_score=True, num_threads=threads)


def normalized(values):
    return (values - values.mean()) / max(float(values.std()), 1e-8)


def mix(reference, challenger, weight):
    if weight == 0.0:
        return reference
    if weight == 1.0:
        return challenger
    return (1.0 - weight) * normalized(reference) + weight * normalized(challenger)


def measures(fold, groups, references, challengers, weights):
    records = {weight: [] for weight in weights}
    for group, reference, challenger in zip(groups, references, challengers, strict=True):
        section = fold.span(group)
        labels, ids, count = fold.labels[section], fold.ids[section], fold.target_count[group]
        candidate_recall = labels.sum() / count
        scaled_reference = normalized(reference)
        scaled_challenger = normalized(challenger)
        for weight, rows in records.items():
            values = (1.0 - weight) * scaled_reference + weight * scaled_challenger
            order = np.lexsort((ids, -values))[:K]
            rows.append((*scores_for(labels[order], count), candidate_recall))
    return {weight: np.asarray(rows) for weight, rows in records.items()}


def summarize_groups(rows, scenarios):
    report = {str(name): summarize(rows[scenarios == name]) for name in np.unique(scenarios)}
    report["overall"] = summarize(rows)
    return report


def tune_mixture(records, scenarios):
    overall = {weight: summarize(rows)["score"] for weight, rows in records.items()}
    global_weight = max(overall, key=overall.get)
    groups = {}
    for name in np.unique(scenarios):
        group = scenarios == name
        count = int(group.sum())
        if count < 40:
            continue
        # Pool small scenarios toward the global development set to stabilize the selected weight.
        shrink = count / (count + 140.0)
        prior = {weight: shrink * summarize(rows[group])["score"] + (1 - shrink) * overall[weight]
                 for weight, rows in records.items()}
        weight = max(prior, key=prior.get)
        if prior[weight] >= prior[global_weight] + 0.0004:
            groups[str(name)] = weight
    return global_weight, groups, overall


class ScenarioPolicy:
    def __init__(self, spec, ranker, reference=None):
        self.spec, self.ranker, self.reference = spec, ranker, reference
        self.calibration = QueryCalibration(spec["feature_names"])

    @classmethod
    def load(cls, path, reference=Path("artifacts/ensemble/ranker.txt")):
        path = Path(path)
        spec = json.loads((path / "policy.json").read_text(encoding="utf-8"))
        model = lgb.Booster(model_file=str(path / spec.get("model_file", "calibrated_binary.txt")))
        baseline = lgb.Booster(model_file=str(reference)) if reference else None
        return cls(spec, model, baseline)

    def weight(self, scenario):
        return self.spec["scenario_weights"].get(scenario, self.spec["global_weight"])

    def predict(self, ids, features, scenario, threads=1, reference_scores=None):
        del ids  # Track ID is used by the shared final sort to resolve equal scores.
        weight = self.weight(scenario)
        if reference_scores is None and weight != 1:
            reference_scores = self.reference.predict(features, raw_score=True, num_threads=threads)
        if weight == 0:
            return reference_scores
        calibrated = self.calibration.transform(features)
        challenger = self.ranker.predict(calibrated, raw_score=True, num_threads=threads)
        return mix(reference_scores, challenger, weight)


def load_predictor(spec_path):
    path = Path(spec_path)
    policy = ScenarioPolicy.load(path if path.is_dir() else path.parent, reference=None)

    def predict(ids, features, fusion, scenario, reference):
        return policy.predict(ids, features, scenario, reference_scores=reference)

    return predict


def development_mixture(train, calibration, names, args):
    fitting, development = dev_split(train.scenario, args.seed)
    print(f"Development split: {len(fitting):,} fit and {len(development):,} calibration playlists", flush=True)
    features, labels, weights, sizes = training_rows(train, fitting, calibration, args.train_candidates)
    # The saved production reference saw these labels, so fit a fresh baseline to tune the blend.
    baseline = fit(features[:, :len(names)].copy(), labels, weights, sizes, names, "lambdarank",
                   args.threads, args.rounds, args.seed)
    binary = fit(features, labels, weights, sizes, calibration.feature_names, "binary",
                 args.threads, args.rounds, args.seed)
    del features, labels, weights, sizes
    references = model_predictions(baseline, train, development, args.threads)
    challengers = model_predictions(binary, train, development, args.threads, calibration)
    records = measures(train, development, references, challengers, MIX_WEIGHTS)
    global_weight, scenario_weights, dev_scores = tune_mixture(records, train.scenario[development])
    print(f"Selected development blend {global_weight:.2f} with scenario weights {scenario_weights}", flush=True)
    return {"development_playlists": len(development), "development_global_weight": global_weight,
            "development_scenario_weights": scenario_weights, "development_scores": dev_scores}


def run(args):
    meta = json.loads((args.cache / "meta.json").read_text(encoding="utf-8"))
    names = tuple(meta["feature_names"])
    train = Fold.read(args.cache, "train")
    valid = Fold.read(args.cache, "validation")
    if len(train.scenario) < 10 or len(valid.scenario) == 0:
        raise ValueError("Scenario search requires nonempty validation and at least ten training playlists.")
    calibration = QueryCalibration(names)
    dev_path = getattr(args, "development_report", None)
    fixed_weight = getattr(args, "fixed_weight", None)
    objective = getattr(args, "objective", "binary")
    development = None
    if fixed_weight is not None:
        development = {"development_playlists": 0, "development_global_weight": fixed_weight,
                       "development_scenario_weights": {}, "blend_selection": "fixed"}
    elif not dev_path:
        development = development_mixture(train, calibration, names, args)

    features, labels, weights, sizes = training_rows(train, np.arange(len(train.scenario)), calibration,
                                                    args.train_candidates)
    calibrated = fit(features, labels, weights, sizes, calibration.feature_names, objective,
                     args.threads, args.rounds, args.seed)
    del features, labels, weights, sizes
    if development is None:
        prior = json.loads(dev_path.read_text(encoding="utf-8"))
        development = {name: value for name, value in prior.items() if name.startswith("development_")}
    global_weight = development["development_global_weight"]
    scenario_weights = development["development_scenario_weights"]
    groups = np.arange(len(valid.scenario))
    challenger_scores = list(model_predictions(calibrated, valid, groups, args.threads, calibration))
    references = [valid.reference[valid.span(group)] for group in groups]
    valid_records = measures(valid, groups, references, challenger_scores,
                             sorted({0.0, 1.0, global_weight, *scenario_weights.values()}))
    scenario_records = np.asarray([valid_records[scenario_weights.get(str(name), global_weight)][group]
                                   for group, name in enumerate(valid.scenario)])
    only_name = f"{objective}_only"
    result = {"reference": summarize_groups(valid_records[0.0], valid.scenario),
              only_name: summarize_groups(valid_records[1.0], valid.scenario),
              "development_global": summarize_groups(valid_records[global_weight], valid.scenario),
              "development_scenario": summarize_groups(scenario_records, valid.scenario)}
    winner = max(result, key=lambda name: result[name]["overall"]["score"])
    strategy = {"reference": (0.0, {}), only_name: (1.0, {}),
                "development_global": (global_weight, {}),
                "development_scenario": (global_weight, scenario_weights)}
    selected_global, selected_scenarios = strategy[winner]
    model_file = f"calibrated_{objective}.txt"
    spec = {"feature_names": names, "variant": winner, "global_weight": selected_global, "model_file": model_file,
            "scenario_weights": selected_scenarios}
    report = {**development, "train_candidates": args.train_candidates, "validation": result, "selected": winner}
    args.output.mkdir(parents=True, exist_ok=True)
    calibrated.save_model(str(args.output / model_file))
    (args.output / "policy.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    combined = [mix(reference, challenger, selected_scenarios.get(str(name), selected_global))
                for reference, challenger, name in zip(references, challenger_scores, valid.scenario, strict=True)]
    np.save(args.output / "validation_scores.npy", np.concatenate(combined))
    np.save(args.output / f"validation_{objective}.npy", np.concatenate(challenger_scores))
    for name, metrics in result.items():
        print(f"{name}: {metrics['overall']}", flush=True)
    print(f"Selected {winner}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/parallel/cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/parallel/scenario"))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=145)
    parser.add_argument("--train-candidates", type=int, default=390)
    parser.add_argument("--objective", choices=("binary", "lambdarank"), default="binary")
    blend = parser.add_mutually_exclusive_group()
    blend.add_argument("--development-report", type=Path,
                       help="Reuse blend weights from a prior development split for a full-pool refit.")
    blend.add_argument("--fixed-weight", type=float, help="Fix the blend before examining validation scores.")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.threads < 1 or args.rounds < 1 or args.train_candidates < K:
        parser.error("Use positive thread and boosting-round counts and at least 50 training candidates.")
    if args.fixed_weight is not None and not 0.0 <= args.fixed_weight <= 1.0:
        parser.error("The blend weight must be between zero and one.")
    if args.objective != "binary" and args.fixed_weight is None:
        parser.error("Specify a fixed blend weight for a non-binary challenger.")
    run(args)


if __name__ == "__main__":
    main()
