"""Train a playlist ranker on wide, memory-mapped candidate shortlists."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import monotonic

import lightgbm as lgb
import numpy as np

from .boosted_search import persist_winner, write_json
from .__main__ import K
from .ranker_search import CachedSplit, CutoffObjective, evaluate_blend, validation_metrics


PRIOR_FEATURES = ("previous_ranker_score", "previous_ranker_position", "previous_ranker_spread")


@dataclass(frozen=True)
class FeaturePlan:
    raw_names: tuple[str, ...]
    relative_names: tuple[str, ...]

    @property
    def feature_names(self):
        return (*self.raw_names, *(f"{name}_slate_relative" for name in self.relative_names))

    @property
    def columns(self):
        return np.asarray([self.raw_names.index(name) for name in self.relative_names], dtype=np.intp)

    def transform(self, values):
        if values.ndim != 2 or values.shape[1] != len(self.raw_names):
            raise ValueError("The candidate features do not match the ranker's raw feature schema.")
        if not self.relative_names:
            return values
        source = values[:, self.columns]
        scale = np.maximum(np.max(np.abs(source), axis=0), np.float32(1e-8))
        return np.column_stack((values, source / scale))


class SlateSequence(lgb.Sequence):
    """Stream complete eligible training groups into LightGBM's binned dataset."""

    batch_size = 32_768

    def __init__(self, split, groups, plan):
        self.features = split.features
        self.starts = split.offsets[groups]
        self.sizes = np.diff(split.offsets)[groups]
        self.offsets = np.r_[0, np.cumsum(self.sizes, dtype=np.int64)]
        self.columns = plan.columns
        self.scales = np.empty((len(groups), len(self.columns)), dtype=np.float32)
        if len(self.columns):
            for row, (start, size) in enumerate(zip(self.starts, self.sizes, strict=True)):
                source = self.features[start:start + size, self.columns]
                self.scales[row] = np.maximum(np.max(np.abs(source), axis=0), np.float32(1e-8))

    def __len__(self):
        return int(self.offsets[-1])

    def __getitem__(self, index):
        if not isinstance(index, slice):
            group = np.searchsorted(self.offsets[1:], index, side="right")
            source_row = self.starts[group] + index - self.offsets[group]
            values = self.features[source_row]
            if len(self.columns):
                values = np.r_[values, values[self.columns] / self.scales[group]]
            # The LightGBM bindings require float64 for sampled rows.
            return np.asarray(values, dtype=np.float64)

        rows = np.arange(*index.indices(len(self)), dtype=np.int64)
        groups = np.searchsorted(self.offsets[1:], rows, side="right")
        source_rows = self.starts[groups] + rows - self.offsets[groups]
        values = self.features[source_rows]
        if len(self.columns):
            values = np.column_stack((values, values[:, self.columns] / self.scales[groups]))
        return np.asarray(values, dtype=np.float32, order="C")


def relative_defaults(feature_names):
    sources = ("pattern_", "exact_", "latent_", "ease_", "svd_", "metadata_", "alias_", "feedback_")
    votes = ("vote", "neighbor", "strength", "score", "similarity", "affinity", "best_match",
             "seed_sum", "strongest_seed", "fold_in", "centroid", "cosine")
    return tuple(name for name in feature_names
                 if name.startswith(sources) and any(token in name for token in votes)
                 and not name.endswith(("_relative", "_rank", "_coverage", "_count", "_fraction", "_percentile")))


def make_training(split, plan, recall_weight, unseen_from=0):
    sizes = np.diff(split.offsets)
    if (sizes <= 0).any():
        raise ValueError("Training cache contains an empty candidate list.")
    positives = np.add.reduceat(split.labels, split.offsets[:-1], dtype=np.int64)
    eligible = (positives > 0) & (positives < sizes)
    eligible[:unseen_from] = False
    groups = np.flatnonzero(eligible)
    if not len(groups):
        raise ValueError("No training groups include both relevant and irrelevant candidates.")

    rows = SlateSequence(split, groups, plan)
    labels = np.concatenate([split.labels[start:start + size]
                             for start, size in zip(rows.starts, rows.sizes, strict=True)])
    weights = None
    if recall_weight:
        hidden = np.maximum(split.target_count[groups], 1)
        # Modestly increase the loss of held-out tracks in shorter playlists.
        group_weights = np.clip((np.median(hidden) / hidden) ** recall_weight, 0.35, 2.5)
        weights = np.repeat((group_weights / group_weights.mean()).astype(np.float32), rows.sizes)
    dataset = lgb.Dataset(rows, label=labels, group=rows.sizes.astype(np.int32), weight=weights,
                          feature_name=list(plan.feature_names))
    return dataset, len(groups), len(rows)


def validation_features(split, plan):
    if not plan.relative_names:
        return split.features
    output = np.empty((len(split.ids), len(plan.feature_names)), dtype=np.float32)
    for lo, hi in zip(split.offsets[:-1], split.offsets[1:], strict=True):
        output[lo:hi] = plan.transform(split.features[lo:hi])
    return output


def score_model(model, values, threads, iteration):
    predict = np.empty(len(values), dtype=np.float64)
    for lo in range(0, len(values), 131_072):
        hi = min(lo + 131_072, len(values))
        predict[lo:hi] = model.predict(values[lo:hi], raw_score=True, num_threads=threads,
                                       num_iteration=iteration)
    return predict


def ranker_head(ids, features, reference, plan, limit, scale):
    rows = np.lexsort((ids, -reference))[:limit]
    cutoff = min(K, len(rows)) - 1
    rank_span = max(float(reference[rows[0]] - reference[rows[cutoff]]), 1e-8)
    prior = scale * (reference[rows] - reference[rows[cutoff]]) / rank_span
    position = 1 / np.sqrt(np.arange(1, len(rows) + 1, dtype=np.float32))
    spread = np.full(len(rows), rank_span, dtype=np.float32)
    slate = plan.transform(features)[rows]
    values = np.column_stack((slate, prior.astype(np.float32), position, spread))
    return rows, values, prior


def replace_head(reference, rows, head):
    scores = np.empty(len(reference), dtype=np.float64)
    tail = np.ones(len(reference), dtype=bool)
    tail[rows] = False
    if tail.any():
        tail_values = reference[tail]
        boundary = np.nextafter(head.min(), -np.inf)
        scores[tail] = boundary + (tail_values - tail_values.max())
    scores[rows] = head
    return scores


def make_head_training(split, plan, top, scale, unseen_from, recall_weight, cutoff_objective=False):
    features, labels, scores, weights, sizes = [], [], [], [], []
    for group in range(unseen_from, len(split.target_count)):
        lo, hi = split.offsets[group:group + 2]
        rows, values, prior = ranker_head(split.ids[lo:hi], split.features[lo:hi],
                                         split.reference[lo:hi], plan, top, scale)
        target = split.labels[lo:hi][rows]
        if not target.any() or target.all():
            continue
        features.append(values)
        labels.append(target)
        scores.append(prior)
        sizes.append(len(rows))
        weights.append(float(max(split.target_count[group], 1)))
    if not sizes:
        raise ValueError("The unseen training groups have no top-list ranking pairs.")
    group_weights = np.asarray(weights, dtype=np.float32)
    candidate_weights = None
    if recall_weight:
        group_weights = np.clip((np.median(group_weights) / group_weights) ** recall_weight, 0.35, 2.5)
        candidate_weights = np.repeat(group_weights / group_weights.mean(), sizes)
    names = (*plan.feature_names, *PRIOR_FEATURES)
    labels = np.concatenate(labels)
    initial = np.concatenate(scores)
    dataset = lgb.Dataset(np.concatenate(features), label=labels, init_score=initial,
                          group=np.asarray(sizes, dtype=np.int32), weight=candidate_weights,
                          feature_name=list(names))
    objective = "lambdarank"
    if cutoff_objective:
        offsets = np.r_[0, np.cumsum(sizes, dtype=np.int64)]
        objective = CutoffObjective(labels, initial, offsets, np.asarray(weights, dtype=np.int64))
    return dataset, len(sizes), sum(sizes), objective


def load_predictor(spec_path):
    """Return a callable following the repository's single-playlist ranker contract."""
    path = Path(spec_path)
    recipe = json.loads(path.read_text(encoding="utf-8"))
    if "components" in recipe:
        components = {name: load_predictor(path.parent / spec) for name, spec in recipe["components"].items()}

        def ensemble(ids, features, fusion, scenario, reference):
            scores = {name: predictor(ids, features, fusion, scenario, reference)
                      for name, predictor in components.items()}
            return evaluate_blend(scores, recipe["mixture"], (0, len(ids)), recipe["calibration"])

        return ensemble

    plan = FeaturePlan(tuple(recipe["raw_feature_names"]), tuple(recipe["relative_features"]))
    model_key, model_weight = recipe["model"], recipe["wide_weight"]
    model = lgb.Booster(model_file=str(path.parent / model_key)) if model_key else None
    top = recipe.get("rerank_top", 0)
    names = (*plan.feature_names, *PRIOR_FEATURES) if top else plan.feature_names
    if model is not None and model.feature_name() != list(names):
        raise ValueError("The saved ranker features do not match its serving recipe.")

    def predict(ids, features, fusion, scenario, reference):
        if model is None:
            return reference
        if top:
            rows, values, prior = ranker_head(ids, features, reference, plan, top, recipe["prior_scale"])
            residual = model.predict(values, raw_score=True, num_threads=1)
            return replace_head(reference, rows, prior + model_weight * residual)
        score = model.predict(plan.transform(features), raw_score=True, num_threads=1)
        if model_weight == 1.0:
            return score
        return evaluate_blend({"wide": score, "reference": reference},
                              [("reference", 1 - model_weight), ("wide", model_weight)],
                              (0, len(ids)), recipe["calibration"])

    return predict


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((args.cache / "meta.json").read_text(encoding="utf-8"))
    names = tuple(metadata["feature_names"])
    relative = relative_defaults(names) if args.relative is None else tuple(args.relative)
    if len(set(names)) != len(names) or not set(relative).issubset(names) or len(set(relative)) != len(relative):
        raise ValueError("The cache has unexpected features for this training configuration.")
    plan = FeaturePlan(names, relative)
    if len(set(plan.feature_names)) != len(plan.feature_names):
        raise ValueError("A relative feature conflicts with an existing cache feature.")

    train_split = CachedSplit.read(args.cache, "train")
    validation = CachedSplit.read(args.cache, "validation")
    if train_split.features.shape[1] != len(names) or validation.features.shape[1] != len(names):
        raise ValueError("Cache matrices must use the feature names in meta.json.")
    wide_reference = validation_metrics(validation, validation.reference)
    original_score = metadata.get("original_reference_score", metadata.get("original_score"))
    if original_score is not None:
        original_score = float(original_score)
        print(f"Original shortlist reference: {original_score:.8f}", flush=True)
    print(f"Wide shortlist reference: {wide_reference['overall']}", flush=True)
    report = {"original_reference_score": original_score, "wide_reference": wide_reference,
              "training_parameters": {"iterations": args.iterations, "leaves": args.leaves,
                                      "recall_weight": args.recall_weight, "learning_rate": args.learning_rate,
                                      "truncation": args.truncation, "seed": args.seed},
              "trials": {}}
    best = (-np.inf, None)
    saved_models = set()

    def assess(name, scores, weight=0.0, calibration="cutoff", model=None, iteration=None):
        nonlocal best
        metrics = validation_metrics(validation, scores)
        score = metrics["overall"]["score"]
        report["trials"][name] = {"validation": metrics, "wide_weight": weight, "calibration": calibration}
        print(f"{name}: {score:.8f}", flush=True)
        if score > best[0]:
            best = (score, name)
            model_name = f"wide_{iteration}.txt" if model is not None else None
            if model is not None and model_name not in saved_models:
                model.save_model(str(args.output / model_name), num_iteration=iteration)
                saved_models.add(model_name)
            recipe = {"selected": name, "validation_score": score, "model": model_name,
                      "wide_weight": weight, "calibration": calibration, "raw_feature_names": names,
                      "relative_features": relative, "cache_sources": metadata.get("sources", []),
                      "rerank_top": args.rerank_top, "prior_scale": args.prior_scale}
            persist_winner(args.output, validation, scores, recipe)
        report["selected"], report["score"] = best[1], best[0]

    assess("wide_reference", validation.reference)
    write_json(args.output / "metrics.json", report)
    objective = "lambdarank"
    unseen_from = 0
    if args.rerank_top or args.unseen_only:
        group_count = len(train_split.target_count)
        if "original_training_groups" in metadata:
            unseen_from = int(metadata["original_training_groups"])
        elif "extra_rank_playlists" in metadata:
            unseen_from = group_count - int(metadata["extra_rank_playlists"])
        else:
            raise ValueError("Training on unseen groups requires their starting index in the cache metadata.")
        if not 0 <= unseen_from < group_count:
            raise ValueError("No training groups are disjoint from the previous ranker's training set.")
        report["excluded_original_groups"] = unseen_from
    if args.rerank_top:
        dataset, groups, rows, objective = make_head_training(train_split, plan, args.rerank_top,
                                                              args.prior_scale, unseen_from,
                                                              args.recall_weight, args.cutoff_objective)
        validation_heads = [ranker_head(validation.ids[lo:hi], validation.features[lo:hi],
                                        validation.reference[lo:hi], plan, args.rerank_top, args.prior_scale)
                            for lo, hi in zip(validation.offsets[:-1], validation.offsets[1:], strict=True)]
        validation_values = np.concatenate([values for _, values, _ in validation_heads])
    else:
        dataset, groups, rows = make_training(train_split, plan, args.recall_weight, unseen_from)
        validation_values = validation_features(validation, plan)
    report["training_groups"], report["training_candidates"] = groups, rows
    report["training_parameters"]["objective"] = "cutoff_metric" if args.cutoff_objective else "lambdarank"
    report["training_parameters"]["data_sample_strategy"] = args.data_sample_strategy
    print(f"Training on {rows:,} candidates across {groups:,} playlists", flush=True)
    parameters = {"objective": objective, "lambdarank_truncation_level": args.truncation,
                  "num_leaves": args.leaves, "learning_rate": args.learning_rate, "max_bin": 127,
                  "min_data_in_leaf": args.min_data_in_leaf, "feature_fraction": 0.9, "lambda_l2": 2.0,
                  "force_col_wise": True, "num_threads": args.threads, "verbosity": -1, "seed": args.seed,
                  "bin_construct_sample_cnt": args.bin_sample_rows, "data_sample_strategy": args.data_sample_strategy}
    if args.data_sample_strategy == "goss":
        parameters.update(top_rate=0.2, other_rate=0.1)
    if args.cutoff_max_correction:
        # LightGBM multiplies this leaf cap by the learning rate.
        parameters.update(max_delta_step=args.cutoff_max_correction / args.learning_rate, lambda_l2=6.0)
        report["training_parameters"]["maximum_tree_correction"] = args.cutoff_max_correction
    checkpoints = {count for count in args.checkpoints if 1 <= count <= args.iterations} | {args.iterations}
    started = monotonic()

    def checkpoint(environment):
        iteration = environment.iteration + 1
        if iteration not in checkpoints:
            if iteration % 30 == 0:
                print(f"Fitted {iteration} trees in {monotonic() - started:.1f}s", flush=True)
            return
        print(f"Evaluating {iteration} trees after {monotonic() - started:.1f}s", flush=True)
        raw_scores = score_model(environment.model, validation_values, args.threads, iteration)
        if args.rerank_top:
            for weight in (0.35, 0.70, 1.0):
                values = np.empty(len(validation.reference), dtype=np.float64)
                offset = 0
                for (lo, hi), (head, _, prior) in zip(zip(validation.offsets[:-1], validation.offsets[1:], strict=True),
                                                     validation_heads, strict=True):
                    end = offset + len(head)
                    values[lo:hi] = replace_head(validation.reference[lo:hi], head,
                                                 prior + weight * raw_scores[offset:end])
                    offset = end
                assess(f"residual_{iteration}_{weight:.2f}", values, weight, "residual", environment.model, iteration)
            write_json(args.output / "metrics.json", report)
            return
        assess(f"wide_{iteration}", raw_scores, 1.0, model=environment.model, iteration=iteration)
        for method in ("cutoff", "central_range"):
            for weight in (0.45, 0.70, 0.85):
                values = evaluate_blend({"wide": raw_scores, "reference": validation.reference},
                                        [("reference", 1 - weight), ("wide", weight)], validation.offsets, method)
                assess(f"wide_{iteration}_{weight:.2f}_{method}", values, weight, method, environment.model, iteration)
        write_json(args.output / "metrics.json", report)

    lgb.train(parameters, dataset, num_boost_round=args.iterations, callbacks=[checkpoint])
    print(f"Selected {report['selected']} at {report['score']:.8f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/highscore/cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore/wide-ranker"))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=240)
    parser.add_argument("--checkpoints", nargs="*", type=int, default=(100, 160, 200))
    parser.add_argument("--relative", nargs="*", default=None)
    parser.add_argument("--leaves", type=int, default=63)
    parser.add_argument("--min-data-in-leaf", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.055)
    parser.add_argument("--truncation", type=int, default=70)
    parser.add_argument("--recall-weight", type=float, default=0.0)
    parser.add_argument("--unseen-only", action="store_true",
                        help="Keep only groups the reference ranker has not trained on.")
    parser.add_argument("--rerank-top", type=int, default=0,
                        help="Train a residual score over this many candidates from the previous model's head.")
    parser.add_argument("--prior-scale", type=float, default=2.5)
    parser.add_argument("--cutoff-objective", action="store_true",
                        help="Use the repository's top-50 recall/NDCG pair loss for residual reranking.")
    parser.add_argument("--cutoff-max-correction", type=float, default=0.0,
                        help="Limit each tree's score correction in a custom cutoff fit.")
    parser.add_argument("--bin-sample-rows", type=int, default=150_000)
    parser.add_argument("--data-sample-strategy", choices=("bagging", "goss"), default="bagging")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if (min(args.threads, args.iterations, args.min_data_in_leaf, args.truncation, args.bin_sample_rows) < 1
            or args.leaves < 2 or not 0 < args.learning_rate <= 1 or args.recall_weight < 0
            or (args.rerank_top and args.rerank_top < K) or args.prior_scale <= 0):
        parser.error("Use positive training counts, learning rate in (0, 1], and nonnegative recall weighting.")
    if args.cutoff_objective and (not args.rerank_top or args.recall_weight):
        parser.error("The custom cutoff loss requires a residual head and defines its own recall weights.")
    if args.cutoff_max_correction < 0 or (args.cutoff_max_correction and not args.cutoff_objective):
        parser.error("A positive maximum correction requires the custom cutoff objective.")
    run(args)


if __name__ == "__main__":
    main()
