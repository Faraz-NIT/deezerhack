"""Learn to combine the highest-scored candidates from two Deezer retrieval slates."""

import argparse
import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np

from .boosted_search import persist_winner, write_json
from .ranker_search import CachedSplit, evaluate_blend, validation_metrics
from .wide_ranker import FeaturePlan, load_predictor as load_wide, relative_defaults, score_model


class UnionPlan:
    def __init__(self, left_names, right_names, top):
        self.left_names = tuple(left_names)
        self.right_names = tuple(right_names)
        self.top = top
        names = tuple(dict.fromkeys((*left_names, *right_names)))
        self.feature_plan = FeaturePlan(names, relative_defaults(names))
        self.maps = tuple(np.asarray([names.index(name) for name in side])
                          for side in (self.left_names, self.right_names))
        self.feature_names = (*self.feature_plan.feature_names,
                              *(f"union_{side}_{signal}" for side in ("left", "right")
                                for signal in ("score", "rank", "seen", "in_head", "spread")))

    @staticmethod
    def lookup(slate_ids, ids):
        order = np.argsort(slate_ids)
        keys = slate_ids[order]
        at = np.searchsorted(keys, ids)
        found = at < len(keys)
        found[found] = keys[at[found]] == ids[found]
        rows = np.full(len(ids), -1, dtype=np.intp)
        rows[found] = order[at[found]]
        return rows

    def signals(self, ids, scores, rows, order=None):
        if order is None:
            order = np.lexsort((ids, -scores))
        boundary = float(scores[order[min(len(order), 50) - 1]])
        spread = max(float(scores[order[0]]) - boundary, 1e-8)
        last_head = order[min(self.top, len(order)) - 1]
        missing = np.clip((float(scores[last_head]) - boundary) / spread - 0.15, -3.0, 1.0)
        scaled = np.full(len(rows), missing, dtype=np.float64)
        rank_signal = np.zeros(len(rows), dtype=np.float32)
        in_head = np.zeros(len(rows), dtype=bool)
        seen = rows >= 0
        rank = np.empty(len(order), dtype=np.int32)
        rank[order] = np.arange(1, len(order) + 1)
        scaled[seen] = np.clip((scores[rows[seen]] - boundary) / spread, -3.0, 1.0)
        rank_signal[seen] = 1 / np.sqrt(rank[rows[seen]])
        in_head[seen] = rank[rows[seen]] <= self.top
        return scaled, (rank_signal, seen, in_head, np.full(len(rows), spread, dtype=np.float32))

    def join(self, left_ids, left_values, left_scores, right_ids, right_values, right_scores):
        if (left_values.shape != (len(left_ids), len(self.left_names))
                or right_values.shape != (len(right_ids), len(self.right_names))):
            raise ValueError("The two retrieval slates do not match the saved union feature schema.")
        left_order = np.lexsort((left_ids, -left_scores))
        right_order = np.lexsort((right_ids, -right_scores))
        ids = np.union1d(left_ids[left_order[:self.top]], right_ids[right_order[:self.top]])
        left_rows, right_rows = self.lookup(left_ids, ids), self.lookup(right_ids, ids)
        raw = np.zeros((len(ids), len(self.feature_plan.raw_names)), dtype=np.float32)
        # Shared raw features come from the left if present. Right-only signals stay separate.
        for rows, values, columns in ((right_rows, right_values, self.maps[1]),
                                      (left_rows, left_values, self.maps[0])):
            present = rows >= 0
            raw[np.ix_(np.flatnonzero(present), columns)] = values[rows[present]]
        left_prior, left_signals = self.signals(left_ids, left_scores, left_rows, left_order)
        right_prior, right_signals = self.signals(right_ids, right_scores, right_rows, right_order)
        prior = 1.25 * (left_prior + right_prior)
        features = np.column_stack((self.feature_plan.transform(raw), left_prior.astype(np.float32), *left_signals,
                                    right_prior.astype(np.float32), *right_signals))
        return ids, features, prior, left_rows, right_rows


def training_boundary(split, metadata):
    count = len(split.offsets) - 1
    extra = int(metadata.get("extra_rank_playlists", 0))
    start = int(metadata.get("original_training_groups", count - extra))
    if not 0 <= start < count or count - start != extra:
        raise ValueError("The cache does not identify its groups unseen by both original rankers.")
    return start


def slate(split, group):
    lo, hi = split.offsets[group:group + 2]
    return split.ids[lo:hi], split.features[lo:hi], split.reference[lo:hi], split.labels[lo:hi]


def joined_labels(left, left_rows, right, right_rows):
    left_seen, right_seen = left_rows >= 0, right_rows >= 0
    overlap = left_seen & right_seen
    if not np.array_equal(left[left_rows[overlap]], right[right_rows[overlap]]):
        raise ValueError("The paired slates disagree about relevant tracks in their overlap.")
    labels = np.zeros(len(left_rows), dtype=np.uint8)
    labels[right_seen] = right[right_rows[right_seen]]
    labels[left_seen] = left[left_rows[left_seen]]
    return labels


def combine_caches(left, right, plan, left_start=0, right_start=0, full_predict=None, training=False):
    if (not np.array_equal(left.scenario[left_start:], right.scenario[right_start:])
            or not np.array_equal(left.target_count[left_start:], right.target_count[right_start:])):
        raise ValueError("Candidate caches must contain the same ordered playlist masks and hidden-track counts.")
    ids, features, target, prior, full = [], [], [], [], []
    counts, scenarios, lengths = [], [], []
    for group, (scenario, count) in enumerate(zip(left.scenario[left_start:], left.target_count[left_start:], strict=True)):
        left_ids, left_rows, left_score, left_labels = slate(left, left_start + group)
        right_ids, right_rows, right_score, right_labels = slate(right, right_start + group)
        joined, values, base, left_index, right_index = plan.join(left_ids, left_rows, left_score,
                                                                  right_ids, right_rows, right_score)
        labels = joined_labels(left_labels, left_index, right_labels, right_index)
        if training and (not labels.any() or labels.all()):
            continue
        ids.append(joined)
        features.append(values)
        target.append(labels)
        prior.append(base)
        counts.append(count)
        scenarios.append(scenario)
        lengths.append(len(joined))
        if full_predict is not None:
            predicted = full_predict(left_ids, left_rows, None, scenario, left_score)
            full.append(plan.signals(left_ids, predicted, left_index)[0])
    if not lengths:
        raise ValueError("The two-slate head contains no eligible ranking groups.")
    offsets = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
    fusion = np.zeros(offsets[-1], dtype=np.float32)
    split = CachedSplit(np.concatenate(features), np.concatenate(ids), np.concatenate(target), offsets,
                        np.asarray(counts), np.asarray(scenarios), fusion, np.concatenate(prior))
    return split, np.concatenate(full) if full else None


def load_predictor(spec_path, left_feature_names=None, right_feature_names=None):
    """Load a score function over two aligned (ids, features, reference scores) slates."""
    path = Path(spec_path)
    recipe = json.loads(path.read_text(encoding="utf-8"))
    plan = UnionPlan(recipe["left_names"], recipe["right_names"], recipe["top"])
    if ((left_feature_names is not None and tuple(left_feature_names) != plan.left_names)
            or (right_feature_names is not None and tuple(right_feature_names) != plan.right_names)):
        raise ValueError("Serving slates do not match the trained union feature names.")
    model = lgb.Booster(model_file=str(path.parent / recipe["model"])) if recipe["model"] else None
    if model is not None and model.feature_name() != list(plan.feature_names):
        raise ValueError("The saved model has a different union feature schema.")
    full = load_wide(path.parent / recipe["inference_recipe"]) if recipe["inference_recipe"] else None
    metadata_recipe = recipe.get("metadata_recipe")
    metadata = load_wide(path.parent / metadata_recipe) if metadata_recipe else None

    def predict(left_ids, left_features, left_scores, right_ids, right_features, right_scores, scenario):
        ids, values, prior, left_rows, right_rows = plan.join(left_ids, left_features, left_scores,
                                                             right_ids, right_features, right_scores)
        correction = model.predict(values, raw_score=True, num_threads=1) if model is not None else 0.0
        scores = {"union": prior + recipe["residual_weight"] * correction}
        if full is not None:
            wide = full(left_ids, left_features, None, scenario, left_scores)
            scores["full"] = plan.signals(left_ids, wide, left_rows)[0]
        if metadata is not None:
            enriched = metadata(right_ids, right_features, None, scenario, right_scores)
            scores["metadata"] = plan.signals(right_ids, enriched, right_rows)[0]
        return ids, evaluate_blend(scores, recipe["mixture"], (0, len(ids)), "cutoff")

    return predict


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    caches = args.left_cache, args.right_cache
    left_meta, right_meta = [json.loads((path / "meta.json").read_text(encoding="utf-8")) for path in caches]
    plan = UnionPlan(left_meta["feature_names"], right_meta["feature_names"], args.top)
    left, right = [CachedSplit.read(path, "train") for path in caches]
    boundary = training_boundary(left, left_meta), training_boundary(right, right_meta)
    train, _ = combine_caches(left, right, plan, *boundary, training=True)
    print(f"Union fit: {len(train.ids):,} candidates from {len(train.scenario):,} unseen playlists", flush=True)
    left, right = [CachedSplit.read(path, "validation") for path in caches]
    full = load_wide(args.inference_recipe) if args.inference_recipe else None
    validation, full_scores = combine_caches(left, right, plan, full_predict=full)
    report = {"training_groups": len(train.scenario), "training_candidates": len(train.ids), "trials": {}}
    best = (-np.inf, None)
    saved = set()

    def assess(name, residual_scores, correction, full_weight, model=None, tree_count=0):
        nonlocal best
        weights = ([("union", 1 - full_weight), ("full", full_weight)] if 0 < full_weight < 1
                   else [("full" if full_weight else "union", 1.0)])
        scores = {"union": validation.reference + correction * residual_scores, "full": full_scores}
        predictions = evaluate_blend(scores, weights, validation.offsets, "cutoff")
        metrics = validation_metrics(validation, predictions)
        score = metrics["overall"]["score"]
        report["trials"][name] = metrics
        print(f"{name}: {score:.8f}", flush=True)
        if score > best[0]:
            best = score, name
            model_file = f"union_{tree_count}.txt" if model is not None else None
            if model_file and model_file not in saved:
                model.save_model(str(args.output / model_file), num_iteration=tree_count)
                saved.add(model_file)
            recipe = {"selected": name, "validation_score": score, "left_names": plan.left_names,
                      "right_names": plan.right_names, "top": args.top, "model": model_file,
                      "residual_weight": correction, "mixture": weights,
                      "inference_recipe": os.path.relpath(args.inference_recipe.resolve(), args.output.resolve())
                                          if full_weight else None}
            persist_winner(args.output, validation, predictions, recipe)
        report["selected"], report["score"] = best[1], best[0]

    assess("union_prior", 0.0, 0.0, 0.0)
    if full_scores is not None:
        assess("full_on_union", 0.0, 0.0, 1.0)
    dataset = lgb.Dataset(train.features, label=train.labels, init_score=train.reference,
                          group=np.diff(train.offsets).astype(np.int32), feature_name=list(plan.feature_names))
    checkpoints = {args.iterations, *(value for value in (45, 80) if value < args.iterations)}

    def checkpoint(environment):
        iteration = environment.iteration + 1
        if iteration not in checkpoints:
            return
        residual = score_model(environment.model, validation.features, args.threads, iteration)
        for correction in (0.6, 1.0):
            for full_weight in (0, 0.5) if full_scores is not None else (0,):
                assess(f"union_{iteration}_correction_{correction:.1f}_full_{full_weight:.1f}", residual, correction,
                       full_weight, environment.model, iteration)
        write_json(args.output / "metrics.json", report)

    defaults = {"objective": "lambdarank", "lambdarank_truncation_level": 60, "num_leaves": 47,
                "learning_rate": 0.048, "min_data_in_leaf": 52, "max_bin": 127, "feature_fraction": 0.9,
                "lambda_l2": 3.0, "force_col_wise": True, "num_threads": args.threads, "verbosity": -1, "seed": 2026}
    lgb.train(defaults, dataset, num_boost_round=args.iterations, callbacks=[checkpoint])
    print(f"Selected {best[1]} at {best[0]:.8f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left-cache", type=Path, default=Path("artifacts/highscore/cache"))
    parser.add_argument("--right-cache", type=Path, default=Path("artifacts/highscore-metadata/cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore/union-head"))
    parser.add_argument("--inference-recipe", type=Path)
    parser.add_argument("--top", type=int, default=150)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=120)
    args = parser.parse_args()
    if args.top < 50 or min(args.threads, args.iterations) <= 0:
        parser.error("Use at least 50 tracks per head and positive threads and iterations.")
    run(args)


if __name__ == "__main__":
    main()
