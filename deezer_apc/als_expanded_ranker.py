"""Train and evaluate a ranker on C candidates augmented with ALS retrieval."""

import argparse
from dataclasses import dataclass
from itertools import islice
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np

from .boosted_search import persist_winner, write_json
from .head_export import catalog_hash
from .ranker_search import CachedSplit, validation_metrics
from .screen_weighted_als import FactorBank, proposals, select_bank_rows
from .tail_ranker import split_groups
from .union_head_ranker import training_boundary
from .wide_ranker import FeaturePlan, make_training, score_model


EXTRA_FEATURES = (
    "expansion_has_c_features", "expansion_pattern_margin", "expansion_pattern_rank",
    "expansion_als_dot", "expansion_als_relative", "expansion_als_rank",
    "expansion_als_available", "expansion_als_novel_rank", "expansion_als_track_frequency",
    "expansion_catalog_popularity", "expansion_same_artist", "expansion_same_album",
    "expansion_seed_count", "expansion_has_title",
)


@dataclass(frozen=True)
class ExpansionPlan:
    raw_names: tuple[str, ...]
    base_top: int
    als_top: int

    @property
    def feature_names(self):
        return (*self.raw_names, *EXTRA_FEATURES)

    def base(self, ids, rows, reference):
        if (ids.ndim != 1 or ids.dtype.kind not in "iu" or len(ids) < 50
                or rows.shape != (len(ids), len(self.raw_names)) or reference.shape != ids.shape
                or not np.isfinite(reference).all()):
            raise ValueError("The candidate list does not match the C ranker's input schema.")
        order = np.lexsort((ids, -reference))[:self.base_top]
        return ids[order], rows[order], reference[order]


def matching_category(codes, seeds, ids):
    candidate = codes[ids]
    return ((candidate[:, None] == codes[seeds]) & (candidate[:, None] > 0)).sum(axis=1)


def compose(query, base, novel, profile, bank, catalog, plan):
    cached, raw, prior = base
    ids = np.r_[cached, novel].astype(np.int32, copy=False)
    count = len(cached)
    if (ids.min() < 0 or ids.max() >= len(catalog.ids) or len(np.unique(ids)) != len(ids)
            or np.isin(ids, query.seeds).any()):
        raise ValueError(f"Invalid expanded candidate IDs on playlist {query.id!r}.")
    features = np.full((len(ids), len(plan.feature_names)), np.nan, dtype=np.float32)
    width = len(plan.raw_names)
    features[:count, :width] = raw
    signals = features[:, width:]
    rank = np.arange(1, len(ids) + 1, dtype=np.float32)
    signals[:, 0] = rank <= count
    boundary = prior[49]
    spread = max(float(prior[0] - boundary), 1e-8)
    signals[:count, 1] = np.clip((prior - boundary) / spread, -8.0, 8.0)
    signals[:count, 2] = 1 / np.sqrt(rank[:count])

    rows = np.searchsorted(bank.ids, ids)
    supported = rows < len(bank.ids)
    supported[supported] = bank.ids[rows[supported]] == ids[supported]
    signals[supported, 8] = np.log1p(bank.frequency[rows[supported]])
    if profile.any() and supported.any():
        positions = np.flatnonzero(supported)
        dot = np.einsum("ij,j->i", bank.vectors[rows[positions]], profile)
        order = np.lexsort((ids[positions], -dot))
        signals[positions, 3] = dot
        signals[positions, 4] = dot / max(float(np.max(np.abs(dot))), 1e-8)
        signals[positions[order], 5] = 1 / np.sqrt(rank[:len(positions)])
    signals[:, 6] = supported & bool(profile.any())
    signals[count:, 7] = 1 / np.sqrt(rank[:len(novel)])
    signals[:, 9] = np.log1p(np.maximum(catalog.popularity[ids], 0))
    signals[:, 10] = matching_category(catalog.artist, query.seeds, ids)
    signals[:, 11] = matching_category(catalog.album, query.seeds, ids)
    signals[:, 12] = query.seed_count
    signals[:, 13] = bool(query.title)
    return ids, features


class ExpandedRanker:
    def __init__(self, plan, bank, catalog, search_tracks, threads, model=None):
        self.plan = plan
        self.bank = bank
        self.catalog = catalog
        self.threads = threads
        self.model = model
        if (not len(bank.ids) or bank.ids[0] < 0 or bank.ids[-1] >= len(catalog.ids)
                or np.any(np.diff(bank.ids) <= 0) or len(bank.vectors) != len(bank.ids)
                or len(bank.frequency) != len(bank.ids)):
            raise ValueError("The ALS factors do not match the catalog layout.")
        self.search = select_bank_rows(bank, search_tracks)

    def expand(self, queries, rows):
        iterator = iter(rows)
        profiles = self.bank.profiles([query.seeds for query in queries], self.threads)
        for start in range(0, len(queries), 256):
            batch = queries[start:start + 256]
            base = [self.plan.base(*row) for row in islice(iterator, len(batch))]
            if len(base) != len(batch):
                raise ValueError("The candidate stream ended before all query rows.")
            vectors = profiles[start:start + len(batch)]
            result = proposals(self.bank, [query.seeds for query in batch], vectors,
                               [row[0] for row in base], self.search, self.plan.als_top,
                               65_536, 32, self.threads)
            for query, row, (ids, _), profile in zip(batch, base, result["novel_only"], vectors, strict=True):
                yield compose(query, row, ids, profile, self.bank, self.catalog, self.plan)
            print(f"Expanded ALS slates: {start + len(batch):,}/{len(queries):,} playlists", flush=True)
        if next(iterator, None) is not None:
            raise ValueError("The candidate stream has extra query rows.")

    def rank(self, queries, rows):
        if self.model is None:
            raise ValueError("Load the fitted ALS ranker before producing ranked heads.")
        for ids, features in self.expand(queries, rows):
            yield ids, self.model.predict(features, raw_score=True, num_threads=1)


def load_ranker(recipe_path, catalog, threads=2):
    path = Path(recipe_path)
    recipe = json.loads(path.read_text(encoding="utf-8"))
    plan = ExpansionPlan(tuple(recipe["raw_feature_names"]), recipe["base_top"], recipe["als_top"])
    bank = FactorBank.load(path.parent / recipe["factors"])
    model = lgb.Booster(model_file=str(path.parent / recipe["model"]))
    ranker = ExpandedRanker(plan, bank, catalog, recipe["search_tracks"], threads, model)
    if (model.feature_name() != list(plan.feature_names) or recipe["catalog_size"] != len(catalog.ids)
            or recipe["catalog_fingerprint"] != catalog_hash(bank.ids, catalog)):
        raise ValueError("The ALS ranker, factors and catalog do not match the saved scoring recipe.")
    return ranker


def stratified_sample(scenarios, first, maximum, seed):
    appended = scenarios[first:]
    if maximum >= len(appended):
        return np.arange(first, len(scenarios), dtype=np.int64)
    labels, sizes = np.unique(appended, return_counts=True)
    allocation = maximum * sizes / len(appended)
    quotas = allocation.astype(int)
    leftovers = maximum - sum(quotas)
    quotas[np.argsort(quotas - allocation, kind="stable")[:leftovers]] += 1
    rng = np.random.default_rng(seed)
    groups = [rng.choice(np.flatnonzero(appended == tag), count, replace=False)
              for tag, count in zip(labels, quotas, strict=True)]
    return first + np.sort(np.concatenate(groups))


def cached_rows(split, queries, groups):
    for index in groups:
        lo, hi = split.offsets[index:index + 2]
        ids = split.ids[lo:hi]
        query = queries[index]
        if not np.array_equal(np.isin(ids, query.target), split.labels[lo:hi]):
            raise ValueError(f"C labels differ from the replayed mask on playlist group {index}.")
        yield ids, split.features[lo:hi], split.reference[lo:hi]


def materialize(path, ranker, split, queries, groups):
    chosen = [queries[index] for index in groups]
    maximum = len(chosen) * (ranker.plan.base_top + ranker.plan.als_top)
    values = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                      shape=(maximum, len(ranker.plan.feature_names)))
    ids = np.empty(maximum, dtype=np.int32)
    labels = np.empty(maximum, dtype=np.uint8)
    offsets = [0]
    source = cached_rows(split, queries, groups)
    for query, (tracks, features) in zip(chosen, ranker.expand(chosen, source), strict=True):
        start, end = offsets[-1], offsets[-1] + len(tracks)
        ids[start:end], values[start:end] = tracks, features
        labels[start:end] = np.isin(tracks, query.target)
        offsets.append(end)
    end = offsets[-1]
    values.flush()
    reference = values[:end, len(ranker.plan.raw_names) + 1]
    # ALS-only candidates have no C score and cannot enter the Pattern-only reference ranking.
    reference = np.nan_to_num(np.asarray(reference), nan=-9.0)
    return CachedSplit(values[:end], ids[:end], labels[:end], np.asarray(offsets, dtype=np.int64),
                       split.target_count[groups], split.scenario[groups], np.empty(0), reference)


def fit(ranker, source, queries, fitting, development, args):
    started = monotonic()
    with TemporaryDirectory(dir=args.output, prefix="expanded-features-") as temporary:
        fit_rows, dev_rows = (materialize(Path(temporary) / f"{name}.npy", ranker, source, queries, indices)
                              for name, indices in (("fit", fitting), ("dev", development)))
        dataset, groups, candidates = make_training(fit_rows, FeaturePlan(ranker.plan.feature_names, ()), 0.45)
        print(f"Fitting expanded ranker on {candidates:,} candidates from {groups:,} playlists "
              f"after {monotonic() - started:.1f}s of retrieval", flush=True)
        params = {"objective": "lambdarank", "lambdarank_truncation_level": 65, "learning_rate": 0.055,
                  "num_leaves": 55, "min_data_in_leaf": 72, "max_bin": 127, "lambda_l2": 3.0,
                  "feature_fraction": 0.9, "data_sample_strategy": "goss", "force_col_wise": True,
                  "num_threads": args.threads, "verbosity": -1, "seed": args.seed}
        checkpoints = {max(1, args.iterations // 3), max(1, 2 * args.iterations // 3), args.iterations}
        trials = {"pattern": validation_metrics(dev_rows, dev_rows.reference)}
        best = (-np.inf, 0)

        def check(state):
            nonlocal best
            iteration = state.iteration + 1
            if iteration not in checkpoints:
                if iteration % 30 == 0:
                    print(f"ALS expansion fitted {iteration}/{args.iterations} trees", flush=True)
                return
            scores = score_model(state.model, dev_rows.features, args.threads, iteration)
            metrics = validation_metrics(dev_rows, scores)
            trials[f"trees_{iteration}"] = metrics
            score = metrics["overall"]["score"]
            print(f"ALS expansion development {iteration} trees: {score:.8f}", flush=True)
            if score > best[0]:
                best = score, iteration
                state.model.save_model(str(args.output / "expanded.txt"), num_iteration=iteration)

        lgb.train(params, dataset, num_boost_round=args.iterations, callbacks=[check])
        del dataset, fit_rows, dev_rows
    return {"selected_iteration": best[1], "selected_score": best[0], "fit_playlists": groups,
            "fit_candidates": candidates, "development_playlists": len(development), "development": trials,
            "training_seconds": monotonic() - started}


def novelty_metrics(source, expansion, scores, base_top):
    added, novel, selected, selected_novel = 0, 0, 0, 0
    for a, b, lo, hi in zip(source.offsets[:-1], source.offsets[1:], expansion.offsets[:-1],
                             expansion.offsets[1:], strict=True):
        ids = expansion.ids[lo:hi]
        correct = expansion.labels[lo:hi].astype(bool)
        old = source.ids[a:b]
        is_new = np.arange(len(ids)) >= min(base_top, len(old))
        outside_full = ~np.isin(ids, old)
        top50 = np.lexsort((ids, -scores[lo:hi]))[:50]
        added += int((is_new & correct).sum())
        novel += int((outside_full & correct).sum())
        selected += int((is_new & correct)[top50].sum())
        selected_novel += int((outside_full & correct)[top50].sum())
    return {"C_head_size": base_top, "added_relevant_outside_C_head": added, "added_relevant_outside_full_C": novel,
            "promoted_relevant_outside_C_head": selected, "promoted_relevant_outside_full_C": selected_novel}


def screen_holdout(ranker, source, queries, recipe, args):
    ranker.model = lgb.Booster(model_file=str(args.output / recipe["model"]))
    with TemporaryDirectory(dir=args.output, prefix="holdout-features-") as temporary:
        expansion = materialize(Path(temporary) / "holdout.npy", ranker, source, queries, np.arange(len(queries)))
        scores = score_model(ranker.model, expansion.features, args.threads, recipe["iteration"])
        metrics = {"expanded": validation_metrics(expansion, scores),
                   "original_pattern": validation_metrics(source, source.reference),
                   "expansion_novelty": novelty_metrics(source, expansion, scores, ranker.plan.base_top)}
        if args.incumbent_scores is not None:
            previous = np.load(args.incumbent_scores, mmap_mode="r", allow_pickle=False)
            if previous.shape != source.reference.shape or previous.dtype.kind != "f" or not np.isfinite(previous).all():
                raise ValueError("Frozen C+pair scores do not align with the validation cache.")
            metrics["frozen_pair"] = validation_metrics(source, previous)

        for field in ("ids", "labels", "offsets", "target_count", "scenario"):
            np.save(args.output / f"validation_{field}.npy", getattr(expansion, field), allow_pickle=False)
        recipe["validation_score"] = metrics["expanded"]["overall"]["score"]
        persist_winner(args.output, expansion, scores, recipe)
        del expansion
    return metrics


def run(args):
    from .augment_hard import load_split
    from .augment_track_text import rebuild_queries

    metadata = json.loads((args.cache / "meta.json").read_text(encoding="utf-8"))
    plan = ExpansionPlan(tuple(metadata["feature_names"]), args.base_top, args.als_top)
    if metadata.get("training_head", 0) < plan.base_top or len(set(plan.feature_names)) != len(plan.feature_names):
        raise ValueError("The source cache needs the matching C features and the full training head.")
    args.output.mkdir(parents=True, exist_ok=False)
    catalog, queries = rebuild_queries(args, metadata)
    bank = FactorBank.load(args.factors)
    ranker = ExpandedRanker(plan, bank, catalog, args.search_tracks, args.threads)
    training = CachedSplit(**load_split(args.cache, "train", queries["train"], len(plan.raw_names)))
    first = training_boundary(training, metadata)
    sample = stratified_sample(training.scenario, first, args.training_playlists, args.seed)
    sample_split = SimpleNamespace(scenario=training.scenario[sample])
    fit_indices, dev_indices = split_groups(sample_split, 0, args.development_fraction, args.seed + 1)
    report = fit(ranker, training, queries["train"], sample[fit_indices], sample[dev_indices], args)
    del training
    recipe = {"model": "expanded.txt", "factors": os.path.relpath(args.factors.resolve(), args.output.resolve()),
              "raw_feature_names": plan.raw_names, "cache_sources": metadata["sources"],
              "extra_rank_playlists": metadata["extra_rank_playlists"],
              "base_top": plan.base_top, "als_top": plan.als_top, "search_tracks": args.search_tracks,
              "catalog_size": len(catalog.ids), "catalog_fingerprint": catalog_hash(bank.ids, catalog),
              "iteration": report["selected_iteration"], "development_score": report["selected_score"],
              "training_playlists": len(sample), "split_seed": args.seed,
              "development_fraction": args.development_fraction}
    write_json(args.output / "recipe.json", recipe)
    np.savez(args.output / "training_split.npz", fit=sample[fit_indices], development=sample[dev_indices])
    print(f"Frozen on appended development at {recipe['iteration']} trees", flush=True)
    validation = CachedSplit(**load_split(args.cache, "validation", queries["validation"], len(plan.raw_names)))
    report["holdout"] = screen_holdout(ranker, validation, queries["validation"], recipe, args)
    write_json(args.output / "metrics.json", report)
    print(f"ALS expansion holdout score: {recipe['validation_score']:.8f}", flush=True)
    print(report["holdout"]["expansion_novelty"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--cache", type=Path, default=Path("artifacts/highscore-large-joint-pairs/cache"))
    parser.add_argument("--factors", type=Path, default=Path("artifacts/weighted-als-joint/factors.npz"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore-large-joint-pairs/als-expanded"))
    parser.add_argument("--reference-checkpoint", type=Path, default=Path("artifacts/fm-transformer/fm_transformer.pt"))
    parser.add_argument("--transformer-checkpoint", type=Path, default=Path("artifacts/ensemble/transformer/fm_transformer.pt"))
    parser.add_argument("--incumbent-scores", type=Path)
    parser.add_argument("--training-playlists", type=int, default=3000)
    parser.add_argument("--development-fraction", type=float, default=0.18)
    parser.add_argument("--base-top", type=int, default=300)
    parser.add_argument("--als-top", type=int, default=160)
    parser.add_argument("--search-tracks", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=150)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    if (args.base_top < 50 or args.search_tracks < 0 or not 0 < args.development_fraction < 1
            or min(args.als_top, args.training_playlists, args.iterations, args.threads) < 1):
        parser.error("Use positive budgets, at least 50 C tracks, and a nonempty development fraction.")
    run(args)


if __name__ == "__main__":
    main()
