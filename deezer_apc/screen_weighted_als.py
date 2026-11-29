"""Screen full ALS retrieval on the fixed C validation playlists."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from .latent import CONFIDENCE


RARITY_LABELS = ("absent", "1_to_5", "6_to_20", "21_to_100", "above_100")
RARITY_EDGES = (0, 5, 20, 100)


def relevance_confidence(lengths, median, exponent):
    return np.clip(((lengths + 5) / (median + 5)) ** -exponent, 0.4, 2.5)


def track_confidence(frequency, median, exponent):
    return np.clip(((frequency + 10) / (median + 10)) ** -exponent, 0.55, 1.8)


@dataclass(frozen=True)
class FactorBank:
    ids: np.ndarray
    vectors: np.ndarray
    frequency: np.ndarray
    median_length: float
    median_frequency: float
    regularization: float
    length_exponent: float
    frequency_exponent: float
    confidence: float

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as saved:
            return cls(saved["ids"], saved["vectors"], saved["frequency"],
                       *(float(saved[field]) for field in tuple(cls.__dataclass_fields__)[3:]))

    def save(self, path):
        np.savez(path, **vars(self))

    def profiles(self, seed_lists, threads):
        factors = self.vectors.shape[1]
        result = np.zeros((len(seed_lists), factors), dtype=np.float32)
        with threadpool_limits(limits=threads, user_api="blas"):
            gram = self.vectors.T @ self.vectors
        with threadpool_limits(limits=1, user_api="blas"):
            for index, seeds in enumerate(seed_lists):
                rows = within(self.ids, np.unique(seeds))
                if not len(rows):
                    continue
                items = self.vectors[rows]
                length_weight = relevance_confidence(len(rows), self.median_length, self.length_exponent)
                item_weights = track_confidence(self.frequency[rows], self.median_frequency, self.frequency_exponent)
                weights = np.asarray(1 + (self.confidence - 1) * length_weight * item_weights, dtype=np.float32)
                # Fold shorter seed sets in with stronger damping than long ones.
                ridge = self.regularization * relevance_confidence(len(rows), self.median_length, 0.5)
                system = gram + (items.T * (weights - 1)) @ items
                system.flat[::factors + 1] += ridge
                result[index] = solve(system, items.T @ weights, assume_a="pos", check_finite=False)
        return result


def within(ids, wanted):
    positions = np.searchsorted(ids, wanted)
    present = positions < len(ids)
    present[present] = ids[positions[present]] == wanted[present]
    return positions[present]


def fit(matrix, frequency, args):
    from implicit.cpu.als import AlternatingLeastSquares

    lengths = np.diff(matrix.indptr)
    seen = np.flatnonzero(frequency).astype(np.int32)
    if not len(seen):
        raise ValueError("The ALS training graph has no track interactions.")
    median_length = float(np.median(lengths[lengths > 0]))
    median_frequency = float(np.median(frequency[seen]))
    item_weights = track_confidence(frequency, median_frequency, args.frequency_exponent).astype(np.float32)
    row_weights = relevance_confidence(lengths, median_length, args.length_exponent).astype(np.float32)

    # The caller retires the positional graph at this stage. Reuse its CSR storage.
    for start in range(0, matrix.shape[0], 8192):
        ends = matrix.indptr[start:start + 8193]
        lo, hi = ends[[0, -1]]
        weights = np.repeat(row_weights[start:start + len(ends) - 1], np.diff(ends))
        weights *= item_weights[matrix.indices[lo:hi]]
        matrix.data[lo:hi] = 1 + (args.confidence - 1) * weights
    print(f"Fitting {args.factors}-factor ALS on {matrix.shape[0]:,} playlists and {matrix.nnz:,} interactions",
          flush=True)

    def progress(iteration, elapsed, _loss):
        print(f"ALS epoch {iteration + 1}/{args.iterations} ({elapsed:.1f}s)", flush=True)

    with threadpool_limits(limits=1, user_api="blas"):
        model = AlternatingLeastSquares(factors=args.factors, iterations=args.iterations,
                                       regularization=args.regularization, alpha=1.0, num_threads=args.threads,
                                       random_state=args.seed)
        model.fit(matrix, show_progress=False, callback=progress)
    model.user_factors = None
    vectors = model.item_factors if len(seen) == matrix.shape[1] else model.item_factors[seen]
    return FactorBank(seen, vectors, frequency[seen], median_length, median_frequency, args.regularization,
                      args.length_exponent, args.frequency_exponent, args.confidence)


def select_bank_rows(bank, maximum):
    if not maximum or maximum >= len(bank.ids):
        return np.arange(len(bank.ids), dtype=np.int32)
    order = np.lexsort((bank.ids, -bank.frequency))[:maximum]
    return np.sort(order)


def best(ids, scores, limit):
    if len(scores) > limit:
        threshold = np.partition(scores, -limit)[-limit]
        chosen = np.flatnonzero(scores > max(threshold, 0))
        if threshold > 0:
            ties = np.flatnonzero(scores == threshold)
            ties = ties[np.argsort(ids[ties], kind="stable")[:limit - len(chosen)]]
            chosen = np.concatenate((chosen, ties))
        ids, scores = ids[chosen], scores[chosen]
    order = np.lexsort((ids, -scores))
    order = order[scores[order] > 0]
    return ids[order], scores[order]


def proposals(bank, seeds, profiles, current, item_rows, limit, item_block, query_batch, threads):
    empty = (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32))
    natural = [empty] * len(seeds)
    novel = [empty] * len(seeds)
    active = np.flatnonzero(np.any(profiles, axis=1))
    full_catalog = len(item_rows) == len(bank.ids)
    with threadpool_limits(limits=threads, user_api="blas"):
        for start in range(0, len(active), query_batch):
            batch = active[start:start + query_batch]
            for offset in range(0, len(item_rows), item_block):
                block = slice(offset, offset + item_block) if full_catalog else item_rows[offset:offset + item_block]
                ids = bank.ids[block]
                scores = profiles[batch] @ bank.vectors[block].T
                for row, values in zip(batch, scores, strict=True):
                    positions = within(ids, seeds[row])
                    values[positions] = -np.inf
                    cached_in_block = len(within(ids, current[row]))
                    # Removing at most this many cached IDs from the block's
                    # highest predictions still leaves the exact novel top-k.
                    rated, strengths = best(ids, values, limit + cached_in_block)
                    outside = ~np.isin(rated, current[row], kind="sort")
                    for result, ranked, confidence in (
                        (natural, rated[:limit], strengths[:limit]),
                        (novel, rated[outside][:limit], strengths[outside][:limit]),
                    ):
                        previous_ids, previous_scores = result[row]
                        result[row] = best(np.r_[previous_ids, ranked], np.r_[previous_scores, confidence], limit)
            if start + query_batch >= len(active) or (start // query_batch + 1) % 8 == 0:
                print(f"ALS exact retrieval: {min(start + query_batch, len(active)):,}/{len(active):,} "
                      "seeded validation playlists", flush=True)
    return {"natural": natural, "novel_only": novel}


def cached_candidates(queries, arrays, reference, catalog_size):
    candidates, top = [], []
    for row, query in enumerate(queries):
        lo, hi = arrays["offsets"][row:row + 2]
        ids = arrays["ids"][lo:hi]
        if (ids.min() < 0 or ids.max() >= catalog_size or len(np.unique(ids)) != len(ids)
                or np.isin(ids, query.seeds).any()
                or not np.array_equal(np.isin(ids, query.target), arrays["labels"][lo:hi])):
            raise ValueError(f"C cache group {row} differs from the graph's reconstructed validation mask.")
        order = np.lexsort((ids, -reference[lo:hi]))[:300]
        candidates.append(ids)
        top.append(ids[order])
    return candidates, top


def rarity_counts(ids, frequency):
    bins = np.searchsorted(RARITY_EDGES, frequency[ids], side="left")
    return np.bincount(bins, minlength=len(RARITY_LABELS))


def coverage(queries, candidates, heads, search_ids, frequency, predictions):
    grouped = defaultdict(list)
    rare = np.zeros((5, len(RARITY_LABELS)), dtype=np.int64)
    for query, current, head, (ids, _) in zip(queries, candidates, heads, predictions, strict=True):
        relevant = ids[np.isin(ids, query.target)]
        novel = relevant[~np.isin(relevant, current)]
        lower = relevant[~np.isin(relevant, head)]
        available = search_ids[within(search_ids, query.target)]
        c_hits = np.isin(current, query.target).sum()
        count = query.target_count
        measured = (len(ids), len(relevant), len(novel), len(lower), len(relevant) / count, c_hits / count,
                    (c_hits + len(novel)) / count, len(novel) / count, len(lower) / count, len(available) / count)
        grouped["overall"].append(measured)
        grouped[str(query.scenario)].append(measured)
        if len(ids):
            grouped["with_als_proposals"].append(measured)
        for row, tracks in enumerate((query.target, available, relevant, novel, lower)):
            rare[row] += rarity_counts(tracks, frequency)
    fields = ("proposals", "relevant", "novel_relevant", "relevant_outside_top300", "source_recall",
              "C_candidate_recall", "C_candidate_recall_with_proposals", "extra_raw_candidate_recall",
              "candidate_recall_outside_top300", "hidden_recall_ceiling_within_search_catalog")
    validation = {}
    for name, rows in grouped.items():
        values = np.asarray(rows)
        validation[name] = {"playlists": len(rows), "sourced_playlists": int(np.count_nonzero(values[:, 0])),
                            "novel_relevant_total": int(values[:, 2].sum()),
                            "novel_relevant_playlists": int(np.count_nonzero(values[:, 2])),
                            "relative_to_full_C_and_prior_top300": dict(zip(fields, values.mean(axis=0).tolist()))}
    rarity_fields = ("hidden_catalog_tracks", "searchable_hidden_tracks", "retrieved_hidden_tracks",
                     "novel_hidden_tracks", "hidden_tracks_outside_prior_top300")
    return {"validation": validation,
            "by_graph_frequency": {name: dict(zip(rarity_fields, stats.tolist()))
                                   for name, stats in zip(RARITY_LABELS, rare.T, strict=True)}}


def save_proposals(path, queries, predictions):
    arrays = {"playlist_id": np.asarray([query.id for query in queries])}
    for name, rows in predictions.items():
        arrays[f"{name}_ids"] = np.concatenate([ids for ids, _ in rows])
        arrays[f"{name}_scores"] = np.concatenate([values for _, values in rows])
        arrays[f"{name}_offsets"] = np.r_[0, np.cumsum([len(ids) for ids, _ in rows], dtype=np.int64)]
    np.savez(path, **arrays)


def run(args):
    from .augment_hard import load_split
    from .boosted_search import write_json
    from .screen_local_gram import rebuild_graph

    start = monotonic()
    metadata = json.loads((args.source / "meta.json").read_text(encoding="utf-8"))
    graph, queries = rebuild_graph(args, metadata)
    del graph.transposed
    frequency = graph.frequency
    matrix = graph.matrix
    graph_playlists, graph_interactions = matrix.shape[0], matrix.nnz
    del graph
    arrays = load_split(args.source, "validation", queries, len(metadata["feature_names"]))
    reference = (np.load(args.reference_scores, mmap_mode="r", allow_pickle=False) if args.reference_scores
                 else arrays["reference"])
    if reference.shape != arrays["reference"].shape or reference.dtype.kind != "f" or not np.isfinite(reference).all():
        raise ValueError("Reference scores must be finite and aligned with the candidate cache.")
    current, heads = cached_candidates(queries, arrays, reference, matrix.shape[1])

    training_frequency = frequency
    if args.max_playlists and args.max_playlists < graph_playlists:
        sample = np.sort(np.random.default_rng(args.seed).choice(graph_playlists, args.max_playlists, replace=False))
        matrix = matrix[sample]
        training_frequency = np.bincount(matrix.indices, minlength=matrix.shape[1])
    fit_playlists, fit_interactions = matrix.shape[0], matrix.nnz
    fit_started = monotonic()
    bank = fit(matrix, training_frequency, args)
    del matrix
    fit_seconds = monotonic() - fit_started
    args.output.mkdir(parents=True, exist_ok=False)
    bank.save(args.output / "factors.npz")
    rows = select_bank_rows(bank, args.search_tracks)
    seeds = [query.seeds for query in queries]
    screen_started = monotonic()
    profiles = bank.profiles(seeds, args.threads)
    predictions = proposals(bank, seeds, profiles, current, rows, args.proposals, args.item_block,
                            args.query_batch, args.threads)
    save_proposals(args.output / "validation_proposals.npz", queries, predictions)
    search_ids = bank.ids[rows]
    metrics = {name: coverage(queries, current, heads, search_ids, frequency, ranked)
               for name, ranked in predictions.items()}
    report = {"dataset": str(args.dataset), "source": str(args.source), "fit_playlists": fit_playlists,
              "fit_interactions": int(fit_interactions), "graph_playlists": graph_playlists,
              "graph_interactions": int(graph_interactions), "factors": args.factors, "iterations": args.iterations,
              "regularization": args.regularization, "confidence": args.confidence,
              "length_exponent": args.length_exponent, "frequency_exponent": args.frequency_exponent,
              "seed": args.seed, "fit_seed_supported_tracks": len(bank.ids), "exact_search_tracks": len(rows),
              "proposal_limit": args.proposals, "validation_reference": str(args.reference_scores or "cached PatternKNN"),
              "setup_seconds": fit_started - start, "fit_seconds": fit_seconds,
              "screen_seconds": monotonic() - screen_started, "modes": metrics}
    write_json(args.output / "coverage.json", report)
    for name, mode in metrics.items():
        overall = mode["validation"]["overall"]
        gain = overall["relative_to_full_C_and_prior_top300"]["extra_raw_candidate_recall"]
        print(f"ALS {name}: {overall['novel_relevant_total']} hidden tracks outside full C; "
              f"absolute candidate recall gain {gain:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--source", type=Path, default=Path("artifacts/highscore-large-seeds/cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/weighted-als"))
    parser.add_argument("--reference-checkpoint", type=Path, default=Path("artifacts/fm-transformer/fm_transformer.pt"))
    parser.add_argument("--transformer-checkpoint", type=Path, default=Path("artifacts/ensemble/transformer/fm_transformer.pt"))
    parser.add_argument("--reference-scores", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--factors", type=int, default=96)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--regularization", type=float, default=0.18)
    parser.add_argument("--confidence", type=float, default=CONFIDENCE)
    parser.add_argument("--length-exponent", type=float, default=0.5)
    parser.add_argument("--frequency-exponent", type=float, default=0.15)
    parser.add_argument("--max-playlists", type=int, default=0, help="Optional uniform fit subset for a short pilot.")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--proposals", type=int, default=160)
    parser.add_argument("--search-tracks", type=int, default=0, help="Optional popularity cap for exact search.")
    parser.add_argument("--item-block", type=int, default=65_536)
    parser.add_argument("--query-batch", type=int, default=32)
    args = parser.parse_args()
    if (min(args.threads, args.factors, args.iterations, args.proposals, args.item_block, args.query_batch) < 1
            or min(args.max_playlists, args.search_tracks, args.length_exponent, args.frequency_exponent) < 0
            or args.confidence < 1 or args.regularization <= 0):
        parser.error("Use positive ALS and retrieval budgets and a non-negative optional cap.")
    if args.output.exists():
        parser.error("Use a new output directory.")
    run(args)


if __name__ == "__main__":
    main()
