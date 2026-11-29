"""Screen bounded title-name SVD retrieval on the frozen validation playlists."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.sparse import csr_matrix, diags, hstack
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_limits

from .supervised_title import SCENARIOS, highest, unit


def title_groups(titles, normalize, minimum, limit):
    translations = {title: normalize(title) for title in dict.fromkeys(titles) if title}
    keys = [translations.get(title, "") for title in titles]
    counts = Counter(key for key in keys if key)
    names = sorted((name for name, count in counts.items() if count >= minimum),
                   key=lambda name: (-counts[name], name))[:limit]
    classes = {name: row for row, name in enumerate(names)}
    codes = np.fromiter((classes.get(key, -1) for key in keys), dtype=np.int32, count=len(keys))
    return names, codes, np.array([counts[name] for name in names], dtype=np.int32)


def title_counts(matrix, codes, support, track_ids, cap):
    rows = np.flatnonzero(codes >= 0)
    ordered = rows[np.argsort(codes[rows], kind="stable")]
    offsets = np.r_[0, support.cumsum(dtype=np.int64)]
    sizes = np.minimum(support, cap)
    segments = [ordered[lo + np.arange(size, dtype=np.int64) * (hi - lo) // size]
                for lo, hi, size in zip(offsets[:-1], offsets[1:], sizes, strict=True)]
    selected = np.concatenate(segments)
    lengths = np.diff(matrix.indptr)[selected].astype(np.float32)
    weights = (np.clip(lengths, 8, 160) / 32) ** -.35
    membership = csr_matrix((weights, np.arange(len(selected), dtype=np.int32), np.r_[0, sizes.cumsum()]),
                            shape=(len(support), len(selected)))
    feedback = matrix[selected][:, track_ids]
    feedback.data.fill(1)
    return membership @ feedback, sizes


class TitleNameSVD:
    def __init__(self, names, support, title_factors, track_ids, track_factors, normalize, threads):
        self.names = names
        self.support = support
        self.classes = {name: row for row, name in enumerate(names)}
        self.title_factors = title_factors
        self.track_ids = track_ids
        self.track_factors = track_factors
        self.normalized_tracks = unit(track_factors)
        self.normalize = normalize
        self.threads = threads
        self.title_index = None

    def profiles(self, queries):
        keys = [self.normalize(query.title) if query.title else "" for query in queries]
        missing = list(dict.fromkeys(key for key in keys if key and key not in self.classes))
        neighbors = {}
        if missing:
            if self.title_index is None:
                from .retrieval import TitleIndex

                self.title_index = TitleIndex(self.names)
            neighbors = self.title_index.matches(missing, self.threads)
        profiles = np.zeros((len(keys), self.title_factors.shape[1]), dtype=np.float32)
        routes = []
        for row, key in enumerate(keys):
            exact = self.classes.get(key)
            if exact is not None:
                profiles[row] = self.title_factors[exact]
                routes.append("exact")
                continue
            matched = [(int(code), affinity) for code, affinity in neighbors.get(key, ())[:10] if affinity >= .30]
            if matched:
                ids, strengths = zip(*matched, strict=True)
                weights = np.asarray(strengths, dtype=np.float32) ** 3
                weights *= (self.support[list(ids)] / (self.support[list(ids)] + 5)) ** .25
                profiles[row] = np.average(self.title_factors[list(ids)], axis=0, weights=weights)
                routes.append("fuzzy")
            else:
                routes.append("missing")
        return unit(profiles), routes

    def proposals(self, queries, limit, seed_weight=.25):
        profiles, routes = self.profiles(queries)
        for row, query in enumerate(queries):
            if not seed_weight or query.scenario != "title_first_1" or routes[row] == "missing" or not len(query.seeds):
                continue
            seed = int(query.seeds[0])
            current = np.searchsorted(self.track_ids, seed)
            if current < len(self.track_ids) and self.track_ids[current] == seed and self.normalized_tracks[current].any():
                profiles[row] = (1 - seed_weight) * profiles[row] + seed_weight * self.normalized_tracks[current]
        profiles = unit(profiles)
        output = []
        for start in range(0, len(profiles), 16):
            scores = profiles[start:start + 16] @ self.track_factors.T
            for position, values in enumerate(scores, start):
                query = queries[position]
                valid = np.flatnonzero((values > 0) & ~np.isin(self.track_ids, query.seeds))
                order = highest(self.track_ids[valid], values[valid], limit)
                output.append(self.track_ids[valid[order]])
        return output, routes


def fit(matrix, titles, args, normalize):
    names, codes, support = title_groups(titles, normalize, args.min_title, args.titles)
    if not names:
        raise ValueError("No title class met the minimum background-playlist occurrence.")
    frequency = np.bincount(matrix.indices, minlength=matrix.shape[1])
    tracks = np.flatnonzero(frequency >= args.min_track).astype(np.int32)
    track_ids = np.sort(tracks[highest(tracks, frequency[tracks], args.tracks)])
    if not len(track_ids):
        raise ValueError("No track met the minimum background-playlist occurrence.")

    started = monotonic()
    counts, sampled = title_counts(matrix, codes, support, track_ids, args.per_title)
    rank = min(args.rank, len(names), len(track_ids))
    prior = ((frequency[track_ids] + 8) / (np.median(frequency[track_ids]) + 8)) ** -.20
    balance = np.clip((sampled / np.median(sampled)) ** -.22, .35, 1.8).astype(np.float32)
    np.log1p(counts.data, out=counts.data)
    counts.data *= prior.astype(np.float32)[counts.indices]
    counts.data *= np.repeat(balance, np.diff(counts.indptr))
    nonzeros = counts.nnz
    # Repeated one-hot playlist columns have the same contribution to the row Gram as this diagonal.
    one_hot = diags((.45 * np.sqrt(sampled) * balance).astype(np.float32), format="csr")
    design = hstack((counts, one_hot), format="csr", dtype=np.float32)
    del counts, one_hot
    print(f"Title count matrix {design.shape}, {nonzeros:,} track associations, rank {rank}", flush=True)
    rows, singular, columns = randomized_svd(design, n_components=rank, n_iter=2, n_oversamples=10,
                                             random_state=args.seed)
    root = np.sqrt(singular)
    title_factors = np.ascontiguousarray(rows * root)
    track_factors = np.ascontiguousarray(columns[:, :len(track_ids)].T * root)
    report = {"background_playlists": matrix.shape[0], "sampled_titled_playlists": int(sampled.sum()),
              "title_classes": len(names), "track_count": len(track_ids), "count_nonzeros": nonzeros,
              "rank": rank, "fit_seconds": monotonic() - started}
    return TitleNameSVD(names, support, title_factors, track_ids, track_factors, normalize, args.threads), report


def reconstruct(args, metadata):
    from .augment_audio import checkpoint_support, collaborative_support
    from .data import load_catalog, load_training
    from .highscore import additional_training

    if (metadata.get("original_training_groups"), metadata.get("extra_rank_playlists")) != (0, 16000):
        raise ValueError("Use the C validation cache with 16,000 appended-only training groups.")
    catalog = load_catalog(args.dataset, audio=False, collaborative_embeddings=False)
    matrix, titles, train, validation, _ = load_training(args.dataset, catalog, 5000, 1000, 2026, ordered=True)
    if len(train) != 5000 or len(validation) != 1000:
        raise ValueError("Could not reproduce the original masked playlists.")
    support = collaborative_support(args.dataset, catalog)
    original, original_report = checkpoint_support(args.reference_checkpoint, catalog, support)
    expanded, expanded_report = checkpoint_support(args.transformer_checkpoint, catalog, support)
    matrix, titles, appended = additional_training(16000)(matrix, titles, original, original_report,
                                                           expanded, expanded_report)
    if len(appended) != 16000:
        raise ValueError("Could not reproduce C's additional masked playlists.")
    return matrix, titles, validation


def screen(model, validation, arrays, reference, limit, seed_weight):
    selected = [(row, query) for row, query in enumerate(validation) if query.scenario in SCENARIOS]
    proposals, routes = model.proposals([query for _, query in selected], limit, seed_weight=seed_weight)
    results, sources = defaultdict(list), defaultdict(Counter)
    for (row, query), ranked, route in zip(selected, proposals, routes, strict=True):
        lo, hi = arrays["offsets"][row:row + 2]
        ids, labels = arrays["ids"][lo:hi], arrays["labels"][lo:hi]
        if np.isin(ids, query.seeds).any() or not np.array_equal(np.isin(ids, query.target), labels):
            raise ValueError(f"C validation candidate labels for playlist row {row} do not replay.")
        values = reference[lo:hi]
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite C reference scores for playlist row {row}.")
        order = np.lexsort((ids, -values))[:100]
        relevant = np.isin(ranked, query.target)
        novel = int((relevant & ~np.isin(ranked, ids)).sum())
        outside_head = int((relevant & ~np.isin(ranked, ids[order])).sum())
        count, existing = query.target_count, labels.sum()
        results[query.scenario].append((len(ranked), relevant.sum() / count, novel, outside_head,
                                        existing / count, (existing + novel) / count))
        sources[query.scenario][route] += 1
    fields = ("proposals", "retrieval_recall", "novel_relevant", "relevant_outside_C_top100",
              "C_candidate_recall", "C_candidate_recall_with_proposals")
    return {name: {"playlists": len(values), "title_routes": dict(sources[name]),
                   "novel_relevant_total": int(np.sum(values, axis=0)[2]),
                   **dict(zip(fields, np.mean(values, axis=0).tolist(), strict=True))}
            for name, values in results.items()}


def run(args):
    from .augment_hard import load_split
    from .title_ensemble import multilingual_title

    started = monotonic()
    metadata = json.loads((args.source / "meta.json").read_text(encoding="utf-8"))
    matrix, titles, validation = reconstruct(args, metadata)
    arrays = load_split(args.source, "validation", validation, len(metadata["feature_names"]))
    reference = (np.load(args.reference_scores, mmap_mode="r", allow_pickle=False) if args.reference_scores
                 else arrays["reference"])
    if reference.shape != arrays["reference"].shape or reference.dtype.kind != "f":
        raise ValueError("Reference scores must align with C's complete validation candidate vector.")
    with threadpool_limits(limits=args.threads):
        model, report = fit(matrix, titles, args, multilingual_title)
        del matrix, titles
        report["validation"] = screen(model, validation, arrays, reference, args.proposals, args.seed_weight)
    report.update(proposal_limit=args.proposals, seed_weight=args.seed_weight, total_seconds=monotonic() - started,
                  reference_scores=str(args.reference_scores) if args.reference_scores else "cached PatternKNN")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--source", type=Path, default=Path("artifacts/highscore-large-joint-pairs/cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/title-name-svd/coverage.json"))
    parser.add_argument("--reference-checkpoint", type=Path, default=Path("artifacts/fm-transformer/fm_transformer.pt"))
    parser.add_argument("--transformer-checkpoint", type=Path, default=Path("artifacts/ensemble/transformer/fm_transformer.pt"))
    parser.add_argument("--reference-scores", type=Path, help="Aligned C validation score array for top-100 analysis")
    parser.add_argument("--min-title", type=int, default=3)
    parser.add_argument("--min-track", type=int, default=4)
    parser.add_argument("--titles", type=int, default=36_000)
    parser.add_argument("--tracks", type=int, default=180_000)
    parser.add_argument("--per-title", type=int, default=400)
    parser.add_argument("--rank", type=int, default=48)
    parser.add_argument("--proposals", type=int, default=150)
    parser.add_argument("--seed-weight", type=float, default=.25)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2059)
    args = parser.parse_args()
    if (min(args.min_title, args.min_track, args.titles, args.tracks, args.per_title, args.rank, args.proposals,
            args.threads) < 1 or not 0 <= args.seed_weight <= 1 or args.seed < 0):
        parser.error("Use positive budgets, a seed weight between zero and one, and a nonnegative seed.")
    run(args)


if __name__ == "__main__":
    main()
