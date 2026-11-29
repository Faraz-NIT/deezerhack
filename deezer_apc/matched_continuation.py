"""Retrieve ordered continuations by comparing matched training-playlist contexts."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np


SCENARIO = "title_first_10"
FEATURE_NAMES = (
    "matched_continuation_lift", "matched_continuation_rate", "matched_continuation_control_rate",
    "matched_continuation_support", "matched_continuation_effect",
)
POSTING_LIMIT = 4096
TITLE_POSTING_LIMIT = 2048
OFFSETS = ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1))


def spaced(rows, limit):
    if len(rows) <= limit:
        return rows
    return rows[np.arange(limit, dtype=np.int64) * len(rows) // limit]


def lookup(sorted_rows, requested):
    indexes = np.searchsorted(sorted_rows, requested)
    found = indexes < len(sorted_rows)
    found[found] = sorted_rows[indexes[found]] == requested[found]
    return indexes, found


def ordered_alignment(observed, rarity):
    """Find a shared offset supported by visible tracks in a consistent order."""
    query_positions = np.arange(1, observed.shape[1] + 1)
    offsets = observed - query_positions
    overlap = observed > 0
    best_count = np.zeros(len(observed), dtype=np.int8)
    best_quality = np.zeros(len(observed), dtype=np.float32)
    best_offset = np.zeros(len(observed), dtype=np.int32)
    best_end = np.zeros(len(observed), dtype=np.int32)
    for column, wanted in enumerate(query_positions):
        positions = observed[:, column, None]
        offset = offsets[:, column]
        coherent = overlap & (positions > 0) & (np.abs(offsets - offset[:, None]) <= 4)
        coherent &= np.sign(observed - positions) == np.sign(query_positions - wanted)
        count = coherent.sum(axis=1)
        quality = (coherent * rarity).sum(axis=1) / (1 + 0.01 * np.abs(offset))
        best = (count > best_count) | ((count == best_count) & (quality > best_quality))
        best_count[best] = count[best]
        best_quality[best] = quality[best]
        best_offset[best] = offset[best]
        best_end[best] = np.where(coherent[best], observed[best], 0).max(axis=1)
    return best_count, best_quality, best_offset, best_end


class MatchedContinuation:
    feature_names = FEATURE_NAMES

    def __init__(self, retriever, max_contexts=2048, window=64):
        if max_contexts < 3 or window < 1:
            raise ValueError("Matched continuation needs at least three contexts and a positive window.")
        self.retriever = retriever
        self.max_contexts = max_contexts
        self.window = window

    def postings(self, track):
        transpose = self.retriever.transposed
        lo, hi = transpose.indptr[track:track + 2]
        return transpose.indices[lo:hi], transpose.data[lo:hi]

    def title_postings(self, title, matches):
        index = self.retriever.title_index
        ranked = {code: affinity for code, affinity in (matches or ()) if affinity >= 0.48}
        exact = index.ids.get(title)
        if exact is not None:
            ranked[exact] = 1.65
        ordered = sorted(ranked, key=lambda code: (-ranked[code], code))[:12]
        return [(index.postings(code), ranked[code]) for code in ordered]

    def contexts(self, seeds, seed_count, title_postings):
        postings = [self.postings(track) for track in seeds]
        pools = [spaced(rows, POSTING_LIMIT) for rows, _ in postings]
        pools.extend(spaced(rows, TITLE_POSTING_LIMIT if affinity >= 1.5 else 256)
                     for rows, affinity in title_postings)
        rows = np.unique(np.concatenate(pools))
        observed = np.zeros((len(rows), len(seeds)), dtype=np.int32)
        for column, (full, positions) in enumerate(postings):
            indexes, found = lookup(full, rows)
            observed[found, column] = positions[indexes[found]].astype(np.int32)
        title_affinity = np.zeros(len(rows), dtype=np.float32)
        for full, affinity in title_postings:
            _, found = lookup(full, rows)
            title_affinity[found] = np.maximum(title_affinity[found], affinity)
        frequency = self.retriever.frequency
        rarity = np.log1p(len(self.retriever.lengths) / (frequency[seeds] + 20)).astype(np.float32)
        count, quality, offset, last = ordered_alignment(observed, rarity)
        boundary = np.maximum(last, seed_count + offset).clip(min=1)
        return rows, count, quality, boundary, title_affinity

    def context_pairs(self, rows, count, quality, boundary, affinity):
        lengths = self.retriever.lengths[rows]
        strong = np.flatnonzero((count >= 3) & (lengths > boundary))
        weak = np.flatnonzero((count <= 2) & (lengths > 3))
        if len(strong) < 3 or len(weak) < 3:
            return strong[:0], weak[:0]

        # Match on the same title-affinity bucket, then on length and prefix popularity.
        title_bin = np.where(affinity >= 1.5, 2, affinity >= 0.48)
        length_bin = np.floor(3 * np.log2(lengths)).astype(np.int32)
        matrix = self.retriever.matrix
        heads = matrix.indptr[rows, None] + np.minimum(np.arange(3), lengths[:, None] - 1)
        popularity = np.log1p(self.retriever.frequency[matrix.indices[heads]]).mean(axis=1)
        pop_bin = np.floor(popularity / 1.2).astype(np.int32)
        # Longest contexts are popped first so longer aligned histories retain comparable exposure.
        controls = defaultdict(list)
        for row in weak[np.lexsort((-rows[weak], lengths[weak]))]:
            controls[(int(title_bin[row]), int(length_bin[row]), int(pop_bin[row]))].append(row)

        priority = np.lexsort((rows[strong], -affinity[strong], -quality[strong], -boundary[strong], -count[strong]))
        paired, matched = [], []
        for row in strong[priority]:
            minimum = boundary[row] + min(4, lengths[row] - boundary[row])
            title = int(title_bin[row])
            length, pop = int(length_bin[row]), int(pop_bin[row])
            for delta_length, delta_pop in OFFSETS:
                choices = controls.get((title, length + delta_length, pop + delta_pop))
                if choices and lengths[choices[-1]] >= minimum:
                    paired.append(row)
                    matched.append(choices.pop())
                    break
            if len(paired) == self.max_contexts:
                break
        return np.asarray(paired, dtype=np.intp), np.asarray(matched, dtype=np.intp)

    def window_counts(self, rows, boundary, width, seeds):
        matrix = self.retriever.matrix
        local = np.repeat(np.arange(len(rows), dtype=np.intp), width)
        position = np.arange(len(local)) - np.repeat(width.cumsum() - width, width) + boundary[local] + 1
        indexes = matrix.indptr[rows[local]] + position - 1
        if np.array_equal(matrix.data[indexes], position):
            tracks = matrix.indices[indexes]
        else:
            subset = matrix[rows]
            local = np.repeat(np.arange(len(rows), dtype=np.intp), np.diff(subset.indptr))
            keep = (subset.data > boundary[local]) & (subset.data <= boundary[local] + width[local])
            local, tracks = local[keep], subset.indices[keep]
        keep = ~np.isin(tracks, seeds)
        keys = np.unique(tracks[keep].astype(np.int64) * len(rows) + local[keep])
        return np.unique((keys // len(rows)).astype(np.int32), return_counts=True)

    def score(self, query, title_matches=None):
        empty = np.empty(0, dtype=np.int32), np.empty((0, len(self.feature_names)), dtype=np.float32)
        if query.scenario != SCENARIO or not query.title or len(query.seeds) < 3:
            return empty
        _, first = np.unique(query.seeds, return_index=True)
        seeds = query.seeds[np.sort(first)]
        if len(seeds) < 3:
            return empty
        title_postings = self.title_postings(query.title, title_matches)
        rows, count, quality, boundary, affinity = self.contexts(seeds, query.seed_count, title_postings)
        paired, matched = self.context_pairs(rows, count, quality, boundary, affinity)
        if len(paired) < 3:
            return empty
        boundary = boundary[paired]
        lengths = self.retriever.lengths
        width = np.minimum(lengths[rows[paired]], lengths[rows[matched]]) - boundary
        width = width.clip(max=self.window)
        strong_ids, strong_counts = self.window_counts(rows[paired], boundary, width, seeds)
        weak_ids, weak_counts = self.window_counts(rows[matched], boundary, width, seeds)
        ids = np.union1d(strong_ids, weak_ids)
        if not len(ids):
            return empty
        strong, weak = np.zeros(len(ids), dtype=np.float32), np.zeros(len(ids), dtype=np.float32)
        strong[np.searchsorted(ids, strong_ids)] = strong_counts
        weak[np.searchsorted(ids, weak_ids)] = weak_counts
        pairs = len(paired)
        global_rate = (self.retriever.frequency[ids] + 0.5) / (len(lengths) + 1)
        prior = 8 * ((strong + weak + 2 * global_rate) / (2 * pairs + 2)).clip(0.002, 0.95)
        lift = np.log((strong + prior) / (weak + prior))
        rate, control = (strong + prior) / (pairs + 8), (weak + prior) / (pairs + 8)
        effect = lift * np.sqrt(np.abs(rate - control)) * (strong + weak) / (strong + weak + 3)
        values = np.column_stack((lift, rate, control, strong, effect)).astype(np.float32)
        return ids, values

    @staticmethod
    def proposals(track_ids, scores, limit=160):
        eligible = np.flatnonzero((scores[:, 3] >= 2) & (scores[:, 4] > 0))
        ordered = np.lexsort((track_ids[eligible], -scores[eligible, 4]))[:limit]
        return track_ids[eligible[ordered]]

    @staticmethod
    def features(candidate_ids, track_ids, scores):
        values = np.zeros((len(candidate_ids), len(FEATURE_NAMES)), dtype=np.float32)
        indexes, found = lookup(track_ids, candidate_ids)
        values[found] = scores[indexes[found]]
        return values


def screen(args):
    from .augment_hard import load_split
    from .augment_pair_transitions import rebuild_inputs

    metadata = json.loads((args.source / "meta.json").read_text(encoding="utf-8"))
    sparse_source, split = rebuild_inputs(args, metadata)
    scorer = MatchedContinuation(sparse_source.retriever, args.contexts, args.window)
    queries = split["validation"]
    arrays = load_split(args.source, "validation", queries, len(metadata["feature_names"]))
    reference = (np.load(args.reference_scores, mmap_mode="r", allow_pickle=False) if args.reference_scores
                 else arrays["reference"])
    if reference.shape != arrays["reference"].shape or reference.dtype.kind != "f":
        raise ValueError("Reference scores must be a float array aligned with the C validation cache.")
    selected = [row for row, query in enumerate(queries) if query.scenario == SCENARIO]
    if not selected:
        raise ValueError("The cache has no title-plus-ten validation playlists.")
    title_matches = scorer.retriever.title_index.matches((queries[row].title for row in selected), min(args.threads, 4))

    def check(row):
        query = queries[row]
        visible = SimpleNamespace(title=query.title, seeds=query.seeds, scenario=query.scenario, seed_count=query.seed_count)
        source_ids, source_scores = scorer.score(visible, title_matches.get(visible.title))
        proposals = scorer.proposals(source_ids, source_scores, args.proposals)
        lo, hi = arrays["offsets"][row:row + 2]
        ids, scores, labels = arrays["ids"][lo:hi], reference[lo:hi], arrays["labels"][lo:hi]
        if not np.isfinite(scores).all():
            raise ValueError(f"Non-finite C scores in validation group {row}.")
        if np.isin(ids, query.seeds).any() or not np.array_equal(np.isin(ids, query.target), labels):
            raise ValueError(f"C validation group {row} differs from its reconstructed playlist mask.")
        order = np.lexsort((ids, -scores))
        # Hidden labels are used exclusively to measure the already-sealed proposals.
        relevant = np.isin(proposals, query.target)
        new = ~np.isin(proposals, ids)
        below_head = ~np.isin(proposals, ids[order[:100]])
        below_cutoff = ~np.isin(proposals, ids[order[:50]])
        raw_hits = int(labels.sum())
        return (len(proposals), int(relevant.sum()), int((new & relevant).sum()), int((below_head & relevant).sum()),
                int((below_cutoff & relevant).sum()), raw_hits / query.target_count,
                (raw_hits + int((new & relevant).sum())) / query.target_count)

    with ThreadPoolExecutor(max_workers=args.threads) as executor:
        records = np.asarray(list(executor.map(check, selected)))
    fields = ("proposals", "relevant", "novel_relevant", "relevant_outside_top100", "relevant_outside_top50",
              "original_candidate_recall", "candidate_recall_with_proposals")
    report = {"scenario": SCENARIO, "playlists": len(selected), "contexts": args.contexts, "window": args.window,
              "proposal_limit": args.proposals, "sourced_playlists": int(np.count_nonzero(records[:, 0])),
              "reference_scores": str(args.reference_scores) if args.reference_scores else "cached PatternKNN",
              "means_per_playlist": dict(zip(fields, records.mean(axis=0).tolist(), strict=True))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--source", type=Path, default=Path("artifacts/highscore-large-seeds/cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/matched-continuation/coverage.json"))
    parser.add_argument("--reference-checkpoint", type=Path, default=Path("artifacts/fm-transformer/fm_transformer.pt"))
    parser.add_argument("--transformer-checkpoint", type=Path, default=Path("artifacts/ensemble/transformer/fm_transformer.pt"))
    parser.add_argument("--reference-scores", type=Path, help="Optional aligned C validation score array")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--contexts", type=int, default=2048)
    parser.add_argument("--window", type=int, default=64)
    parser.add_argument("--proposals", type=int, default=160)
    parser.set_defaults(screen_only=True)
    args = parser.parse_args()
    if min(args.threads, args.window, args.proposals) < 1 or args.contexts < 3:
        parser.error("Use positive budgets and at least three contexts.")
    screen(args)


if __name__ == "__main__":
    main()
