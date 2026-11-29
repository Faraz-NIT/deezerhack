"""Mine local continuation windows conditioned on pairs of observed seeds."""

from functools import lru_cache

import numpy as np

from .boosted_retrieval import PatternKNN
from .retrieval import highest, spaced_sample


class PairTransitions(PatternKNN):
    feature_names = (
        "pair_local_vote", "pair_strongest_vote", "pair_next_vote", "pair_context_consensus", "pair_title_vote",
    )

    def __init__(self, retriever):
        super().__init__(retriever)
        self.pair_context = lru_cache(maxsize=3072)(self.pair_context)

    def pairs(self, seeds, ordered):
        size = len(seeds)
        if ordered:
            left = np.r_[np.arange(size - 1), np.arange(size - 2)]
            right = np.r_[np.arange(1, size), np.arange(2, size)]
            gaps = right - left
            weights = (0.65 + 0.35 * (right + 1) / size) / np.sqrt(gaps)
            chosen = np.lexsort((left, -weights))[:20]
        else:
            left, right = np.triu_indices(size, 1)
            gaps = np.zeros(len(left), dtype=np.int32)
            weights = np.ones(len(left), dtype=np.float32)
            frequency = self.retriever.frequency[seeds]
            priority = 0.35 * np.log1p(np.minimum(frequency[left], frequency[right]))
            artist = self.retriever.catalog.artist[seeds]
            priority += 0.35 * ((artist[left] > 0) & (artist[left] == artist[right]))
            embedding = self.retriever.catalog.collaborative
            if embedding is not None:
                vectors = embedding.vectors[seeds]
                priority += 2 * np.einsum("ij,ij->i", vectors[left], vectors[right])
            chosen = np.lexsort((right, left, -priority))[:20]
        for idx in chosen:
            yield int(seeds[left[idx]]), int(seeds[right[idx]]), int(gaps[idx]), weights[idx]

    def postings(self, seed):
        transpose = self.retriever.transposed
        start, stop = transpose.indptr[seed:seed + 2]
        return transpose.indices[start:stop], transpose.data[start:stop]

    def pair_context(self, first, second, gap):
        first_rows, first_pos = self.postings(first)
        second_rows, second_pos = self.postings(second)
        rows, a, b = np.intersect1d(first_rows, second_rows, assume_unique=True, return_indices=True)
        first_at, second_at = first_pos[a], second_pos[b]
        delta = second_at - first_at
        if gap:
            eligible = (delta > 0) & (delta <= 3 + 2 * gap)
            confidence = (1 + np.abs(delta - gap)) ** -0.85
        else:
            eligible = np.abs(delta) <= 18
            confidence = (1 + np.abs(delta) / 4) ** -0.65
        chosen = spaced_sample(np.flatnonzero(eligible), 384)
        if not len(chosen):
            return None
        rows, first_at, second_at, confidence = (values[chosen] for values in (rows, first_at, second_at, confidence))
        low = np.minimum(first_at, second_at).astype(np.int32)
        high = np.maximum(first_at, second_at).astype(np.int32)
        start = np.maximum(1, high - 7 if gap else low - 20)
        end = np.minimum(self.retriever.lengths[rows], high + (42 if gap else 20))
        tracks, positions, local_row = self.window(rows, start, end)
        if gap:
            distance = positions - high[local_row]
            profile = np.where(distance > 0, 1.0, 0.23) / (1 + np.abs(distance) / 10) ** 0.8
            immediate = (distance > 0) & (distance <= 8)
        else:
            distance = np.minimum(np.abs(positions - low[local_row]), np.abs(positions - high[local_row]))
            profile = (1 + distance / 9) ** -0.8
            immediate = distance <= 7

        unseen = (tracks != first) & (tracks != second)
        tracks, inverse = np.unique(tracks[unseen], return_inverse=True)
        if not len(tracks):
            return None
        votes = (profile * confidence[local_row])[unseen]
        normalization = (confidence.sum() + 3) * (self.retriever.frequency[tracks] + 8) ** 0.15
        posterior = np.bincount(inverse, weights=votes) / normalization
        near = np.bincount(inverse, weights=votes * immediate[unseen]) / normalization

        # Identify the strongest supporting background row to collapse overlapping pair evidence later.
        max_vote = np.zeros(len(tracks))
        np.maximum.at(max_vote, inverse, votes)
        strongest = votes == max_vote[inverse]
        best_row = np.full(len(tracks), len(self.retriever.lengths), dtype=np.int32)
        np.minimum.at(best_row, inverse[strongest], rows[local_row[unseen][strongest]])
        top = highest(np.arange(len(tracks)), posterior + 0.32 * near, 240)[0]
        return tracks[top], posterior[top].astype(np.float32), near[top].astype(np.float32), best_row[top]

    def window(self, rows, start, end):
        matrix = self.retriever.matrix
        widths = end - start + 1
        local_row = np.repeat(np.arange(len(rows), dtype=np.int32), widths)
        within = np.arange(widths.sum()) - np.repeat(np.cumsum(widths) - widths, widths)
        position = start[local_row] + within
        offset = matrix.indptr[rows[local_row]] + position - 1
        if np.array_equal(matrix.data[offset], position):
            return matrix.indices[offset], position, local_row

        # The stored position remains authoritative if a sparse operation reordered a row.
        selected = matrix[rows]
        local = np.repeat(np.arange(len(rows), dtype=np.int32), np.diff(selected.indptr))
        actual = selected.data
        keep = (actual >= start[local]) & (actual <= end[local])
        return selected.indices[keep], actual[keep], local[keep]

    def score(self, query, title_matches=None):
        empty = np.empty(0, np.int32), np.empty((0, len(self.feature_names)), np.float32)
        if len(query.seeds) < 2:
            return empty
        ordered = query.scenario != "title_random_25"
        _, unique = np.unique(query.seeds, return_index=True)
        seeds = query.seeds[np.sort(unique)] if ordered else np.sort(query.seeds[unique])
        if len(seeds) < 2:
            return empty

        found, norm = [], 0.0
        for first, second, gap, weight in self.pairs(seeds, ordered):
            result = self.pair_context(first, second, gap)
            if result is None:
                continue
            ids, votes, near, background = result
            keep = ~np.isin(ids, seeds)
            if keep.any():
                found.append((ids[keep], weight * votes[keep], weight * near[keep], background[keep]))
                norm += weight
        if not found:
            return empty

        ids, votes, near, contexts = map(np.concatenate, zip(*found, strict=True))
        # Two seed pairs supported by one playlist contribute only the stronger vote from that context.
        size = len(self.retriever.lengths)
        keys, inverse = np.unique(ids.astype(np.int64) * size + contexts, return_inverse=True)
        local, immediate = np.zeros(len(keys)), np.zeros(len(keys))
        np.maximum.at(local, inverse, votes)
        np.maximum.at(immediate, inverse, near)
        ids, track_index = np.unique((keys // size).astype(np.int32), return_inverse=True)
        summed = np.bincount(track_index, weights=local) / np.sqrt(norm)
        next_vote = np.bincount(track_index, weights=immediate) / np.sqrt(norm)
        strongest = np.zeros(len(ids))
        np.maximum.at(strongest, track_index, local)
        consensus = summed * np.log1p(np.bincount(track_index) - 1)
        background, background_index = np.unique(keys % size, return_inverse=True)
        title = self.title_weights(query.title, background, title_matches)
        title_vote = np.bincount(track_index, weights=local * title[background_index]) / np.sqrt(norm)
        return ids, np.column_stack((summed, strongest, next_vote, consensus, title_vote)).astype(np.float32)

    @staticmethod
    def proposals(track_ids, scores, limit=550):
        if not len(track_ids):
            return track_ids
        relative = scores / np.maximum(scores.max(axis=0), 1e-9)
        weights = np.array([1.0, 0.65, 0.95, 0.75, 0.7], dtype=np.float32)
        return highest(track_ids, relative @ weights + 0.40 * relative.max(axis=1), limit)[0]
