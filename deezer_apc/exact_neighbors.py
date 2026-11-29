"""Retrieve similar playlists from complete training-track posting lists."""

import numpy as np

from .boosted_retrieval import PatternKNN
from .retrieval import highest, spaced_sample


class ExactNeighbors(PatternKNN):
    feature_names = (
        "exact_overlap_vote", "exact_title_overlap_vote", "exact_positional_vote",
        "exact_prefix_vote", "exact_containment_vote", "exact_best_match",
    )

    def score(self, query, title_matches=None):
        seeds = query.seeds
        if not len(seeds):
            return self.title_only(query.title, title_matches, seeds)

        retriever = self.retriever
        transposed = retriever.transposed
        postings, positions = zip(*(self.postings(transposed, seed) for seed in seeds))
        sizes = [len(part) for part in postings]
        rows, inverse = np.unique(np.concatenate(postings), return_inverse=True)
        if not len(rows):
            return self.title_only(query.title, title_matches, seeds)

        ordered = query.scenario != "title_random_25"
        rarity = np.log1p(len(retriever.lengths) / (retriever.frequency[seeds] + 30))
        rarity /= rarity.sum()
        weights = np.repeat(rarity, sizes)
        coverage = np.bincount(inverse, weights=weights)
        hits = np.bincount(inverse)
        length_weight = (retriever.lengths[rows] + 12) ** -0.27
        overlap = coverage ** 2.35 * length_weight
        title = self.title_weights(query.title, rows, title_matches) * coverage ** 1.55 * length_weight
        neighbors = [highest(np.arange(len(rows)), overlap, 720)[0], self.positive_top(title, 240)]
        if ordered and len(seeds) == query.seed_count:
            track_positions = np.repeat(np.arange(1, len(seeds) + 1), sizes)
            matching = np.concatenate(positions) == track_positions
            prefix = np.bincount(inverse, weights=weights * matching)
            prefix = prefix ** 2.6 * (0.5 + 0.5 * coverage) * length_weight
            neighbors.append(self.positive_top(prefix, 220))
        else:
            prefix = np.zeros(len(rows), dtype=np.float32)
        selected = np.unique(np.concatenate(neighbors))

        if ordered:
            offset_strength, anchor = self.alignment(rows[selected], postings, positions, rarity)
            positional = offset_strength ** 2.5 * length_weight[selected]
        else:
            positional = np.zeros(len(selected), dtype=np.float32)
            anchor = np.zeros(len(selected), dtype=np.float32)
        containment = np.zeros(len(selected), dtype=np.float32)
        if len(seeds) > 1:
            near = np.maximum(0, (hits[selected] - 0.60 * len(seeds)) / (0.40 * len(seeds)))
            containment = near ** 2 * coverage[selected] * length_weight[selected]

        votes = (overlap[selected], title[selected], positional, prefix[selected], containment)
        return self.aggregate(rows[selected], seeds, votes, ordered, anchor, query.seed_count)

    @staticmethod
    def postings(transposed, seed):
        lo, hi = transposed.indptr[seed:seed + 2]
        return transposed.indices[lo:hi], transposed.data[lo:hi]

    @staticmethod
    def positive_top(scores, limit):
        ids = np.flatnonzero(scores > 0)
        return highest(ids, scores[ids], limit)[0]

    def title_only(self, title, matches, seeds):
        index = self.retriever.title_index
        if matches is None:
            exact = index.ids.get(title)
            matches = () if exact is None else ((exact, 1.65),)
        row_parts, weight_parts = [], []
        for title_id, similarity in matches[:16]:
            if similarity < 0.45:
                break
            row_ids = index.postings(title_id)
            picked = spaced_sample(row_ids, 1200 if similarity > 1 else 240)
            if not len(picked):
                continue
            score = similarity ** 5 * len(row_ids) / (len(picked) * (len(row_ids) + 8) ** 0.76)
            row_parts.append(picked)
            weight_parts.append(np.full(len(picked), score))
        if not row_parts:
            return np.empty(0, np.int32), np.empty((0, len(self.feature_names)), np.float32)
        rows = np.concatenate(row_parts)
        scores = np.concatenate(weight_parts) / (self.retriever.lengths[rows] + 12) ** 0.65
        zeros = np.zeros(len(rows), np.float32)
        return self.aggregate(rows, seeds, (zeros, scores, zeros, zeros, zeros), False, zeros, 0)

    @staticmethod
    def alignment(rows, postings, positions, rarity):
        # Keep only the selected neighbors in the dense positional representation.
        offsets = np.empty((len(rows), len(postings)), dtype=np.int32)
        present = np.zeros_like(offsets, dtype=bool)
        for i, (track_rows, track_positions) in enumerate(zip(postings, positions, strict=True)):
            take = np.searchsorted(track_rows, rows)
            found = take < len(track_rows)
            found[found] = track_rows[take[found]] == rows[found]
            present[:, i] = found
            offsets[:, i] = 0
            offsets[found, i] = track_positions[take[found]] - (i + 1)

        agreement = (offsets[:, :, None] == offsets[:, None, :]) & present[:, None, :]
        strengths = np.einsum("ijk,k->ij", agreement, rarity, optimize=False)
        strengths *= present
        last = len(postings) - 1 - np.argmax(strengths[:, ::-1], axis=1)
        at = np.arange(len(rows)), last
        return strengths[at], offsets[at] + len(postings)

    def aggregate(self, rows, seeds, votes, ordered, anchor, seed_count):
        retriever = self.retriever
        neighbors = retriever.matrix[rows]
        lengths = np.diff(neighbors.indptr)
        unseen = ~np.isin(neighbors.indices, seeds)
        tracks, inverse = np.unique(neighbors.indices[unseen], return_inverse=True)
        weighted = [np.repeat(values, lengths)[unseen] for values in votes]
        if ordered:
            positions = neighbors.data[unseen]
            gap = positions - np.repeat(anchor, lengths)[unseen]
            decay = 1 + np.abs(gap) / 10
            weighted[2] *= np.where(gap > 0, 1 + 2 / decay, 0.40 / decay)
            prefix_gap = positions - seed_count
            weighted[3] *= np.where(prefix_gap > 0, 1 + 1.5 / (1 + np.abs(prefix_gap) / 12), 0.15)

        strongest = np.zeros(len(tracks))
        np.maximum.at(strongest, inverse, np.maximum.reduce(weighted))
        sums = [np.bincount(inverse, weights=value) for value in weighted]
        scores = np.column_stack((*sums, strongest))
        discount = np.array([0.23, 0.12, 0.18, 0.10, 0.12, 0.10])
        scores /= (retriever.frequency[tracks, None] + 8) ** discount
        return tracks, scores.astype(np.float32)

    @staticmethod
    def proposals(track_ids, scores, limit=700):
        if not len(track_ids):
            return track_ids
        normalized = scores / np.maximum(scores.max(axis=0), 1e-9)
        weights = np.array([1.0, 0.85, 1.0, 0.80, 0.65, 0.65], np.float32)
        combined = normalized @ weights + 0.60 * normalized.max(axis=1)
        return highest(track_ids, combined, limit)[0]
