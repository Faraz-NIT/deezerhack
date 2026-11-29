"""Playlist retrieval from ordered track patterns and joint title/seed evidence."""

import numpy as np

from .retrieval import highest


class PatternKNN:
    feature_names = ("pattern_neighbor_vote", "pattern_title_vote", "pattern_best_neighbor")

    def __init__(self, retriever):
        self.retriever = retriever
        title_index = retriever.title_index
        counts = np.diff(title_index.offsets)
        self.title_codes = np.empty(len(title_index.rows), dtype=np.int32)
        self.title_codes[title_index.rows] = np.repeat(np.arange(len(counts), dtype=np.int32), counts)

    def score(self, query, title_matches=None):
        """Return sorted unseen track IDs and three corresponding score channels."""
        empty = (np.empty(0, dtype=np.int32), np.empty((0, len(self.feature_names)), dtype=np.float32))
        if not len(query.seeds):
            return empty
        retriever = self.retriever
        postings, positions = zip(*(retriever.seed_postings(seed, 3000) for seed in query.seeds))
        sizes = [len(posting) for posting in postings]
        rows, inverse = np.unique(np.concatenate(postings), return_inverse=True)
        if not len(rows):
            return empty

        rarity = np.log1p(len(retriever.lengths) / (retriever.frequency[query.seeds] + 40))
        coverage = np.bincount(inverse, weights=np.repeat(rarity, sizes)) / rarity.sum()
        relative_len = (retriever.lengths[rows] + 16) ** -0.32
        ordered = query.scenario != "title_random_25"
        if ordered:
            # Pair agreement rewards a shared consecutive run even when it occurs later in a neighbor.
            seed_indices = np.arange(len(query.seeds), dtype=np.int32)
            aligned = np.zeros((len(rows), len(seed_indices)), dtype=np.int32)
            aligned[inverse, np.repeat(seed_indices, sizes)] = np.concatenate(positions)
            present = aligned > 0
            gap = np.diff(aligned, axis=1)
            pairs = present[:, 1:] & present[:, :-1] & (gap > 0) & (gap <= 3)
            adjacency = np.sum(pairs / np.maximum(gap, 1), axis=1) / max(len(seed_indices) - 1, 1)
            start_agreement = np.mean(present & (aligned == seed_indices + 1), axis=1)
            newest = np.max(np.where(present, seed_indices, -1), axis=1)
            anchor = aligned[np.arange(len(rows)), newest] + len(seed_indices) - newest - 1
            pattern = 1.0 + 2.6 * adjacency + 1.65 * start_agreement
        else:
            pattern = 1.0

        regular = coverage ** 1.55 * relative_len * pattern
        title = self.title_weights(query.title, rows, title_matches) * regular
        base_neighbors, _ = highest(np.arange(len(rows)), regular, 185)
        title_neighbors = np.flatnonzero(title)
        title_neighbors, _ = highest(title_neighbors, title[title_neighbors], 105)
        selected = np.union1d(base_neighbors, title_neighbors)

        neighbors = retriever.matrix[rows[selected]]
        sizes = np.diff(neighbors.indptr)
        unseen = ~np.isin(neighbors.indices, query.seeds)
        tracks, track_inverse = np.unique(neighbors.indices[unseen], return_inverse=True)
        if not len(tracks):
            return empty
        if ordered:
            displacement = neighbors.data[unseen] - np.repeat(anchor[selected], sizes)[unseen]
            position_weight = np.where(displacement > 0, 1 + 2.0 / (1 + np.abs(displacement) / 10), 0.30)
        else:
            position_weight = 1.0
        contributions = np.repeat(regular[selected], sizes)[unseen] * position_weight
        title_contributions = np.repeat(title[selected], sizes)[unseen] * position_weight
        vote = np.bincount(track_inverse, weights=contributions)
        title_vote = np.bincount(track_inverse, weights=title_contributions)
        strongest = np.zeros(len(tracks))
        np.maximum.at(strongest, track_inverse, contributions)
        counts = retriever.frequency[tracks] + 10
        scores = np.column_stack((vote / counts ** 0.21, title_vote / counts ** 0.18,
                                  strongest / counts ** 0.08)).astype(np.float32)
        return tracks, scores

    def title_weights(self, title, rows, matches):
        weights = np.zeros(len(rows), dtype=np.float32)
        if not title:
            return weights
        title_index = self.retriever.title_index
        if matches is None:
            exact = title_index.ids.get(title)
            matches = () if exact is None else ((exact, 1.65),)
        row_codes = self.title_codes[rows]
        for title_id, similarity in matches[:12]:
            if similarity < 0.52:
                break
            count = title_index.offsets[title_id + 1] - title_index.offsets[title_id]
            # A shared uncommon title carries more evidence than generic titles such as favourites.
            weights[row_codes == title_id] = min(similarity, 1.35) ** 2 / (count + 5) ** 0.16
        return weights

    @staticmethod
    def proposals(track_ids, scores, limit=420):
        if not len(track_ids):
            return track_ids
        combined = (scores / np.maximum(scores.max(axis=0), 1e-9)) @ np.array([1.0, 0.85, 0.65], dtype=np.float32)
        return highest(track_ids, combined, limit)[0]

    @classmethod
    def features(cls, ids, track_ids, scores):
        features = np.zeros((len(ids), len(cls.feature_names)), dtype=np.float32)
        positions = np.searchsorted(track_ids, ids)
        found = positions < len(track_ids)
        found[found] = track_ids[positions[found]] == ids[found]
        features[found] = scores[positions[found]]
        return features
