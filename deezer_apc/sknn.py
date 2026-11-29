"""Session KNN votes over the existing playlist candidate shortlist."""

import numpy as np

from .retrieval import highest


class SessionKNN:
    feature_names = ("sknn_overlap_vote", "sknn_forward_vote")

    def __init__(self, retriever):
        self.retriever = retriever

    def features(self, query, ids):
        result = np.zeros((len(ids), len(self.feature_names)), dtype=np.float32)
        if not len(query.seeds):
            return result

        retriever = self.retriever
        postings, positions = zip(*(retriever.seed_postings(seed, 3600) for seed in query.seeds))
        rows, inverse = np.unique(np.concatenate(postings), return_inverse=True)
        if not len(rows):
            return result

        ordered = query.scenario != "title_random_25"
        counts = [len(posting) for posting in postings]
        rarity = (1 + np.log1p(retriever.frequency[query.seeds])) ** -0.45
        if ordered and len(rarity) > 1:
            rarity *= np.linspace(0.60, 1.0, len(rarity))
        overlap = np.bincount(inverse, weights=np.repeat(rarity, counts))
        similarity = overlap / np.sqrt(retriever.lengths[rows] + 5)
        selected, scores = highest(np.arange(len(rows)), similarity, 200)
        neighbors = retriever.matrix[rows[selected]]
        lengths = np.diff(neighbors.indptr)
        votes = np.repeat(scores ** 1.3, lengths)
        tracks, track_indices = np.unique(neighbors.indices, return_inverse=True)
        track_rows = np.searchsorted(tracks, ids)
        present = track_rows < len(tracks)
        present[present] = tracks[track_rows[present]] == ids[present]
        popularity = (retriever.frequency[ids[present]] + 10) ** 0.18
        result[present, 0] = np.bincount(track_indices, weights=votes)[track_rows[present]] / popularity

        if ordered:
            # Anchor each neighbor on its occurrence of the last shared seed in the query.
            seed_order = np.repeat(np.arange(len(query.seeds)), counts)
            latest = np.zeros(len(rows), dtype=np.int32)
            np.maximum.at(latest, inverse, seed_order)
            anchors = np.zeros(len(rows), dtype=np.float32)
            is_latest = seed_order == latest[inverse]
            anchors[inverse[is_latest]] = np.concatenate(positions)[is_latest]
            gap = neighbors.data - np.repeat(anchors[selected], lengths)
            position_weight = np.where(gap > 0, 1.0 + 1.8 / (1 + np.abs(gap) / 8), 0.45)
            forward = np.bincount(track_indices, weights=votes * position_weight)
            result[present, 1] = forward[track_rows[present]] / popularity

        return result
