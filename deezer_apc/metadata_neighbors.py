"""Find playlist neighbors through the artists and albums of visible tracks."""

import numpy as np
from scipy.sparse import csr_matrix

from .boosted_retrieval import PatternKNN
from .retrieval import highest


class MetadataNeighbors(PatternKNN):
    feature_names = (
        "metadata_artist_neighbor_vote", "metadata_album_neighbor_vote",
        "metadata_joint_neighbor_vote", "metadata_title_neighbor_vote", "metadata_best_neighbor",
    )

    def __init__(self, retriever):
        super().__init__(retriever)
        matrix, catalog = retriever.matrix, retriever.catalog
        self.artists = self.category_postings(matrix, catalog.artist)
        self.albums = self.category_postings(matrix, catalog.album)

    @staticmethod
    def category_postings(matrix, category_codes):
        # Coalesce repeated categories within a playlist before building the inverse index.
        count_type = np.uint16 if np.diff(matrix.indptr).max(initial=0) <= 65535 else np.uint32
        codes = category_codes[matrix.indices]
        shape = (matrix.shape[0], int(category_codes.max(initial=0)) + 1)
        categories = csr_matrix((np.ones(len(codes), count_type), codes, matrix.indptr.copy()), shape=shape)
        categories.sum_duplicates()
        return categories.T.tocsr()

    @staticmethod
    def coverage(postings, seed_codes):
        count = postings.shape[1]
        matches = np.zeros(count, np.float32)
        groups, repeats = np.unique(seed_codes[seed_codes != 0], return_counts=True)
        starts, stops = postings.indptr[groups], postings.indptr[groups + 1]
        active = starts < stops
        starts, stops, repeats = starts[active], stops[active], repeats[active]
        if not len(starts):
            return matches
        weight = np.log1p(count / (stops - starts + 25)) ** 1.25 * np.sqrt(repeats)
        weight /= weight.sum()
        for lo, hi, score in zip(starts, stops, weight, strict=True):
            rows = postings.indices[lo:hi]
            occurrences = postings.data[lo:hi].astype(np.float32)
            density = 0.72 + 0.28 * occurrences / (occurrences + 2)
            matches[rows] += score * density
        return matches

    def score(self, query, title_matches=None):
        empty = (np.empty(0, np.int32), np.empty((0, len(self.feature_names)), np.float32))
        if not len(query.seeds):
            return empty

        retriever = self.retriever
        artist_coverage = self.coverage(self.artists, retriever.catalog.artist[query.seeds])
        album_coverage = self.coverage(self.albums, retriever.catalog.album[query.seeds])
        rows = np.flatnonzero((artist_coverage > 0) | (album_coverage > 0))
        if not len(rows):
            return empty

        length_weight = (retriever.lengths[rows] + 12) ** -0.42
        artist, album = artist_coverage[rows], album_coverage[rows]
        artist_vote = artist ** 2.25 * length_weight
        album_vote = album ** 2.05 * length_weight
        joint_vote = (0.58 * artist + 0.42 * album) ** 2.2 * length_weight
        title_vote = self.title_weights(query.title, rows, title_matches) * joint_vote
        modes = ((artist_vote, 360), (album_vote, 300), (joint_vote, 400), (title_vote, 160))
        selected = np.unique(np.concatenate([self.top_rows(votes, limit) for votes, limit in modes]))

        neighbors = retriever.matrix[rows[selected]]
        lengths = np.diff(neighbors.indptr)
        unseen = ~np.isin(neighbors.indices, query.seeds)
        ids, inverse = np.unique(neighbors.indices[unseen], return_inverse=True)
        contributions = [np.repeat(votes[selected], lengths)[unseen] for votes, _ in modes]
        sums = [np.bincount(inverse, weights=values) for values in contributions]
        strongest = np.zeros(len(ids), np.float32)
        np.maximum.at(strongest, inverse, np.maximum.reduce(contributions[:3]))
        scores = np.column_stack((*sums, strongest))
        discount = np.array([0.19, 0.12, 0.24, 0.12, 0.08])
        scores /= (retriever.frequency[ids, None] + 8) ** discount
        return ids, scores.astype(np.float32)

    @staticmethod
    def top_rows(scores, limit):
        rows = np.flatnonzero(scores > 0)
        return highest(rows, scores[rows], limit)[0]

    @staticmethod
    def proposals(track_ids, scores, limit=650):
        if not len(track_ids):
            return track_ids
        normalized = scores / np.maximum(scores.max(axis=0), 1e-9)
        weights = np.array([1.0, 0.88, 1.15, 0.88, 0.45], dtype=np.float32)
        combined = normalized @ weights + 0.45 * normalized.max(axis=1)
        return highest(track_ids, combined, limit)[0]
