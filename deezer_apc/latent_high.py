"""Length-weighted EASE retrieval with a fold-in score for long-tail seeds."""

import numpy as np
from scipy.linalg.lapack import spotrf, spotri
from threadpoolctl import threadpool_limits

from .retrieval import highest


class LatentRetrieval:
    feature_names = ("ease_seed_sum", "ease_strongest_seed", "ease_tail_fold_in")

    def __init__(self, retriever, max_tracks=8192, threads=None, regularization=0.55):
        if max_tracks < 1 or regularization <= 0:
            raise ValueError("EASE needs a positive track limit and regularization strength.")
        self.retriever = retriever
        self.track_ids = np.sort(retriever.popular[:max_tracks])
        self.track_ids = self.track_ids[retriever.frequency[self.track_ids] > 0]
        if not len(self.track_ids):
            raise ValueError("EASE needs at least one track with playlist interactions.")
        self.lookup = np.full(retriever.matrix.shape[1], -1, dtype=np.int32)
        self.lookup[self.track_ids] = np.arange(len(self.track_ids), dtype=np.int32)
        self.playlist_weight = np.asarray((retriever.lengths + 10) ** -0.30, dtype=np.float32)
        frequency = retriever.frequency[self.track_ids]
        self.item_weight = np.asarray((frequency / np.median(frequency)) ** -0.20, dtype=np.float32)
        self.coefficients, self.ridge = self.fit(regularization, threads or retriever.threads)

    def fit(self, regularization, threads):
        size = len(self.track_ids)
        feedback = self.retriever.matrix[:, self.track_ids].astype(np.float32, copy=False)
        feedback.data[:] = self.item_weight[feedback.indices]
        feedback.data *= np.repeat(np.sqrt(self.playlist_weight), np.diff(feedback.indptr))
        transposed = feedback.T.tocsr()
        gram = np.empty((size, size), dtype=np.float32, order="F")
        print(f"Accumulating EASE correlations for {size:,} tracks from {feedback.nnz:,} interactions", flush=True)
        for start in range(0, size, 256):
            end = min(size, start + 256)
            gram[start:end] = (transposed[start:end] @ feedback).toarray()
        del feedback, transposed

        indices = np.arange(size)
        ridge = float(np.median(gram.diagonal()) * regularization)
        gram[indices, indices] += ridge
        print(f"Solving EASE at ridge {ridge:.2f}", flush=True)
        with threadpool_limits(limits=max(1, threads), user_api="blas"):
            cholesky, info = spotrf(gram, lower=0, clean=0, overwrite_a=1)
            if info != 0:
                raise ValueError(f"EASE correlation factorization failed, LAPACK info={info}.")
            inverse, info = spotri(cholesky, lower=0, overwrite_c=1)
            if info != 0:
                raise ValueError(f"EASE precision solve failed, LAPACK info={info}.")

        # Only the upper triangle from LAPACK is valid. Copy it in blocks
        # to recover the symmetric inverse and preserve working memory.
        coefficients = np.empty((size, size), dtype=np.float16)
        diagonal = inverse.diagonal().copy()
        for start in range(0, size, 256):
            end = min(size, start + 256)
            upper = indices >= indices[start:end, None]
            symmetric = np.where(upper, inverse[start:end], inverse[:, start:end].T)
            coefficients[start:end] = -symmetric / diagonal
        coefficients[indices, indices] = 0
        return coefficients, ridge

    def fold_in(self, seeds, weights):
        cross = np.zeros(len(self.track_ids), dtype=np.float32)
        for seed, weight in zip(seeds, weights, strict=True):
            playlists, _ = self.retriever.seed_postings(int(seed), 1400)
            if not len(playlists):
                continue
            neighbors = self.retriever.matrix[playlists]
            rows = self.lookup[neighbors.indices]
            known = rows >= 0
            counts = np.bincount(rows[known], weights=np.repeat(self.playlist_weight[playlists],
                                                                np.diff(neighbors.indptr))[known],
                                 minlength=len(self.track_ids))
            regularized_support = self.playlist_weight[playlists].sum() + self.ridge
            cross += (weight / regularized_support) * counts * self.item_weight

        # The inverse removes correlations explained by the strongest head
        # tracks before these out-of-model seed votes reach the ranker.
        positive = np.flatnonzero(cross > 0)
        if not len(positive):
            return cross
        anchors, anchor_weights = highest(positive, cross[positive], 48)
        residual = cross - (self.coefficients[anchors].astype(np.float32) * anchor_weights[:, None]).sum(axis=0)
        return residual / self.item_weight

    def score(self, query, title_matches=None):
        if not len(query.seeds):
            return np.empty(0, dtype=np.int32), np.empty((0, len(self.feature_names)), dtype=np.float32)
        codes = self.lookup[query.seeds]
        known = codes >= 0
        if query.scenario == "title_random_25":
            recency = np.ones(len(codes), dtype=np.float32)
        else:
            recency = np.linspace(0.80, 1.20, len(codes), dtype=np.float32) if len(codes) > 1 else np.ones(1, np.float32)
        values = np.zeros((len(self.track_ids), len(self.feature_names)), dtype=np.float32)
        if known.any():
            rows = codes[known]
            votes = self.coefficients[rows].astype(np.float32) * (recency[known] * self.item_weight[rows])[:, None]
            values[:, 0] = votes.sum(axis=0) / self.item_weight
            values[:, 1] = votes.max(axis=0) / self.item_weight
        if (~known).any():
            values[:, 2] = self.fold_in(query.seeds[~known], recency[~known])
        values[codes[known]] = 0
        return self.track_ids, values

    @staticmethod
    def proposals(track_ids, scores, limit=400):
        if not len(track_ids):
            return track_ids
        positive = np.maximum(scores, 0.0)
        maxima = np.maximum(positive.max(axis=0), 1e-8)
        merged = (positive / maxima * np.array([1.0, 0.45, 0.75], dtype=np.float32)).sum(axis=1)
        keep = merged > 0
        return highest(track_ids[keep], merged[keep], limit)[0]

    @classmethod
    def features(cls, ids, track_ids, scores):
        features = np.zeros((len(ids), len(cls.feature_names)), dtype=np.float32)
        positions = np.searchsorted(track_ids, ids)
        found = positions < len(track_ids)
        found[found] = track_ids[positions[found]] == ids[found]
        features[found] = scores[positions[found]]
        return features
