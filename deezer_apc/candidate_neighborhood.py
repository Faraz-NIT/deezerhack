"""Compare observed seeds with the background playlists containing a candidate."""

from collections import OrderedDict
from threading import Lock

import numpy as np


FEATURE_NAMES = (
    "candidate_neighborhood_support",
    "candidate_neighborhood_peer_coherence",
    "candidate_neighborhood_context_agreement",
    "candidate_neighborhood_track_affinity",
    "candidate_neighborhood_profile_mean",
    "candidate_neighborhood_profile_top2",
    "candidate_neighborhood_joint_top2",
    "candidate_neighborhood_seed_match",
    "candidate_neighborhood_endpoint_top2",
)


def unit(vector):
    return vector / max(float(np.linalg.norm(vector)), 1e-8)


def top_two(scores, present):
    best = np.where(present, scores, -np.inf)
    width = min(2, best.shape[1])
    best = np.partition(best, best.shape[1] - width, axis=1)[:, -width:]
    keep = np.isfinite(best)
    return np.where(keep, best, 0).sum(axis=1) / keep.sum(axis=1).clip(min=1)


class CandidateNeighborhood:
    """Encode bounded, leave-candidate-out playlist contexts on demand.

    Share the exact background CSR and its transpose from the caller. Each
    cached entry contains at most ``max_playlists`` half-precision centroids.
    Apply this to a fixed reranking shortlist to bound work per query.
    """

    feature_names = FEATURE_NAMES

    def __init__(self, retriever, *, max_playlists=12, max_tracks=24, batch_size=48, cache_size=16_384):
        if min(max_playlists, max_tracks, batch_size) < 1 or cache_size < 0:
            raise ValueError("Candidate neighborhood requires positive sampling limits and a nonnegative cache size.")
        self.matrix = retriever.matrix
        self.transpose = retriever.transposed
        self.embedding = retriever.catalog.collaborative
        if self.embedding is None:
            raise ValueError("Candidate neighborhood requires collaborative track embeddings.")
        self.dimensions = self.embedding.vectors.shape[1]
        self.max_playlists = max_playlists
        self.max_tracks = max_tracks
        self.batch_size = batch_size
        self.cache_size = cache_size
        self.cache = OrderedDict()
        self.cache_lock = Lock()
        self.empty = (np.empty((0, self.dimensions), dtype=np.float16),
                      np.empty(0, dtype=np.float16), np.zeros(4, dtype=np.float32))

    def encode(self, ids):
        """Sample background rows, then form one vector per candidate and playlist."""
        starts, ends = self.transpose.indptr[ids], self.transpose.indptr[ids + 1]
        degree = ends - starts
        counts = degree.clip(max=self.max_playlists)
        if not counts.any():
            return [self.empty] * len(ids)

        # Bin midpoints spread the sample across shards without picking from the full postings.
        columns = np.arange(counts.max(), dtype=np.int64)
        owners, within = np.nonzero(columns < counts[:, None])
        postings = starts[owners] + (2 * within + 1) * degree[owners] // (2 * counts[owners])
        playlists = self.transpose.indices[postings]
        row_starts, row_ends = self.matrix.indptr[playlists], self.matrix.indptr[playlists + 1]
        lengths = row_ends - row_starts
        widths = lengths.clip(max=self.max_tracks)
        positions = np.arange(widths.max(), dtype=np.int64)
        inside = positions < widths[:, None]
        columns = np.minimum(positions, widths[:, None] - 1)
        columns = (2 * columns + 1) * lengths[:, None] // (2 * widths[:, None])
        peers = self.matrix.indices[row_starts[:, None] + columns]
        available = inside & (peers != ids[owners, None]) & (self.embedding.magnitude[peers] > 0)
        vectors = self.embedding.vectors[peers]
        sums = np.einsum("ijk,ij->ik", vectors, available, dtype=np.float32)
        peers_count = available.sum(axis=1)
        norm = np.linalg.norm(sums, axis=1)
        present = (peers_count > 0) & (norm > 1e-8)
        centroids = sums / norm[:, None].clip(min=1e-8)
        # The mean of distinct peer-pair cosines can be read from the squared sum norm.
        coherence = (norm ** 2 - peers_count) / (peers_count * (peers_count - 1)).clip(min=1)
        coherence = np.where(peers_count > 1, coherence.clip(-1, 1), 0)

        profiles = []
        bounds = np.r_[0, counts.cumsum()]
        for track, lo, hi in zip(ids, bounds[:-1], bounds[1:], strict=True):
            keep = present[lo:hi]
            if not keep.any():
                profiles.append(self.empty)
                continue
            centers = centroids[lo:hi][keep]
            size = len(centers)
            mean = centers.mean(axis=0)
            agreement = (size * np.dot(mean, mean) - 1) / (size - 1) if size > 1 else 0
            alignment = np.zeros(size, dtype=np.float32)
            if self.embedding.magnitude[track] > 0:
                alignment = centers @ self.embedding.vectors[track]
            stats = np.asarray([size, coherence[lo:hi][keep].mean(), np.clip(agreement, -1, 1),
                                alignment.mean().clip(-1, 1)], dtype=np.float32)
            profiles.append((centers.astype(np.float16), alignment.astype(np.float16), stats))
        return profiles

    def cached(self, ids):
        keys = ids.tolist()
        with self.cache_lock:
            profiles = [self.cache.get(track) for track in keys]
            for track, profile in zip(keys, profiles, strict=True):
                if profile is not None:
                    self.cache.move_to_end(track)

        missing = [i for i, profile in enumerate(profiles) if profile is None]
        if missing:
            unique, inverse = np.unique(ids[missing], return_inverse=True)
            encoded = self.encode(unique)
            for row, source in zip(missing, inverse, strict=True):
                profiles[row] = encoded[source]
            if self.cache_size:
                with self.cache_lock:
                    for track, profile in zip(unique.tolist(), encoded, strict=True):
                        self.cache[track] = profile
                        self.cache.move_to_end(track)
                    while len(self.cache) > self.cache_size:
                        self.cache.popitem(last=False)
        return profiles

    def features(self, query, ids):
        """Return feature rows in the supplied candidate order using only observed tracks."""
        ids = np.asarray(ids)
        output = np.zeros((len(ids), len(FEATURE_NAMES)), dtype=np.float32)
        if not len(ids):
            return output

        ordered = query.scenario != "title_random_25"
        seeds, first = np.unique(query.seeds, return_index=True)
        if ordered:
            seeds = seeds[np.argsort(first)]
        known = self.embedding.magnitude[seeds] > 0
        seed_vectors = self.embedding.vectors[seeds[known]]
        profile = unit(seed_vectors.sum(axis=0))
        count = min(6, len(seed_vectors))
        anchors = seed_vectors[np.arange(count) * len(seed_vectors) // count] if count else seed_vectors
        endpoint = None
        supported_end = known[-3:]
        if ordered and supported_end.any():
            weights = np.arange(1, len(supported_end) + 1, dtype=np.float32)[supported_end]
            endpoint = unit(weights @ seed_vectors[-len(weights):])

        for lo in range(0, len(ids), self.batch_size):
            tracks = ids[lo:lo + self.batch_size]
            profiles = self.cached(tracks)
            values = output[lo:lo + len(tracks)]
            values[:, :4] = np.asarray([stats for _, _, stats in profiles])
            if not len(seed_vectors):
                continue

            width = int(values[:, 0].max())
            if not width:
                continue
            centers = np.zeros((len(tracks), width, self.dimensions), dtype=np.float32)
            track_affinity = np.zeros((len(tracks), width), dtype=np.float32)
            for row, (descriptors, alignment, _) in enumerate(profiles):
                centers[row, :len(descriptors)] = descriptors
                track_affinity[row, :len(alignment)] = alignment
            present = np.arange(width) < values[:, 0, None]
            profile_affinity = np.einsum("ijk,k->ij", centers, profile).clip(-1, 1)
            values[:, 4] = profile_affinity.sum(axis=1) / values[:, 0].clip(min=1)
            values[:, 5] = top_two(profile_affinity, present)
            joint = np.minimum(profile_affinity, track_affinity)
            values[:, 6] = top_two(joint, present) * (self.embedding.magnitude[tracks] > 0)
            matches = centers @ anchors.T
            strongest = np.where(present[..., None], matches, -np.inf).max(axis=1)
            values[:, 7] = np.where(np.isfinite(strongest), strongest.clip(-1, 1), 0).mean(axis=1)
            if endpoint is not None:
                values[:, 8] = top_two(np.einsum("ijk,k->ij", centers, endpoint).clip(-1, 1), present)
        return output
