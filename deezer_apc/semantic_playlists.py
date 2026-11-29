"""Retrieve background playlists by collaborative taste and prefix similarity."""

import time

import faiss
import numpy as np

from .retrieval import highest


class SemanticPlaylists:
    feature_names = (
        "semantic_playlist_vote", "semantic_playlist_prefix_vote", "semantic_playlist_title_vote",
        "semantic_playlist_strongest",
    )

    def __init__(self, retriever, include_prefix=True):
        self.retriever = retriever
        self.embedding = retriever.catalog.collaborative
        if self.embedding is None:
            raise ValueError("Semantic playlist neighbors require collaborative track embeddings.")
        self.track_weight = (retriever.frequency.astype(np.float32) + 12) ** -0.14
        self.dimensions = self.embedding.vectors.shape[1]
        self.playlists = retriever.matrix.shape[0]
        self.whole = np.empty((self.playlists, self.dimensions), dtype=np.float16)
        self.prefix = np.empty_like(self.whole) if include_prefix else None
        self.coherence = np.zeros((self.playlists, 2), dtype=np.float16)
        title_index = retriever.title_index
        self.title_codes = np.empty(self.playlists, dtype=np.int32)
        title_codes = np.arange(len(title_index.offsets) - 1, dtype=np.int32)
        self.title_codes[title_index.rows] = np.repeat(title_codes, np.diff(title_index.offsets))
        self.prepared = {}
        self.build_descriptors()
        self.index = self.build_index()

    def centroid(self, ids, weights):
        valid = ids >= 0
        addresses = ids.clip(min=0)
        weights = weights * self.track_weight[addresses] * valid
        mean = np.einsum("ijk,ij->ik", self.embedding.vectors[addresses], weights)
        mean /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
        length = np.linalg.norm(mean, axis=1)
        return mean / np.maximum(length[:, None], 1e-8), length

    def build_descriptors(self):
        started = time.monotonic()
        matrix = self.retriever.matrix
        positions = np.arange(48, dtype=np.int64)
        support = self.embedding.magnitude > 0
        for start in range(0, self.playlists, 1024):
            stop = min(start + 1024, self.playlists)
            whole = np.full((stop - start, 48), -1, dtype=np.int32)
            prefix = np.full((stop - start, 10), -1, dtype=np.int32) if self.prefix is not None else None
            for i, row in enumerate(range(start, stop)):
                lo, hi = matrix.indptr[row:row + 2]
                tracks = matrix.indices[lo:hi]
                known = tracks[support[tracks]]
                if len(known) > len(positions):
                    known = known[positions * len(known) // len(positions)]
                whole[i, :len(known)] = known
                if prefix is not None and len(tracks) > 10:
                    first = tracks[:10]
                    first = first[support[first]]
                    if len(first) >= 2:
                        prefix[i, :len(first)] = first
            self.whole[start:stop], self.coherence[start:stop, 0] = self.centroid(whole, 1.0)
            if prefix is not None:
                self.prefix[start:stop], self.coherence[start:stop, 1] = self.centroid(prefix, 1.0)
            if stop % 131072 == 0 or stop == self.playlists:
                print(f"Semantic playlist centroids: {stop:,}/{self.playlists:,}", flush=True)
        print(f"Semantic playlist descriptors built in {time.monotonic() - started:.1f}s", flush=True)

    def descriptors(self, labels):
        values = np.empty((len(labels), self.dimensions), dtype=np.float32)
        whole = labels < self.playlists
        values[whole] = self.whole[labels[whole]]
        if (~whole).any():
            values[~whole] = self.prefix[labels[~whole] - self.playlists]
        return values

    def build_index(self):
        faiss.omp_set_num_threads(self.retriever.threads)
        whole = np.flatnonzero(self.coherence[:, 0] > 0).astype(np.int32)
        prefix = np.flatnonzero(self.coherence[:, 1] > 0).astype(np.int32) + self.playlists
        labels = np.r_[whole, prefix]
        if not len(labels):
            raise ValueError("No background playlists contain usable collaborative embeddings.")
        if len(labels) < 30_000:
            index = faiss.IndexIDMap(faiss.IndexFlatIP(self.dimensions))
        else:
            cells = min(1024, max(64, int(np.sqrt(len(labels) / 1.5))))
            index = faiss.index_factory(self.dimensions, f"IVF{cells},SQ8", faiss.METRIC_INNER_PRODUCT)
            index.cp.niter = 12
            index.cp.seed = 2026
            rng = np.random.default_rng(2026)
            sample = rng.choice(labels, min(len(labels), cells * 45), replace=False)
            print(f"Training semantic playlist IVF on {len(sample):,} descriptors", flush=True)
            index.train(self.descriptors(sample))
            index.nprobe = min(cells, 18)
        for start in range(0, len(labels), 32_768):
            block = labels[start:start + 32_768]
            index.add_with_ids(self.descriptors(block), block.astype(np.int64))
        print(f"Semantic playlist index: {index.ntotal:,} descriptors from {self.playlists:,} background playlists", flush=True)
        return index

    def profile(self, query):
        seeds = query.seeds
        seeds = seeds[self.embedding.magnitude[seeds] > 0]
        if not len(seeds):
            return np.zeros(self.dimensions, dtype=np.float32)
        weights = self.track_weight[seeds].copy()
        if query.scenario != "title_random_25" and len(seeds) > 1:
            weights *= np.linspace(0.89, 1.11, len(seeds), dtype=np.float32)
        profile = np.einsum("ij,i->j", self.embedding.vectors[seeds], weights)
        return profile / max(float(np.linalg.norm(profile)), 1e-8)

    def prepare(self, queries):
        queries = tuple(queries)
        self.prepared = dict.fromkeys(query.id for query in queries)
        self.prepared.update(self.search(queries))

    def search(self, queries):
        requested = [(query.id, profile) for query in queries if (profile := self.profile(query)).any()]
        width = min(self.index.ntotal, 850)
        output = {}
        for start in range(0, len(requested), 128):
            keys, profiles = zip(*requested[start:start + 128], strict=True)
            profiles = np.asarray(profiles, dtype=np.float32)
            _, labels = self.index.search(profiles, width)
            for key, profile, ids in zip(keys, profiles, labels, strict=True):
                output[key] = (profile, ids[ids >= 0].astype(np.int32))
        return output

    def title_weights(self, rows, title_matches):
        values = np.zeros(len(rows), dtype=np.float32)
        if title_matches:
            codes = self.title_codes[rows]
            index = self.retriever.title_index
            for code, affinity in title_matches[:12]:
                if affinity < 0.45:
                    break
                size = index.offsets[code + 1] - index.offsets[code]
                values[codes == code] = affinity ** 2 / (size + 10) ** 0.18
        return values

    def score(self, query, title_matches=None):
        state = self.prepared.get(query.id)
        if query.id not in self.prepared and len(query.seeds):
            state = self.search([query]).get(query.id)
        if state is None:
            return np.empty(0, dtype=np.int32), np.empty((0, len(self.feature_names)), dtype=np.float32)
        profile, labels = state
        ordered = query.scenario != "title_random_25"
        if not ordered:
            labels = labels[labels < self.playlists]
        rows = np.unique(labels % self.playlists)
        coherence = self.coherence[rows].astype(np.float32)
        length_weight = (self.retriever.lengths[rows].astype(np.float32) + 12) ** -0.30
        full = np.einsum("ij,j->i", self.whole[rows].astype(np.float32), profile)
        full = np.maximum(full - 0.12, 0) ** 4 * np.sqrt(coherence[:, 0]) * length_weight
        prefix = np.zeros(len(rows), dtype=np.float32)
        if ordered and self.prefix is not None:
            prefix = np.einsum("ij,j->i", self.prefix[rows].astype(np.float32), profile)
            prefix = np.maximum(prefix - 0.12, 0) ** 4 * np.sqrt(coherence[:, 1]) * length_weight
        title = np.maximum(full, prefix) * self.title_weights(rows, title_matches)
        selected = np.unique(np.concatenate((self.eligible(full, 300), self.eligible(prefix, 205), self.eligible(title, 115))))
        return self.aggregate(query, rows[selected], full[selected], prefix[selected], title[selected])

    @staticmethod
    def eligible(scores, limit):
        ids = np.flatnonzero(scores > 0)
        return highest(ids, scores[ids], limit)[0]

    def aggregate(self, query, rows, full, prefix, title):
        neighbors = self.retriever.matrix[rows]
        lengths = np.diff(neighbors.indptr)
        counts = lengths.clip(max=220)
        starts = np.r_[0, counts.cumsum()[:-1]] if len(counts) else np.empty(0, dtype=np.int64)
        within = np.arange(counts.sum(), dtype=np.int64) - np.repeat(starts, counts)
        take = np.repeat(neighbors.indptr[:-1], counts) + within * np.repeat(lengths, counts) // np.repeat(counts, counts)
        tracks = neighbors.indices[take]
        usable = ~np.isin(tracks, query.seeds, kind="sort")
        ids, inverse = np.unique(tracks[usable], return_inverse=True)
        full_votes = np.repeat(full, counts)[usable]
        prefix_votes = np.repeat(prefix, counts)[usable]
        title_votes = np.repeat(title, counts)[usable]
        if query.scenario != "title_random_25":
            gap = neighbors.data[take][usable] - query.seed_count
            prefix_votes *= np.where(gap > 0, 1 + 1.5 / (1 + gap.clip(min=0) / 16), 0.40)
        best = np.zeros(len(ids), dtype=np.float32)
        np.maximum.at(best, inverse, np.maximum(full_votes, prefix_votes))
        scores = np.column_stack((np.bincount(inverse, weights=full_votes), np.bincount(inverse, weights=prefix_votes),
                                  np.bincount(inverse, weights=title_votes), best))
        scores /= (self.retriever.frequency[ids, None].astype(np.float32) + 8) ** np.array([0.26, 0.24, 0.18, 0.18])
        return ids, scores.astype(np.float32)

    @staticmethod
    def proposals(track_ids, values, limit=650):
        if not len(track_ids):
            return track_ids
        normalized = values / np.maximum(values.max(axis=0), 1e-9)
        combined = normalized @ np.array([1.0, 0.90, 0.60, 0.65], np.float32)
        return highest(track_ids, combined, limit)[0]

    @classmethod
    def features(cls, ids, track_ids, scores):
        values = np.zeros((len(ids), len(cls.feature_names)), dtype=np.float32)
        positions = np.searchsorted(track_ids, ids)
        found = positions < len(track_ids)
        found[found] = track_ids[positions[found]] == ids[found]
        values[found] = scores[positions[found]]
        return values
