"""Retrieve tracks from curated and diversity-matched training playlists."""

from collections.abc import Mapping
from functools import lru_cache

import numpy as np

from .boosted_retrieval import PatternKNN
from .data import canonical_title
from .retrieval import highest, spaced_sample


class QualityNeighbors(PatternKNN):
    feature_names = (
        "quality_seed_vote", "quality_title_vote", "quality_diversity_vote",
        "quality_curated_vote", "quality_best_neighbor",
    )

    def __init__(self, retriever, attributes):
        self.retriever = retriever
        names = ("favorites", "artists", "albums", "tracks")
        arrays = tuple(attributes[name] for name in names) if isinstance(attributes, Mapping) else tuple(attributes)
        if len(arrays) != len(names) or any(np.shape(values) != (len(retriever.lengths),) for values in arrays):
            raise ValueError("Playlist attributes must align with rows of the retrieval graph.")
        favorites, artists, albums, tracks = (np.asarray(values, dtype=np.float32) for values in arrays)
        favorites = np.nan_to_num(favorites, nan=0.0, posinf=1000, neginf=0.0)
        self.engagement = np.log1p(np.clip(favorites, 0, 1000)) / np.float32(np.log(55))
        length = np.where(np.isfinite(tracks) & (tracks > 0), tracks, retriever.lengths).astype(np.float32)
        self.artist_diversity = self.diversity(artists, length)
        self.album_diversity = self.diversity(albums, length)
        self.length_weight = (retriever.lengths + 12).astype(np.float32) ** -0.35
        self.quality_postings = lru_cache(maxsize=512)(self.quality_postings)

    @staticmethod
    def diversity(counts, length):
        known = np.isfinite(counts) & (counts > 0) & (length > 1)
        # A small prior keeps low-count or partially missing metadata neutral.
        return np.clip(np.divide(counts + 2, length + 3, where=known,
                                 out=np.full(len(counts), 0.65, dtype=np.float32)), 0, 1)

    def representative(self, rows, ordinary, curated):
        if len(rows) <= ordinary + curated:
            return rows
        scores = self.engagement[rows] * self.length_weight[rows]
        active = scores > 0
        leading = highest(rows[active], scores[active], curated)[0]
        return np.union1d(spaced_sample(rows, ordinary), leading)

    def quality_postings(self, seed):
        transpose = self.retriever.transposed
        start, end = transpose.indptr[seed:seed + 2]
        rows = transpose.indices[start:end]
        return self.representative(rows, 3800, 1500)

    def seed_matches(self, seeds):
        seeds = np.unique(seeds)
        postings = [self.quality_postings(int(seed)) for seed in seeds]
        sizes = np.fromiter(map(len, postings), np.int32, count=len(postings))
        if not sizes.any():
            return np.empty(0, np.int32), np.empty(0, np.float32)
        weights = np.log1p(len(self.retriever.lengths) / (self.retriever.frequency[seeds] + 30))
        weights[sizes == 0] = 0
        weights /= weights.sum()
        rows, inverse = np.unique(np.concatenate(postings), return_inverse=True)
        coverage = np.bincount(inverse, weights=np.repeat(weights, sizes))
        return rows, coverage.astype(np.float32)

    def titles(self, title, title_matches):
        index = self.retriever.title_index
        exact = index.ids.get(title)
        matches = {idx: similarity for idx, similarity in title_matches or () if similarity >= 0.45}
        if exact is not None:
            matches[exact] = 1.65
        for alias in index.canonical_matches(title, canonical_title(title))[:8]:
            matches[alias] = max(matches.get(alias, 0), 1.18)

        collected_rows, weights = [], []
        ordered = sorted(matches.items(), key=lambda pair: (-pair[1], pair[0]))[:16]
        for title_id, similarity in ordered:
            postings = index.postings(title_id)
            ordinary, curated = (650, 200) if similarity > 1 else (115, 40)
            rows = self.representative(postings, ordinary, curated)
            if len(rows):
                # The score is per supporting playlist, with a discount for generic titles.
                vote = similarity ** 4.65 / (len(postings) + 10) ** 0.37
                collected_rows.append(rows)
                weights.append(np.full(len(rows), vote, dtype=np.float32))
        if not collected_rows:
            return np.empty(0, np.int32), np.empty(0, np.float32)
        return np.concatenate(collected_rows), np.concatenate(weights)

    @staticmethod
    def diversity_fit(codes, background):
        codes = codes[codes > 0]
        if len(codes) < 2:
            return 0.60 + 0.40 * background
        unique = len(np.unique(codes))
        target = (unique - 1) / (len(codes) - 1)
        trust = min(1.0, (len(codes) - 1) / 6)
        return 1.0 - 0.55 * trust * np.abs(background - target)

    def score(self, query, title_matches=None):
        seed_rows, coverage = self.seed_matches(query.seeds)
        title_rows, votes = self.titles(query.title, title_matches) if query.title else (seed_rows[:0], coverage[:0])
        rows = np.union1d(seed_rows, title_rows)
        if not len(rows):
            return rows, np.empty((0, len(self.feature_names)), np.float32)

        overlap, title = np.zeros(len(rows), np.float32), np.zeros(len(rows), np.float32)
        overlap[np.searchsorted(rows, seed_rows)] = coverage
        title[np.searchsorted(rows, title_rows)] = votes
        engagement = self.engagement[rows]
        length = self.length_weight[rows]
        catalog = self.retriever.catalog
        artist_fit = self.diversity_fit(catalog.artist[query.seeds], self.artist_diversity[rows])
        album_fit = self.diversity_fit(catalog.album[query.seeds], self.album_diversity[rows])
        fit = 0.65 * artist_fit + 0.35 * album_fit

        seed_vote = overlap ** 2.2 * length * (0.90 + 0.65 * engagement)
        title_gate = 0.22 + 0.78 * overlap ** 1.5 if len(seed_rows) else 1.0
        title_vote = title * title_gate * length * (0.75 + 1.05 * engagement)
        diverse_vote = (seed_vote + title_vote) * fit ** 2.3
        curated_vote = (overlap ** 2.0 + title * title_gate) * length * engagement ** 1.7
        modes = ((seed_vote, 320), (title_vote, 230), (diverse_vote, 310), (curated_vote, 220))
        keep = np.unique(np.concatenate([self.top_rows(weights, limit) for weights, limit in modes]))
        return self.collect(rows[keep], query.seeds, [weights[keep] for weights, _ in modes])

    @staticmethod
    def top_rows(weights, limit):
        rows = np.flatnonzero(weights > 0)
        return highest(rows, weights[rows], limit)[0]

    def collect(self, rows, seeds, weights):
        graph = self.retriever.matrix[rows]
        lengths = np.diff(graph.indptr)
        valid = ~np.isin(graph.indices, seeds)
        ids, inverse = np.unique(graph.indices[valid], return_inverse=True)
        contributions = [np.repeat(votes, lengths)[valid] for votes in weights]
        sums = [np.bincount(inverse, weights=values) for values in contributions]
        strongest = np.zeros(len(ids), np.float32)
        np.maximum.at(strongest, inverse, np.maximum.reduce(contributions))
        output = np.column_stack((*sums, strongest))
        discount = np.array([0.20, 0.13, 0.19, 0.16, 0.08])
        output /= (self.retriever.frequency[ids, None] + 8) ** discount
        return ids, output.astype(np.float32)

    @staticmethod
    def proposals(track_ids, scores, limit=650):
        if not len(track_ids):
            return track_ids
        scaled = scores / np.maximum(scores.max(axis=0), 1e-9)
        weights = np.array([1.0, 1.1, 0.85, 0.75, 0.45], dtype=np.float32)
        return highest(track_ids, scaled @ weights + 0.45 * scaled.max(axis=1), limit)[0]
