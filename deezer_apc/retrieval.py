from collections import defaultdict
from functools import lru_cache

import faiss
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sparse_dot_topn import sp_matmul_topn

from .data import canonical_title
from .latent import LatentPlaylists


FEATURES = (
    "cooccurrence", "strongest_cooccurrence", "playlist_knn", "title_score", "artist_source", "album_source",
    "seed_embedding_source", "centroid_embedding_source", "popularity_source", "fusion", "train_frequency",
    "catalog_popularity", "same_artist_count", "same_album_count", "seed_count", "known_seed_count", "has_title",
    "collaborative_mean", "collaborative_max", "collaborative_centroid", "collaborative_scale",
    "collaborative_magnitude", "audio_mean", "audio_max", "audio_centroid", "audio_scale", "audio_magnitude",
)
SEQUENCE_FEATURES = ("sequence_neighbors", "track_transitions")
TITLE_FEATURES = ("canonical_title_matches", "title_artist_matches")
RP3_BETA_FEATURES = ("rp3beta",)
LATENT_FEATURES = ("seed_factor_retrieval", "title_factor_retrieval", "seed_factor_score", "title_factor_score")
TRANSFORMER_FEATURES = ("fm_transformer_retrieval", "fm_transformer_similarity")
RP3_ALPHA = 0.8
RP3_BETA = 0.45
RP3_POSTINGS_LIMIT = 1700
RP3_MODEL_NEIGHBORS = 260


def highest(ids, scores, limit):
    if len(ids) > limit:
        keep = np.argpartition(scores, -limit)[-limit:]
        ids, scores = ids[keep], scores[keep]
    order = np.lexsort((ids, -scores))
    return ids[order], scores[order]


def grouped_sum(ids, scores, limit):
    ids, inverse = np.unique(ids, return_inverse=True)
    total = np.bincount(inverse, weights=scores).astype(np.float32)
    return highest(ids, total, limit)


def source_dict(ids, scores):
    return dict(zip(ids.tolist(), scores.tolist()))


def spaced_sample(values, limit):
    if len(values) <= limit:
        return values
    return values[np.arange(limit, dtype=np.int64) * len(values) // limit]


def seed_postings(transposed, seed, limit):
    lo, hi = transposed.indptr[seed:seed + 2]
    sample = slice(lo, hi)
    if hi - lo > limit:
        sample = lo + np.arange(limit, dtype=np.int64) * (hi - lo) // limit
    return transposed.indices[sample], transposed.data[sample]


class RP3Beta:
    def __init__(self, lengths, frequency):
        self.frequency = frequency
        self.playlist_weight = lengths.astype(np.float32) ** -RP3_ALPHA
        self.track_weight = np.maximum(frequency, 1).astype(np.float32) ** -RP3_BETA

    def scores(self, seed, playlists, row_lengths, ids, inverse):
        weights = np.repeat(self.playlist_weight[playlists], row_lengths)
        score = np.bincount(inverse, weights=weights).astype(np.float32)
        degree = self.frequency[seed]
        coverage_factor = (degree / len(playlists)) / degree ** RP3_ALPHA
        score *= self.track_weight[ids] * coverage_factor
        return score


def centroids(vectors, queries):
    results = np.zeros((len(queries), vectors.shape[1]), dtype=np.float32)
    for i, query in enumerate(queries):
        if len(query.seeds):
            results[i] = vectors[query.seeds].sum(axis=0)
    faiss.normalize_L2(results)
    return results


class TitleIndex:
    def __init__(self, titles, preprocess=False):
        self.ids = {title: i for i, title in enumerate(dict.fromkeys(title for title in titles if title))}
        codes = np.asarray([self.ids.get(title, len(self.ids)) for title in titles], dtype=np.int32)
        self.rows = np.argsort(codes, kind="stable").astype(np.int32)
        self.offsets = np.r_[0, np.bincount(codes, minlength=len(self.ids) + 1).cumsum()]
        self.cleaned = defaultdict(list)
        if preprocess:
            for title, index in self.ids.items():
                self.cleaned[canonical_title(title)].append(index)
        self.models = []
        for options in (
            {"analyzer": "char_wb", "ngram_range": (2, 5), "max_features": 120_000},
            {"token_pattern": r"(?u)\b\w+\b", "ngram_range": (1, 2), "max_features": 100_000},
        ):
            if not self.ids:
                break
            vectorizer = TfidfVectorizer(dtype=np.float32, lowercase=False, sublinear_tf=True, **options)
            try:
                corpus = vectorizer.fit_transform(self.ids).T.tocsr()
            except ValueError as error:
                if "empty vocabulary" not in str(error):
                    raise
                continue
            self.models.append((vectorizer, corpus))

    def matches(self, titles, threads):
        unique = list(dict.fromkeys(title for title in titles if title))
        results = {title: {} for title in unique}
        for vectorizer, corpus in self.models:
            for start in range(0, len(unique), 256):
                block = unique[start:start + 256]
                scores = sp_matmul_topn(vectorizer.transform(block), corpus, top_n=28, threshold=0.13,
                                        sort=True, n_threads=threads)
                for i, title in enumerate(block):
                    lo, hi = scores.indptr[i:i + 2]
                    found = results[title]
                    for idx, value in zip(scores.indices[lo:hi], scores.data[lo:hi]):
                        found[idx] = max(found.get(idx, 0.0), float(value))
        for title, found in results.items():
            exact = self.ids.get(title)
            if exact is not None:
                found[exact] = 1.65
            results[title] = sorted(found.items(), key=lambda match: (-match[1], match[0]))[:24]
        return results

    def postings(self, title_id):
        lo, hi = self.offsets[title_id:title_id + 2]
        return self.rows[lo:hi]

    def canonical_matches(self, title, key):
        aliases = self.cleaned.get(key, ())
        original = self.ids.get(title)
        variants = (index for index in aliases if index != original)
        return sorted(variants, key=lambda i: self.offsets[i] - self.offsets[i + 1])[:14]


def make_faiss(vectors, threads, ids=None):
    faiss.omp_set_num_threads(threads)
    if ids is None:
        ids = np.arange(len(vectors))
    dimensions = vectors.shape[1]
    flat = faiss.IndexFlatIP(dimensions)
    if len(ids) < 30_000:
        index = faiss.IndexIDMap(flat)
    else:
        nlist = min(2048, max(128, int(np.sqrt(len(ids)))))
        index = faiss.IndexIVFFlat(flat, dimensions, nlist, faiss.METRIC_INNER_PRODUCT)
        train = np.random.default_rng(2026).choice(ids, min(len(ids), nlist * 55), replace=False)
        index.cp.niter = 15
        index.train(vectors[train].astype(np.float32, copy=False))
        index.nprobe = min(24, nlist)
    for chunk in np.array_split(ids, max(1, len(ids) // 40_000)):
        index.add_with_ids(vectors[chunk].astype(np.float32, copy=False), chunk)
    return index


class Retriever:
    def __init__(self, catalog, matrix, titles, threads, budget, sequence=False, factors=0,
                 factor_iterations=6, seed=2026, preprocess=False, rp3beta=False, transformer=None):
        self.catalog = catalog
        self.matrix = matrix
        self.transposed = matrix.T.tocsr()
        self.frequency = np.diff(self.transposed.indptr)
        self.lengths = np.diff(matrix.indptr)
        self.budget = budget
        self.sequence = sequence
        self.preprocess = preprocess
        self.rp3beta = rp3beta
        self.feature_names = FEATURES + SEQUENCE_FEATURES if sequence else FEATURES
        if rp3beta:
            self.feature_names += RP3_BETA_FEATURES
            self.walk_model = RP3Beta(self.lengths, self.frequency)
        if preprocess:
            self.feature_names += TITLE_FEATURES
        self.popular = np.lexsort((np.arange(len(catalog.ids)), -catalog.popularity, -self.frequency)).astype(np.int32)
        self.pop_score = (np.log1p(self.frequency) + 0.15 * np.log1p(catalog.popularity)).astype(np.float32)
        self.artist_groups = self.group_tracks(catalog.artist)
        self.album_groups = self.group_tracks(catalog.album)
        print("Building title and collaborative embedding indexes", flush=True)
        self.title_index = TitleIndex(titles, preprocess)
        self.artist_names = defaultdict(list)
        for artist, name in catalog.artist_names.items():
            if len(name) >= 3:
                self.artist_names[name].append(artist)
        self.ann = None
        if catalog.collaborative is not None:
            self.ann = make_faiss(catalog.collaborative.vectors, threads, np.flatnonzero(catalog.collaborative.magnitude))
        self.latent = None
        if factors:
            self.latent = LatentPlaylists(matrix, self.frequency, threads, factors, factor_iterations, seed)
            print("Building the weighted matrix factorization index", flush=True)
            self.latent_ann = make_faiss(self.latent.model.item_factors, threads)
            self.feature_names += LATENT_FEATURES
        self.transformer = transformer
        if transformer is not None:
            self.feature_names += TRANSFORMER_FEATURES if transformer.index is not None else TRANSFORMER_FEATURES[-1:]
        self.threads = threads
        self.cooccurrence = lru_cache(maxsize=32_768)(self.cooccurrence)

    def group_tracks(self, codes):
        order = self.popular[np.argsort(codes[self.popular], kind="stable")]
        offsets = np.r_[0, np.bincount(codes).cumsum()]
        return order, offsets

    def seed_postings(self, seed, limit):
        return seed_postings(self.transposed, seed, limit)

    def cooccurrence(self, seed):
        playlists, positions = self.seed_postings(seed, RP3_POSTINGS_LIMIT)
        if not len(playlists):
            empty = (np.empty(0, np.int32), np.empty(0, np.float32))
            return empty, empty, empty, empty
        related = self.matrix[playlists]
        tracks = related.indices
        if self.sequence or self.rp3beta:
            ids, inverse, counts = np.unique(tracks, return_inverse=True, return_counts=True)
        else:
            ids, counts = np.unique(tracks, return_counts=True)
        mask = ids != seed
        # Shrink very rare pairs and discount popular destinations.
        scale = self.frequency[seed] / len(playlists)
        prior = (counts / (counts + 1.5)) * scale
        prior /= (self.frequency[seed] + 3) ** 0.48 * (self.frequency[ids] + 3) ** 0.42
        regular = highest(ids[mask], (counts * prior)[mask].astype(np.float32), 320)
        walk = None
        if self.rp3beta:
            # Estimate the two remaining hops after selecting a visible seed, correcting for capped postings.
            walk_score = self.walk_model.scores(seed, playlists, np.diff(related.indptr), ids, inverse)
            walk = highest(ids[mask], walk_score[mask], RP3_MODEL_NEIGHBORS)
        if not self.sequence:
            return regular, None, None, walk
        gaps = related.data - np.repeat(positions, np.diff(related.indptr))
        distance = np.abs(gaps)
        decay = np.where(distance <= 36, 1 / (1 + distance / 4) ** 0.85, 0)
        local = np.bincount(inverse, weights=decay)
        follow = np.bincount(inverse, weights=decay * (gaps > 0))
        symmetric = highest(ids[mask], (local * prior)[mask].astype(np.float32), 220)
        forward = highest(ids[mask], (follow * prior)[mask].astype(np.float32), 220)
        return regular, forward, symmetric, walk

    def playlists_to_tracks(self, rows, weights, limit):
        local = self.matrix[rows]
        weighted = np.repeat(weights, np.diff(local.indptr))
        ids, scores = grouped_sum(local.indices, weighted, limit)
        # A mild popularity correction preserves common tracks when the evidence is strong.
        scores /= (self.frequency[ids] + 10) ** 0.12
        return highest(ids, scores, limit)

    def playlist_source(self, seeds):
        postings = [self.seed_postings(seed, 3600) for seed in seeds]
        row_parts, pos_parts = zip(*postings)
        row_ids = np.concatenate(row_parts)
        weights = np.repeat((1.0 + np.log1p(self.frequency[seeds])) ** -0.6, [len(part) for part in row_parts])
        rows, inverse = np.unique(row_ids, return_inverse=True)
        scores = np.bincount(inverse, weights=weights)
        overlap = np.bincount(inverse)
        scores = (scores * np.sqrt(overlap)) / (self.lengths[rows] + 7) ** 0.5
        neighbors, regular = highest(rows, scores, 115)
        return self.playlists_to_tracks(neighbors, regular, 390), (rows, inverse, weights, overlap, pos_parts)

    def sequence_source(self, evidence, seed_count):
        rows, inverse, weights, overlap, pos_parts = evidence
        if not len(rows):
            return {}
        seed_positions = np.repeat(np.arange(1, len(pos_parts) + 1), [len(part) for part in pos_parts])
        offset = np.concatenate(pos_parts) - seed_positions
        agreement = np.bincount(inverse, weights=weights / (1 + np.abs(offset) / 5))
        anchor = np.bincount(inverse, weights=np.clip(offset, -seed_count, 30)) / overlap
        similarity = agreement * overlap ** 0.8 / (self.lengths[rows] + 7) ** 0.45
        selected, score = highest(np.arange(len(rows)), similarity, 170)
        neighbor = self.matrix[rows[selected]]
        sizes = np.diff(neighbor.indptr)
        relative = neighbor.data - np.repeat(np.maximum(1, seed_count + anchor[selected]), sizes)
        position_weight = np.where(relative > 0, 1.0 + 2.4 / (1 + np.abs(relative) / 8), 0.42)
        weight = np.repeat(score, sizes) * position_weight
        weight /= (self.frequency[neighbor.indices] + 6) ** 0.15
        return source_dict(*grouped_sum(neighbor.indices, weight, 450))

    def title_source(self, matches):
        rows, weights = [], []
        for index, score in matches:
            postings = self.title_index.postings(index)
            sample = spaced_sample(postings, 450 if score > 1 else 38)
            rows.append(sample)
            weights.append(np.full(len(sample), score ** 3 / (len(sample) + 5) ** 0.40, dtype=np.float32))
        if not rows:
            return {}
        rows, weights = np.concatenate(rows), np.concatenate(weights)
        weights /= (self.lengths[rows] + 4) ** 0.45
        return source_dict(*self.playlists_to_tracks(rows, weights, 550))

    def preprocessed_title_sources(self, title):
        key = canonical_title(title)
        aliases = self.title_index.canonical_matches(title, key)
        canonical = self.title_source((entry, 0.9) for entry in aliases)
        order, offsets = self.artist_groups
        artist_ids = self.artist_names.get(title) or self.artist_names.get(key, ())
        tracks = {}
        for artist in artist_ids[:8]:
            lo, hi = offsets[artist:artist + 2]
            for rank, track in enumerate(order[lo:min(hi, lo + 100)]):
                tracks[int(track)] = (1 + rank / 8) ** -0.8
        return canonical, tracks

    def metadata_source(self, seeds, codes, groups, per_group):
        code, counts = np.unique(codes[seeds], return_counts=True)
        order, offsets = groups
        result = {}
        for key, count in zip(code, counts):
            if key == 0:
                continue
            lo, hi = offsets[key:key + 2]
            for rank, track in enumerate(order[lo:min(hi, lo + per_group)]):
                result[int(track)] = float(count / (1 + rank / 6) ** 0.75)
        return result

    def prepare(self, queries):
        faiss.omp_set_num_threads(self.threads)
        matches = self.title_index.matches((query.title for query in queries), min(self.threads, 4))
        seed_neighbors, average_neighbors = {}, None
        if self.ann is not None:
            embeddings = self.catalog.collaborative
            seeds = np.unique(np.concatenate([query.seeds for query in queries]))
            seeds = seeds[embeddings.magnitude[seeds] > 0]
            for start in range(0, len(seeds), 2048):
                chunk = seeds[start:start + 2048]
                scores, ids = self.ann.search(embeddings.vectors[chunk], 81)
                for seed, neighbors, similarities in zip(chunk, ids, scores):
                    seed_neighbors[int(seed)] = (neighbors.astype(np.int32), similarities)
            averages = centroids(embeddings.vectors, queries)
            scores, ids = self.ann.search(averages, 300)
            empty = ~averages.any(axis=1)
            ids[empty] = -1
            average_neighbors = ids.astype(np.int32), scores
        latent_sources = []
        if self.latent is not None:
            for profiles, count in ((self.latent.seed_profiles(queries), 550),
                                    (self.latent.title_profiles(queries, self.title_index, matches), 340)):
                scores, ids = self.latent_ann.search(profiles, count)
                ids[~profiles.any(axis=1)] = -1
                track_ids = self.latent.track_ids[np.maximum(ids, 0)]
                track_ids[ids < 0] = -1
                latent_sources.append((profiles, track_ids, scores))
        transformer_source = self.transformer.prepare(queries, 550) if self.transformer is not None else None
        return matches, seed_neighbors, average_neighbors, latent_sources, transformer_source

    def candidate_features(self, query, prepared, query_row, extra_ids=None):
        matches, seed_neighbors, average_neighbors, latent_sources, transformer_source = prepared
        transformer_candidates = transformer_source is not None and transformer_source[1] is not None
        seeds = query.seeds
        sources = [{} for _ in range(9)]
        sequence_sources = [{}, {}] if self.sequence else []
        walk_scores = {}
        if len(seeds):
            summed, best = sources[:2]
            prefix = query.scenario != "title_random_25"
            for row, seed in enumerate(seeds):
                (ids, scores), forward, local, walk = self.cooccurrence(int(seed))
                for track, score in zip(ids.tolist(), scores.tolist()):
                    summed[track] = summed.get(track, 0.0) + score
                    best[track] = max(best.get(track, 0.0), score)
                if self.sequence:
                    ids, scores = forward if prefix else local
                    recency = 0.5 + (row + 1) / len(seeds) if prefix else 1.0
                    for track, score in zip(ids.tolist(), scores.tolist()):
                        if score > 0:
                            transitions = sequence_sources[1]
                            transitions[track] = transitions.get(track, 0.0) + recency * score
                if self.rp3beta:
                    ids, scores = walk
                    for track, score in zip(ids.tolist(), scores.tolist()):
                        walk_scores[track] = walk_scores.get(track, 0.0) + score
            playlist_scores, evidence = self.playlist_source(seeds)
            sources[2] = source_dict(*playlist_scores)
            if self.sequence and prefix:
                sequence_sources[0] = self.sequence_source(evidence, query.seed_count)
            sources[4] = self.metadata_source(seeds, self.catalog.artist, self.artist_groups, 40)
            sources[5] = self.metadata_source(seeds, self.catalog.album, self.album_groups, 30)
            for seed in seeds:
                neighbors = seed_neighbors.get(int(seed))
                if neighbors is None:
                    continue
                ids, scores = neighbors
                for track, score in zip(ids.tolist(), scores.tolist()):
                    if track >= 0 and score > 0:
                        sources[6][track] = max(sources[6].get(track, 0.0), score)
            if average_neighbors is not None:
                ids, scores = (values[query_row] for values in average_neighbors)
                valid = (ids >= 0) & (scores > 0)
                sources[7] = source_dict(ids[valid], scores[valid])
        if query.title:
            sources[3] = self.title_source(matches.get(query.title, []))
        pool = self.popular[:260 + len(seeds)]
        sources[8] = source_dict(pool, self.pop_score[pool] + 0.001)

        excluded = set(seeds.tolist())
        sources.extend(sequence_sources)
        if self.rp3beta:
            sources.append(walk_scores)
        if self.preprocess:
            sources.extend(self.preprocessed_title_sources(query.title) if query.title else ({}, {}))
        for _, ids, scores in latent_sources:
            tracks, values = ids[query_row], scores[query_row]
            valid = (tracks >= 0) & (values > 0)
            sources.append(source_dict(tracks[valid], values[valid]))
        if transformer_candidates:
            _, neighbors, similarity = transformer_source
            tracks, values = neighbors[query_row], similarity[query_row]
            valid = (tracks >= 0) & (values > 0)
            sources.append(source_dict(tracks[valid], values[valid]))
        source_ids = [np.fromiter(source, dtype=np.int32) for source in sources]
        union = np.unique(np.concatenate(source_ids))
        raw = np.zeros((len(union), len(sources)), dtype=np.float32)
        for i, (source, numbers) in enumerate(zip(sources, source_ids)):
            raw[np.searchsorted(union, numbers), i] = np.fromiter(source.values(), dtype=np.float32)
        unseen = ~np.isin(union, list(excluded))
        ids, raw = union[unseen], raw[unseen]
        if len(ids) < 50:
            raise ValueError(f"Fewer than 50 distinct unseen catalog tracks for {query.id}")
        weights = np.asarray((3.0, 1.8, 3.1, 0.75, 0.9, 1.0, 1.0, 1.2, 0.24), dtype=np.float32)
        if len(seeds) == 0:
            weights[3], weights[8] = 5.5, 0.75
        elif len(seeds) == 1:
            weights[3], weights[7] = 1.65, 1.6
        if self.sequence:
            weights = np.r_[weights, np.float32(1.20), np.float32(1.40)]
        if self.rp3beta:
            weights = np.r_[weights, np.float32(1.15)]
        if self.preprocess:
            title_weights = (2.50, 2.15) if not len(seeds) else (0.45, 0.55)
            weights = np.r_[weights, np.asarray(title_weights, dtype=np.float32)]
        if self.latent is not None:
            title_weight = 2.75 if not len(seeds) else 0.6
            weights = np.r_[weights, np.float32(2.25), np.float32(title_weight)]
        if transformer_candidates:
            weights = np.r_[weights, np.float32(1.10 if len(seeds) >= 5 else 0.55)]
        fusion = (raw / np.maximum(raw.max(axis=0), 1e-9)) @ weights
        original_ids, original_raw, original_fusion = ids, raw, fusion
        if len(ids) > self.budget:
            keep = np.argpartition(fusion, -self.budget)[-self.budget:]
            keep = keep[np.argsort(ids[keep])]
            ids, raw, fusion = ids[keep], raw[keep], fusion[keep]
        base_count = len(ids)
        if extra_ids is not None:
            novel = np.setdiff1d(np.setdiff1d(extra_ids, query.seeds), ids)
            positions = np.searchsorted(original_ids, novel)
            known = positions < len(original_ids)
            known[known] = original_ids[positions[known]] == novel[known]
            extra_raw = np.zeros((len(novel), raw.shape[1]), dtype=np.float32)
            extra_fusion = np.zeros(len(novel), dtype=np.float32)
            extra_raw[known] = original_raw[positions[known]]
            extra_fusion[known] = original_fusion[positions[known]]
            ids = np.concatenate((ids, novel))
            raw = np.concatenate((raw, extra_raw))
            fusion = np.concatenate((fusion, extra_fusion))

        factor_features = np.empty((len(ids), 0), np.float32)
        if self.latent is not None:
            profiles = np.stack([profile[query_row] for profile, _, _ in latent_sources])
            factor_features = self.latent.scores(ids, profiles)
        extra_sources = raw[:, 9:]
        transformer_features = np.empty((len(ids), 0), dtype=np.float32)
        if transformer_source is not None:
            profile = transformer_source[0][query_row]
            similarity = self.transformer.similarity(ids, profile) if profile.any() else np.zeros(len(ids), dtype=np.float32)
            transformer_features = similarity[:, None]
            if transformer_candidates:
                transformer_features = np.column_stack((extra_sources[:, -1], similarity))
                extra_sources = extra_sources[:, :-1]
        features = np.column_stack((raw[:, :9], fusion, np.log1p(self.frequency[ids]),
                                    np.log1p(self.catalog.popularity[ids]),
                                    self.shared(ids, seeds, self.catalog.artist),
                                    self.shared(ids, seeds, self.catalog.album),
                                    np.full(len(ids), query.seed_count), np.full(len(ids), len(seeds)),
                                    np.full(len(ids), bool(query.title)),
                                    self.embedding_features(self.catalog.collaborative, ids, seeds),
                                    self.embedding_features(self.catalog.audio, ids, seeds), extra_sources, factor_features,
                                    transformer_features)).astype(np.float32)
        if extra_ids is not None:
            return ids, features, fusion, base_count
        return ids, features, fusion

    @staticmethod
    def shared(ids, seeds, codes):
        values = codes[ids, None]
        return ((values != 0) & (values == codes[seeds])).sum(axis=1)

    @staticmethod
    def embedding_features(embedding, ids, seeds):
        if embedding is None:
            return np.zeros((len(ids), 5), np.float32)
        known = seeds[embedding.magnitude[seeds] > 0]
        result = np.zeros((len(ids), 5), np.float32)
        if len(known):
            candidate = embedding.vectors[ids]
            visible = embedding.vectors[known]
            similar = candidate @ visible.T
            center = visible.sum(axis=0)
            result[:, 0] = similar.mean(axis=1)
            result[:, 1] = similar.max(axis=1)
            result[:, 2] = candidate @ (center / max(np.linalg.norm(center), 1e-8))
        result[:, 3] = np.log1p(embedding.scale[ids])
        result[:, 4] = np.log1p(embedding.magnitude[ids])
        return result
