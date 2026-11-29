from dataclasses import dataclass

import faiss
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from .data import Embeddings, batches, paths
from .retrieval import make_faiss


FEATURE_NAMES = (
    "audio_late_centroid", "audio_late_max_seed", "audio_late_mean_seed",
    "audio_collaborative_fusion", "audio_collaborative_agreement",
    "audio_seed_coverage", "audio_track_covered",
)


class AudioProjection:
    def __init__(self, source_width, width):
        self.width = min(source_width, width)
        self.groups = []
        if source_width > width:
            rng = np.random.default_rng(2026)
            # Independent projections occupy disjoint coordinates to avoid cancelling each other.
            first = max(1, self.width // 2)
            for start, stop in [(0, first), (first, self.width)]:
                if start == stop:
                    continue
                buckets = rng.integers(start, stop, size=source_width)
                order = np.argsort(buckets, kind="stable")
                used, offsets = np.unique(buckets[order], return_index=True)
                signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), source_width)
                self.groups.append((order, used, offsets, signs))

    def transform(self, vectors):
        if not self.groups:
            return vectors
        result = np.zeros((len(vectors), self.width), dtype=np.float32)
        for order, used, offsets, signs in self.groups:
            result[:, used] += np.add.reduceat(vectors[:, order] * signs, offsets, axis=1)
        return result


def load_compact_audio(dataset, index, width=96):
    """Decode the delivered audio shards into a compact, catalog-aligned cosine representation."""
    if width < 1:
        raise ValueError("Audio projection width must be positive.")
    files = paths(dataset, "audio")
    if not files:
        return None
    field = "audio_embedding"
    scale_field = field + "_scale"
    projection = None
    source_width = None
    vectors = None
    scales = np.zeros(len(index), np.float32)
    magnitudes = np.zeros_like(scales)
    for batch in batches(files, ("song_id", field, scale_field), size=8192):
        if "song_id" not in batch.schema.names or field not in batch.schema.names:
            continue
        values = batch[field]
        if values.null_count == len(values):
            continue
        if pa.types.is_fixed_size_list(values.type):
            lengths = np.full(len(values), values.type.list_size, dtype=np.int64)
            starts = (values.offset + np.arange(len(values), dtype=np.int64)) * values.type.list_size
        elif pa.types.is_list(values.type) or pa.types.is_large_list(values.type):
            offsets = values.offsets.to_numpy()
            lengths = np.diff(offsets)
            starts = offsets[:-1]
        else:
            raise ValueError(f"Unsupported audio embedding type: {values.type}")
        ids = np.fromiter((index.get(song, -1) for song in batch["song_id"].to_pylist()), dtype=np.int32, count=len(batch))
        if scale_field in batch.schema.names:
            scale = np.asarray(batch[scale_field].to_numpy(zero_copy_only=False), dtype=np.float32)
        else:
            scale = np.ones(len(batch), dtype=np.float32)
        usable = values.is_valid().to_numpy(zero_copy_only=False) & (ids >= 0)
        usable &= (lengths > 0) & np.isfinite(scale) & (scale > 0)
        if not usable.any():
            continue
        if projection is None:
            source_width = int(lengths[usable][0])
            projection = AudioProjection(source_width, width)
            vectors = np.zeros((len(index), projection.width), dtype=np.float16)
        if np.any(lengths[usable] != source_width):
            raise ValueError("Inconsistent audio embedding dimensions across the input shards.")
        take = (starts[usable, None] + np.arange(source_width, dtype=np.int64)).ravel()
        values = pc.take(values.values, pa.array(take)).to_numpy(zero_copy_only=False)
        decoded = values.astype(np.float32).reshape(-1, source_width)
        magnitude = np.linalg.norm(decoded, axis=1) * scale[usable]
        projected = projection.transform(decoded)
        norm = np.linalg.norm(projected, axis=1)
        good = np.isfinite(magnitude) & (magnitude > 0) & np.isfinite(norm) & (norm > 0)
        keep = ids[usable][good]
        vectors[keep] = projected[good] / norm[good, None]
        scales[keep] = scale[usable][good]
        magnitudes[keep] = magnitude[good]
    if vectors is None or not np.any(magnitudes):
        return None
    print(f"Audio embeddings: {np.count_nonzero(magnitudes):,} tracks, {source_width} source dimensions, "
          f"{vectors.shape[1]} retrieval dimensions, float16 storage", flush=True)
    return Embeddings(vectors, scales, magnitudes)


def audio_index(embedding, threads):
    ids = np.flatnonzero(embedding.magnitude > 0)
    if len(ids) < 30_000:
        return make_faiss(embedding.vectors, threads, ids)
    faiss.omp_set_num_threads(threads)
    nlist = min(2048, int(np.sqrt(len(ids))))
    index = faiss.index_factory(embedding.vectors.shape[1], f"IVF{nlist},SQ8", faiss.METRIC_INNER_PRODUCT)
    index.cp.niter = 12
    training = np.random.default_rng(2026).choice(ids, min(len(ids), nlist * 40), replace=False)
    index.train(embedding.vectors[training].astype(np.float32, copy=False))
    for start in range(0, len(ids), 40_000):
        batch = ids[start:start + 40_000]
        index.add_with_ids(embedding.vectors[batch].astype(np.float32, copy=False), batch)
    index.nprobe = min(nlist, 20)
    return index


def seed_profile(embedding, queries):
    vectors = np.zeros((len(queries), embedding.vectors.shape[1]), dtype=np.float32)
    coverage = np.zeros(len(queries), dtype=np.float32)
    for row, query in enumerate(queries):
        seeds = query.seeds[embedding.magnitude[query.seeds] > 0]
        if len(seeds):
            profile = embedding.vectors[seeds].astype(np.float32, copy=False).sum(axis=0)
            vectors[row] = profile / max(float(np.linalg.norm(profile)), 1e-8)
            coverage[row] = len(seeds) / max(query.seed_count, len(query.seeds))
    return vectors, coverage


@dataclass
class PreparedAudio:
    audio_profiles: np.ndarray
    collaborative_profiles: np.ndarray
    audio_coverage: np.ndarray
    collaborative_coverage: np.ndarray
    neighbors: np.ndarray | None


class AudioEnsemble:
    feature_names = FEATURE_NAMES

    def __init__(self, catalog, threads, audio=None, retrieve_candidates=True):
        self.audio = audio if audio is not None else catalog.audio
        self.collaborative = catalog.collaborative
        if self.audio is None or not np.any(self.audio.magnitude) or self.collaborative is None:
            raise ValueError("Audio fusion requires usable audio and collaborative track embeddings.")
        self.threads = threads
        self.index = audio_index(self.audio, threads) if retrieve_candidates else None

    def prepare(self, queries):
        audio_profiles, audio_coverage = seed_profile(self.audio, queries)
        collaborative_profiles, collaborative_coverage = seed_profile(self.collaborative, queries)
        neighbors = None
        if self.index is not None:
            max_seeds = max((len(query.seeds) for query in queries), default=0)
            width = min(self.index.ntotal, 350 + max_seeds)
            neighbors = np.full((len(queries), width), -1, dtype=np.int32)
            active = np.flatnonzero(np.any(audio_profiles, axis=1))
            if len(active):
                faiss.omp_set_num_threads(self.threads)
                _, labels = self.index.search(audio_profiles[active], width)
                neighbors[active] = labels
        return PreparedAudio(audio_profiles, collaborative_profiles, audio_coverage, collaborative_coverage, neighbors)

    def scores(self, row, prepared, ids, audio_vectors):
        audio = np.einsum("ij,j->i", audio_vectors, prepared.audio_profiles[row])
        collaborative_vectors = self.collaborative.vectors[ids].astype(np.float32, copy=False)
        collaborative = np.einsum("ij,j->i", collaborative_vectors, prepared.collaborative_profiles[row])
        audio_weight = (self.audio.magnitude[ids] > 0) * np.float32(0.35 * prepared.audio_coverage[row])
        collaborative_weight = ((self.collaborative.magnitude[ids] > 0)
                                * np.float32(0.65 * prepared.collaborative_coverage[row]))
        total_weight = audio_weight + collaborative_weight
        fusion = (audio_weight * audio + collaborative_weight * collaborative) / np.maximum(total_weight, 1e-8)
        agreement = np.where((audio_weight > 0) & (collaborative_weight > 0), np.minimum(audio, collaborative), 0)
        return audio, fusion, agreement

    def candidates(self, query, row, prepared):
        empty = np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        if prepared.neighbors is None or not prepared.audio_coverage[row]:
            return empty
        ids = prepared.neighbors[row]
        ids = ids[(ids >= 0) & ~np.isin(ids, query.seeds)]
        vectors = self.audio.vectors[ids].astype(np.float32, copy=False)
        _, scores, _ = self.scores(row, prepared, ids, vectors)
        positive = scores > 0
        ids, scores = ids[positive], scores[positive]
        order = np.lexsort((ids, -scores))[:350]
        return ids[order], scores[order]

    def features(self, query, row, prepared, candidate_ids):
        ids = candidate_ids
        features = np.zeros((len(ids), len(self.feature_names)), dtype=np.float32)
        if not len(query.seeds):
            return features
        vectors = self.audio.vectors[ids].astype(np.float32, copy=False)
        features[:, 0], features[:, 3], features[:, 4] = self.scores(row, prepared, ids, vectors)
        seeds = query.seeds[self.audio.magnitude[query.seeds] > 0]
        if len(seeds):
            seed_vectors = self.audio.vectors[seeds].astype(np.float32, copy=False)
            affinities = np.einsum("ij,kj->ik", vectors, seed_vectors)
            features[:, 1] = affinities.max(axis=1)
            features[:, 2] = affinities.mean(axis=1)
        features[:, 5] = prepared.audio_coverage[row]
        features[:, 6] = self.audio.magnitude[ids] > 0
        return features
