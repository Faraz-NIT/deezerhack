"""Add seed-to-candidate audio scores to a fixed ranking cache."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch

from .audio_ensemble import load_compact_audio
from .augment_hard import FIELDS, link_or_copy, load_split, unique_candidates
from .data import batches, load_catalog, load_training, paths
from .fm_transformer import track_codes
from .highscore import additional_training


FEATURE_NAMES = (
    "audio_rerank_centroid", "audio_rerank_mean_seed", "audio_rerank_max_seed", "audio_rerank_last_seed",
    "audio_rerank_seed_coverage", "audio_rerank_track_coverage", "audio_rerank_collaborative_agreement",
    "audio_rerank_minus_collaborative",
)


def collaborative_support(dataset, catalog):
    """Reproduce the checkpoint's collaborative validity without storing its dense vectors."""
    embedding = "collaborative_embedding"
    scale_field = embedding + "_scale"
    supported = np.zeros(len(catalog.ids), dtype=bool)
    for batch in batches(paths(dataset, "tracks"), ("song_id", embedding, scale_field), size=8192):
        if embedding not in batch.schema.names:
            continue
        vectors = batch[embedding]
        ids = np.fromiter((catalog.index.get(song, -1) for song in batch["song_id"].to_pylist()),
                          dtype=np.int32, count=len(batch))
        if pa.types.is_fixed_size_list(vectors.type):
            lengths = np.full(len(vectors), vectors.type.list_size, dtype=np.int64)
            starts = (vectors.offset + np.arange(len(vectors), dtype=np.int64)) * vectors.type.list_size
        else:
            offsets = vectors.offsets.to_numpy()
            lengths, starts = np.diff(offsets), offsets[:-1]
        if scale_field in batch.schema.names:
            scale = np.asarray(batch[scale_field].to_numpy(zero_copy_only=False), dtype=np.float32)
        else:
            scale = np.ones(len(vectors), dtype=np.float32)
        keep = (ids >= 0) & vectors.is_valid().to_numpy(zero_copy_only=False)
        keep &= (lengths > 0) & np.isfinite(scale) & (scale > 0)
        if not keep.any():
            continue
        width = int(lengths[keep][0])
        if np.any(lengths[keep] != width):
            raise ValueError("Inconsistent collaborative embedding dimensions.")
        lanes = (starts[keep, None] + np.arange(width, dtype=np.int64)).ravel()
        decoded = pc.take(vectors.values, pa.array(lanes)).to_numpy(zero_copy_only=False)
        values = decoded.astype(np.float32).reshape(-1, width)
        values *= scale[keep, None]
        magnitude = np.linalg.norm(values, axis=1)
        supported[ids[keep]] = np.isfinite(magnitude) & (magnitude > 0)
    if not supported.any():
        raise ValueError("The track metadata has no usable collaborative vectors.")
    return supported


def checkpoint_support(path, catalog, collaborative):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["catalog_size"] != len(catalog.ids) or saved["audio"]:
        raise ValueError("The cache needs its original collaborative-only FM checkpoint and dataset.")
    support = collaborative | (track_codes(catalog.artist, saved["artists"].numpy()) > 0)
    support |= track_codes(catalog.album, saved["albums"].numpy()) > 0
    return SimpleNamespace(supported=support), saved["report"]


def rebuild_queries(args, metadata):
    catalog = load_catalog(args.dataset, audio=False, collaborative_embeddings=False)
    matrix, titles, training, validation, _ = load_training(args.dataset, catalog, 5000, 1000, 2026, ordered=True)
    if len(training) != 5000 or len(validation) != 1000 or metadata.get("original_training_groups", 5000) != 5000:
        raise ValueError("The original 5,000/1,000 ranking and validation split could not be reproduced.")
    support = collaborative_support(args.dataset, catalog)
    extension = int(metadata.get("extra_rank_playlists", 0))
    if extension:
        original, original_report = checkpoint_support(args.reference_checkpoint, catalog, support)
        expanded, expanded_report = checkpoint_support(args.transformer_checkpoint, catalog, support)
        _, _, additional = additional_training(extension)(matrix, titles, original, original_report,
                                                           expanded, expanded_report)
        if len(additional) != extension:
            raise ValueError("The rank-cache extension could not be reproduced.")
        training.extend(additional)
    return catalog, support, {"validation": validation, "train": training}


class AudioReranker:
    feature_names = FEATURE_NAMES

    def __init__(self, dataset, catalog, track_ids=None, width=96, support=None):
        if not 1 <= width <= 120:
            raise ValueError("Use 1–120 audio projection dimensions to keep the track table compact.")
        if support is None:
            support = (catalog.collaborative.magnitude > 0 if catalog.collaborative is not None
                       else collaborative_support(dataset, catalog))
        self.support = support
        if track_ids is None:
            track_ids = np.arange(len(catalog.ids), dtype=np.int32)
            index = catalog.index
        else:
            track_ids = np.unique(track_ids)
            index = {catalog.ids[track]: row for row, track in enumerate(track_ids)}
        self.audio = load_compact_audio(dataset, index, width)
        if self.audio is None:
            raise ValueError("The cache needs the delivered audio embedding shards.")
        available = np.flatnonzero(self.audio.magnitude > 0).astype(np.int32)
        self.lookup = np.full(len(catalog.ids), -1, dtype=np.int32)
        self.lookup[track_ids[available]] = available

    def features(self, query, ids, collaborative_centroid, collaborative_magnitude):
        values = np.zeros((len(ids), len(self.feature_names)), dtype=np.float32)
        if not len(query.seeds):
            return values
        seeds = self.lookup[query.seeds]
        seeds = seeds[seeds >= 0]
        rows = self.lookup[ids]
        valid = rows >= 0
        values[:, 4] = len(seeds) / max(query.seed_count, len(query.seeds))
        values[valid, 5] = 1
        if not len(seeds) or not valid.any():
            return values

        seed_vectors = self.audio.vectors[seeds].astype(np.float32)
        vectors = self.audio.vectors[rows[valid]].astype(np.float32)
        affinities = np.einsum("ij,kj->ik", vectors, seed_vectors)
        center = seed_vectors.sum(axis=0)
        center /= max(float(np.linalg.norm(center)), 1e-8)
        values[valid, 0] = np.einsum("ij,j->i", vectors, center)
        values[valid, 1] = affinities.mean(axis=1)
        values[valid, 2] = affinities.max(axis=1)
        if query.scenario != "title_random_25":
            values[valid, 3] = affinities[:, -1]
        if self.support[query.seeds].any():
            both = valid & (collaborative_magnitude > 0)
            values[both, 6] = np.minimum(values[both, 0], collaborative_centroid[both])
            values[both, 7] = values[both, 0] - collaborative_centroid[both]
        return values


def write_features(path, split, arrays, queries, encoder, indices):
    features = arrays["features"]
    output = np.lib.format.open_memmap(path, mode="w+", dtype=features.dtype,
                                       shape=(len(features), features.shape[1] + len(FEATURE_NAMES)))
    offsets = arrays["offsets"]
    try:
        for row, query in enumerate(queries):
            lo, hi = offsets[row:row + 2]
            ids = arrays["ids"][lo:hi]
            if np.isin(ids, query.seeds, kind="sort").any():
                raise ValueError(f"{split} cache group {row} contains a visible track.")
            if not np.array_equal(np.isin(ids, query.target, kind="sort"), arrays["labels"][lo:hi]):
                raise ValueError(f"{split} labels for group {row} differ from its reconstructed hidden tracks.")
            original = features[lo:hi]
            output[lo:hi, :features.shape[1]] = original
            output[lo:hi, features.shape[1]:] = encoder.features(query, ids, original[:, indices[0]], original[:, indices[1]])
            if (row + 1) % 1024 == 0 or row + 1 == len(queries):
                print(f"Audio {split}: {row + 1:,}/{len(queries):,} playlists", flush=True)
        output.flush()
    finally:
        del output


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Use a new cache destination: {args.output}")
    metadata = json.loads((args.source / "meta.json").read_text(encoding="utf-8"))
    names = metadata["feature_names"]
    if set(names).intersection(FEATURE_NAMES):
        raise ValueError("The source cache already contains audio rerank features.")
    indices = names.index("collaborative_centroid"), names.index("collaborative_magnitude")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    catalog, support, queries = rebuild_queries(args, metadata)
    splits = {split: load_split(args.source, split, subset, len(names)) for split, subset in queries.items()}
    needed = unique_candidates(splits, len(catalog.ids))
    seeds = np.concatenate([query.seeds for group in queries.values() for query in group])
    encoder = AudioReranker(args.dataset, catalog, np.union1d(needed, seeds), width=args.width, support=support)
    del catalog

    with TemporaryDirectory(dir=args.output.parent, prefix=f".{args.output.name}-") as temporary:
        stage = Path(temporary) / "cache"
        stage.mkdir()
        for split, arrays in splits.items():
            write_features(stage / f"{split}_features.npy", split, arrays, queries[split], encoder, indices)
            for name in FIELDS[1:]:
                filename = f"{split}_{name}.npy"
                link_or_copy(args.source / filename, stage / filename)
        names.extend(FEATURE_NAMES)
        metadata["audio_rerank_width"] = args.width
        (stage / "meta.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        stage.rename(args.output)
    print(f"Audio reranking features saved to {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--source", type=Path, default=Path("artifacts/highscore/cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore-audio/cache"))
    parser.add_argument("--reference-checkpoint", type=Path, default=Path("artifacts/fm-transformer/fm_transformer.pt"))
    parser.add_argument("--transformer-checkpoint", type=Path, default=Path("artifacts/ensemble/transformer/fm_transformer.pt"))
    parser.add_argument("--width", type=int, default=96)
    args = parser.parse_args()
    if not 1 <= args.width <= 120:
        parser.error("Use 1–120 audio projection dimensions to keep the track table compact.")
    run(args)


if __name__ == "__main__":
    main()
