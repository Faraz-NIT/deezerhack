"""Add hard-negative FM scores to a fixed candidate cache without rebuilding retrieval."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .data import load_catalog, load_training
from .fm_hard import load_saved
from .fm_transformer import HIDDEN, TransformerSource
from .highscore import additional_training


FEATURE_NAMES = ("hard_fm_similarity",)
FIELDS = ("features", "ids", "labels", "offsets", "target_count", "scenario", "fusion", "reference")


class EncodedHardTransformer(TransformerSource):
    """Share the original FM profile implementation while encoding only cached tracks."""

    @torch.inference_mode()
    def __init__(self, model, inputs, track_ids):
        self.model, self.inputs, self.index = model.eval(), inputs, None
        track_ids = track_ids[inputs.supported[track_ids]]
        self.lookup = np.full(len(inputs.supported), -1, dtype=np.int32)
        self.lookup[track_ids] = np.arange(len(track_ids), dtype=np.int32)
        self.vectors = np.empty((len(track_ids), HIDDEN), dtype=np.float16)
        print(f"Encoding {len(track_ids):,} candidate tracks for hard-negative FM", flush=True)
        for start in range(0, len(track_ids), 4096):
            end = min(start + 4096, len(track_ids))
            self.vectors[start:end] = model.tracks(inputs, track_ids[start:end]).numpy()

    def similarity(self, ids, profile):
        lookup = self.lookup[ids]
        supported = lookup >= 0
        values = np.zeros(len(ids), dtype=np.float32)
        if profile.any() and supported.any():
            values[supported] = np.einsum("ij,j->i", self.vectors[lookup[supported]].astype(np.float32), profile)
        return values


def rebuild_queries(args, metadata):
    catalog = load_catalog(args.dataset, audio=False, title_metadata=False)
    matrix, titles, training, validation, _ = load_training(args.dataset, catalog, 5000, 1000, 2026, ordered=True)
    if len(training) != 5000 or len(validation) != 1000 or metadata.get("original_training_groups", 5000) != 5000:
        raise ValueError("The original 5,000/1,000 ranking and validation split could not be reproduced.")
    extension = int(metadata.get("extra_rank_playlists", 0))
    model, inputs, hard_report = load_saved(args.checkpoint, catalog, matrix, validation, args)
    fine_tune = hard_report.get("hard_negative_finetune", {})
    if fine_tune.get("rank_playlists_excluded") != 5000 + extension:
        raise ValueError("The hard checkpoint must exclude the same extended rank-training split as the cache.")
    if extension:
        _, original_inputs, original_report = load_saved(args.reference_checkpoint, catalog, matrix, validation, args)
        _, expanded_inputs, expanded_report = load_saved(args.transformer_checkpoint, catalog, matrix, validation, args)
        _, _, more = additional_training(extension)(matrix, titles, original_inputs, original_report,
                                                    expanded_inputs, expanded_report)
        if len(more) != extension:
            raise ValueError("The rank-cache extension could not be reproduced.")
        training.extend(more)
    return model, inputs, {"validation": validation, "train": training}


def load_split(source, split, queries, feature_count):
    arrays = {name: np.load(source / f"{split}_{name}.npy", mmap_mode="r", allow_pickle=False) for name in FIELDS}
    offsets = arrays["offsets"]
    if offsets.ndim != 1 or offsets.dtype.kind not in "iu" or len(offsets) != len(queries) + 1 or offsets[0] != 0:
        raise ValueError(f"{split} cache offsets differ from the reconstructed split.")
    count = int(offsets[-1])
    if np.any(offsets[1:] <= offsets[:-1]) or arrays["features"].shape != (count, feature_count):
        raise ValueError(f"{split} cache shape does not match its playlist groups and metadata.")
    if arrays["ids"].dtype.kind not in "iu" or arrays["features"].dtype != np.float32:
        raise ValueError(f"{split} cache needs integer track IDs and float32 features.")
    if any(arrays[key].shape != (count,) for key in ("ids", "labels", "fusion", "reference")):
        raise ValueError(f"{split} candidate arrays do not have the total implied by their offsets.")
    if not np.array_equal(arrays["scenario"], [query.scenario for query in queries]):
        raise ValueError(f"{split} playlist scenarios differ from the reconstructed masks.")
    if not np.array_equal(arrays["target_count"], [query.target_count for query in queries]):
        raise ValueError(f"{split} hidden counts differ from the reconstructed masks.")
    return arrays


def unique_candidates(splits, catalog_size):
    seen = np.zeros(catalog_size, dtype=bool)
    for arrays in splits.values():
        ids = arrays["ids"]
        for start in range(0, len(ids), 1_000_000):
            chunk = ids[start:start + 1_000_000]
            if chunk.min() < 0 or chunk.max() >= catalog_size:
                raise ValueError("The cache contains a candidate ID outside this catalog.")
            seen[chunk] = True
    return np.flatnonzero(seen).astype(np.int32)


def write_features(path, split, arrays, queries, encoder):
    features = arrays["features"]
    profiles, _, _ = encoder.prepare(queries, 1)
    output = np.lib.format.open_memmap(path, mode="w+", dtype=features.dtype,
                                       shape=(len(features), features.shape[1] + len(FEATURE_NAMES)))
    offsets = arrays["offsets"]
    try:
        for row, query in enumerate(queries):
            start, end = offsets[row:row + 2]
            ids = arrays["ids"][start:end]
            if np.isin(ids, query.seeds, kind="sort").any():
                raise ValueError(f"{split} cache group {row} contains a visible track.")
            if not np.array_equal(np.isin(ids, query.target, kind="sort"), arrays["labels"][start:end]):
                raise ValueError(f"{split} labels for group {row} differ from its reconstructed hidden tracks.")
            output[start:end, :-1] = features[start:end]
            output[start:end, -1] = encoder.similarity(ids, profiles[row])
            if (row + 1) % 1024 == 0 or row + 1 == len(queries):
                print(f"Hard FM {split}: {row + 1:,}/{len(queries):,} playlists", flush=True)
        output.flush()
    finally:
        del output


def link_or_copy(source, destination):
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Use a new cache destination: {args.output}")
    metadata = json.loads((args.source / "meta.json").read_text(encoding="utf-8"))
    if set(FEATURE_NAMES).intersection(metadata["feature_names"]):
        raise ValueError("The source cache already contains hard FM features.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model, inputs, queries = rebuild_queries(args, metadata)
    splits = {split: load_split(args.source, split, subset, len(metadata["feature_names"]))
              for split, subset in queries.items()}
    encoder = EncodedHardTransformer(model, inputs, unique_candidates(splits, len(inputs.supported)))

    with TemporaryDirectory(dir=args.output.parent, prefix=f".{args.output.name}-") as temporary:
        stage = Path(temporary) / "cache"
        stage.mkdir()
        for split, arrays in splits.items():
            write_features(stage / f"{split}_features.npy", split, arrays, queries[split], encoder)
            for name in FIELDS[1:]:
                filename = f"{split}_{name}.npy"
                link_or_copy(args.source / filename, stage / filename)
        metadata["feature_names"].extend(FEATURE_NAMES)
        metadata["hard_fm_checkpoint"] = str(args.checkpoint)
        with args.checkpoint.open("rb") as file:
            metadata["hard_fm_sha256"] = file_digest(file, "sha256").hexdigest()
        (stage / "meta.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        stage.rename(args.output)
    print(f"Hard-negative FM features saved to {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--source", type=Path, default=Path("artifacts/highscore/cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore-hard/cache"))
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/fm-hard/fm_transformer.pt"))
    parser.add_argument("--reference-checkpoint", type=Path, default=Path("artifacts/fm-transformer/fm_transformer.pt"))
    parser.add_argument("--transformer-checkpoint", type=Path, default=Path("artifacts/ensemble/transformer/fm_transformer.pt"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Use a positive thread count.")
    args.seed = 2026
    run(args)


if __name__ == "__main__":
    main()
