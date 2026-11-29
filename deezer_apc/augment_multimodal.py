"""Append audio-gated FM features to a fixed, possibly headed candidate cache."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .augment_audio import checkpoint_support
from .augment_hard import EncodedHardTransformer, FIELDS, link_or_copy, load_split, unique_candidates
from .data import load_catalog, load_training
from .fm_multimodal import FEATURE_NAME, load_multimodal
from .highscore import additional_training


FEATURE_NAMES = (FEATURE_NAME, "multimodal_fm_delta", "multimodal_audio_pair_coverage")
BASE_FEATURE = "expanded_fm_transformer_similarity"


def rebuild_queries(args, metadata):
    catalog = load_catalog(args.dataset, audio=False)
    matrix, titles, training, validation, _ = load_training(args.dataset, catalog, 5000, 1000, 2026, ordered=True)
    original_groups = int(metadata.get("original_training_groups", 5000))
    if len(training) != 5000 or len(validation) != 1000 or original_groups not in (0, 5000):
        raise ValueError("The original ranking and validation masks could not be reproduced.")
    extension = int(metadata.get("extra_rank_playlists", 0))
    if extension < 0 or not (original_groups + extension):
        raise ValueError("The cache needs a recognized ranking-training split.")
    if not original_groups:
        training = []
    if extension:
        support = catalog.collaborative.magnitude > 0
        original, original_report = checkpoint_support(args.reference_checkpoint, catalog, support)
        expanded, expanded_report = checkpoint_support(args.transformer_checkpoint, catalog, support)
        extend = additional_training(extension)
        _, _, more = extend(matrix, titles, original, original_report, expanded, expanded_report)
        if len(more) != extension:
            raise ValueError("The extra rank-training masks could not be reproduced.")
        training.extend(more)
    return catalog, {"validation": validation, "train": training}


def feature_rows(encoder, query, profile, ids, base_similarity):
    """Compute the cache columns for the same playlist and candidates at serving time."""
    scores = encoder.similarity(ids, profile)
    fraction = (np.count_nonzero(encoder.inputs.audio_lookup[query.seeds] >= 0)
                / max(query.seed_count, len(query.seeds), 1))
    paired = (encoder.inputs.audio_lookup[ids] >= 0) * np.float32(fraction)
    return np.column_stack((scores, scores - base_similarity, paired)).astype(np.float32, copy=False)


def write_features(path, split, arrays, queries, encoder, base_column):
    features = arrays["features"]
    width = features.shape[1]
    offsets = arrays["offsets"]
    profiles, _, _ = encoder.prepare(queries, 1)
    output = np.lib.format.open_memmap(path, mode="w+", dtype=features.dtype,
                                       shape=(len(features), width + len(FEATURE_NAMES)))
    try:
        for row, query in enumerate(queries):
            lo, hi = offsets[row:row + 2]
            ids = arrays["ids"][lo:hi]
            if np.isin(ids, query.seeds, kind="sort").any():
                raise ValueError(f"{split} cache group {row} contains a visible track.")
            if not np.array_equal(np.isin(ids, query.target, kind="sort"), arrays["labels"][lo:hi]):
                raise ValueError(f"{split} labels for group {row} differ from its reconstructed hidden tracks.")
            output[lo:hi, :width] = features[lo:hi]
            output[lo:hi, width:] = feature_rows(encoder, query, profiles[row], ids, features[lo:hi, base_column])
            if (row + 1) % 1024 == 0 or row + 1 == len(queries):
                print(f"Multimodal FM {split}: {row + 1:,}/{len(queries):,} playlists", flush=True)
        output.flush()
    finally:
        del output


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Use a new cache destination: {args.output}")
    metadata = json.loads((args.source / "meta.json").read_text(encoding="utf-8"))
    names = metadata["feature_names"]
    if set(names).intersection(FEATURE_NAMES):
        raise ValueError("The source cache already contains multimodal FM features.")
    base_column = names.index(BASE_FEATURE)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    catalog, queries = rebuild_queries(args, metadata)
    splits = {split: load_split(args.source, split, group, len(names)) for split, group in queries.items()}
    budget = int(metadata["candidate_budget"])
    head = int(metadata.get("training_head", 0)) or budget
    if np.any(np.diff(splits["train"]["offsets"]) > head) or np.any(np.diff(splits["validation"]["offsets"]) > budget):
        raise ValueError("A cached group exceeds the source slate width.")
    candidates = unique_candidates(splits, len(catalog.ids))
    seeds = np.concatenate([query.seeds for split in queries.values() for query in split])
    model, inputs, report = load_multimodal(args.checkpoint, args.dataset, catalog,
                                            track_ids=np.union1d(candidates, seeds), threads=args.threads)
    fine_tune = report.get("multimodal_finetune", {})
    if fine_tune.get("rank_playlists_excluded") != 5000 + int(metadata.get("extra_rank_playlists", 0)):
        raise ValueError("The multimodal checkpoint must exclude the same ranking split as the cache.")
    del catalog
    encoder = EncodedHardTransformer(model, inputs, candidates)

    with TemporaryDirectory(dir=args.output.parent, prefix=f".{args.output.name}-") as temporary:
        stage = Path(temporary) / "cache"
        stage.mkdir()
        for split, arrays in splits.items():
            write_features(stage / f"{split}_features.npy", split, arrays, queries[split], encoder, base_column)
            for name in FIELDS[1:]:
                filename = f"{split}_{name}.npy"
                link_or_copy(args.source / filename, stage / filename)
        names.extend(FEATURE_NAMES)
        metadata["multimodal_checkpoint"] = str(args.checkpoint)
        metadata["multimodal_audio_width"] = fine_tune["audio_width"]
        with args.checkpoint.open("rb") as source:
            metadata["multimodal_checkpoint_sha256"] = file_digest(source, "sha256").hexdigest()
        (stage / "meta.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        stage.rename(args.output)
    print(f"Multimodal FM features saved to {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--source", type=Path, default=Path("artifacts/highscore-large/cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore-large-multimodal/cache"))
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/fm-multimodal/fm_multimodal.pt"))
    parser.add_argument("--reference-checkpoint", type=Path, default=Path("artifacts/fm-transformer/fm_transformer.pt"))
    parser.add_argument("--transformer-checkpoint", type=Path, default=Path("artifacts/ensemble/transformer/fm_transformer.pt"))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Use a positive thread count.")
    run(args)


if __name__ == "__main__":
    main()
