"""Append curated-playlist scores to a fixed candidate cache."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from .augment_audio import checkpoint_support, collaborative_support
from .augment_hard import FIELDS, link_or_copy, load_split
from .data import load_catalog, load_training
from .highscore import additional_training
from .quality_neighbors import QualityNeighbors
from .retrieval import TitleIndex


def rebuild_inputs(args, metadata):
    catalog = load_catalog(args.dataset, audio=False, collaborative_embeddings=False)
    attributes = {}
    matrix, titles, training, validation, _ = load_training(args.dataset, catalog, 5000, 1000, 2026, ordered=True,
                                                            background_attributes=attributes)
    original_groups = int(metadata.get("original_training_groups", 5000))
    if len(training) != 5000 or len(validation) != 1000 or original_groups not in (0, 5000):
        raise ValueError("The original ranking and validation masks could not be reproduced.")
    extension = int(metadata.get("extra_rank_playlists", 0))
    if extension < 0 or not (original_groups + extension):
        raise ValueError("The source cache needs a recognized ranking-training split.")
    if not original_groups:
        training = []
    if extension:
        support = collaborative_support(args.dataset, catalog)
        original, original_report = checkpoint_support(args.reference_checkpoint, catalog, support)
        expanded, expanded_report = checkpoint_support(args.transformer_checkpoint, catalog, support)
        extend = additional_training(extension, attributes)
        matrix, titles, more = extend(matrix, titles, original, original_report, expanded, expanded_report)
        if len(more) != extension:
            raise ValueError("The extra rank-training masks could not be reproduced.")
        training.extend(more)

    categories = SimpleNamespace(artist=catalog.artist, album=catalog.album)
    del catalog
    transpose = matrix.T.tocsr()
    print("Building the title index for quality scoring", flush=True)
    retriever = SimpleNamespace(matrix=matrix, transposed=transpose, catalog=categories,
                                frequency=np.diff(transpose.indptr), lengths=np.diff(matrix.indptr),
                                title_index=TitleIndex(titles, preprocess=True))
    scorer = QualityNeighbors(retriever, attributes)
    return scorer, {"validation": validation, "train": training}


def write_features(path, split, arrays, queries, scorer, threads):
    catalog_size = scorer.retriever.matrix.shape[1]
    title_index = scorer.retriever.title_index
    matches = title_index.matches((query.title for query in queries), min(threads, 4))
    features = arrays["features"]
    source_width = features.shape[1]
    offsets = arrays["offsets"]

    def score(row):
        lo, hi = offsets[row:row + 2]
        ids, query = arrays["ids"][lo:hi], queries[row]
        if ids.min() < 0 or ids.max() >= catalog_size:
            raise ValueError(f"{split} cache group {row} has a candidate ID outside the catalog.")
        if np.isin(ids, query.seeds, kind="sort").any():
            raise ValueError(f"{split} cache group {row} contains a visible track.")
        if not np.array_equal(np.isin(ids, query.target, kind="sort"), arrays["labels"][lo:hi]):
            raise ValueError(f"{split} labels for group {row} differ from its reconstructed hidden tracks.")
        result = scorer.features(ids, *scorer.score(query, matches.get(query.title, ())))
        return lo, hi, result

    output = np.lib.format.open_memmap(path, mode="w+", dtype=features.dtype,
                                       shape=(len(features), source_width + len(scorer.feature_names)))
    try:
        with ThreadPoolExecutor(max_workers=threads) as executor:
            for start in range(0, len(queries), 128):
                end = min(start + 128, len(queries))
                for lo, hi, quality in executor.map(score, range(start, end)):
                    output[lo:hi, :source_width] = features[lo:hi]
                    output[lo:hi, source_width:] = quality
                if end == len(queries) or end % 1024 == 0:
                    print(f"Quality {split}: {end:,}/{len(queries):,} playlists", flush=True)
        output.flush()
    finally:
        del output


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Use a new cache destination: {args.output}")
    metadata = json.loads((args.source / "meta.json").read_text(encoding="utf-8"))
    names = metadata["feature_names"]
    if set(names).intersection(QualityNeighbors.feature_names):
        raise ValueError("The source cache already contains quality neighbor features.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scorer, queries = rebuild_inputs(args, metadata)
    splits = {split: load_split(args.source, split, group, len(names)) for split, group in queries.items()}

    with TemporaryDirectory(dir=args.output.parent, prefix=f".{args.output.name}-") as temporary:
        stage = Path(temporary) / "cache"
        stage.mkdir()
        for split, arrays in splits.items():
            write_features(stage / f"{split}_features.npy", split, arrays, queries[split], scorer, args.threads)
            for name in FIELDS[1:]:
                filename = f"{split}_{name}.npy"
                link_or_copy(args.source / filename, stage / filename)
        names.extend(scorer.feature_names)
        metadata["quality_rerank"] = True
        (stage / "meta.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        stage.rename(args.output)
    print(f"Quality reranking features saved to {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--source", type=Path, default=Path("artifacts/highscore/cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore-quality/cache"))
    parser.add_argument("--reference-checkpoint", type=Path, default=Path("artifacts/fm-transformer/fm_transformer.pt"))
    parser.add_argument("--transformer-checkpoint", type=Path, default=Path("artifacts/ensemble/transformer/fm_transformer.pt"))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Use a positive thread count.")
    run(args)


if __name__ == "__main__":
    main()
