"""Append candidate-conditioned background playlist features to fixed ranking slates."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from .candidate_neighborhood import CandidateNeighborhood, FEATURE_NAMES


def rebuild_inputs(args, metadata):
    from .augment_audio import checkpoint_support
    from .data import load_catalog, load_embeddings, load_training, paths
    from .highscore import additional_training

    original_groups = int(metadata.get("original_training_groups", 5000))
    extension = int(metadata.get("extra_rank_playlists", 0))
    if original_groups not in (0, 5000) or extension < 0 or not (original_groups + extension):
        raise ValueError("The source cache needs a recognized ranking-training split.")
    catalog = load_catalog(args.dataset, audio=False, collaborative_embeddings=False)
    matrix, titles, training, validation, _ = load_training(args.dataset, catalog, 5000, 1000, 2026, ordered=True)
    if len(training) != 5000 or len(validation) != 1000:
        raise ValueError("The original 5,000/1,000 ranking and validation masks could not be reproduced.")
    if not original_groups:
        training = []

    embedding = load_embeddings(paths(args.dataset, "tracks"), "collaborative_embedding", catalog.index)
    if embedding is None:
        raise ValueError("The source needs collaborative track metadata to build playlist contexts.")
    if extension:
        support = embedding.magnitude > 0
        original, original_report = checkpoint_support(args.reference_checkpoint, catalog, support)
        expanded, expanded_report = checkpoint_support(args.transformer_checkpoint, catalog, support)
        matrix, titles, additional = additional_training(extension)(matrix, titles, original, original_report,
                                                                    expanded, expanded_report)
        if len(additional) != extension:
            raise ValueError("The extra ranking-training masks could not be reproduced.")
        training.extend(additional)
    del catalog, titles
    graph = SimpleNamespace(matrix=matrix, transposed=matrix.T.tocsr(),
                            catalog=SimpleNamespace(collaborative=embedding))
    return graph, {"validation": validation, "train": training}


def background_features(row, split, arrays, queries, encoder, head):
    lo, hi = arrays["offsets"][row:row + 2]
    ids = arrays["ids"][lo:hi]
    query = queries[row]
    if (ids.min() < 0 or ids.max() >= encoder.matrix.shape[1] or len(np.unique(ids)) != len(ids)
            or np.isin(ids, query.seeds, kind="sort").any()
            or not np.array_equal(np.isin(ids, query.target, kind="sort"), arrays["labels"][lo:hi])):
        raise ValueError(f"{split} cache group {row} differs from its reconstructed mask.")

    selected = slice(None)
    if len(ids) > head:
        prior = arrays["reference"][lo:hi]
        if not np.isfinite(prior).all():
            raise ValueError(f"{split} cache group {row} contains nonfinite frozen-prior scores.")
        selected = np.lexsort((ids, -prior))[:head]
    visible = SimpleNamespace(seeds=query.seeds, scenario=query.scenario)
    values = encoder.features(visible, ids[selected])
    return lo, hi, selected, values, query.scenario


def process_split(path, split, arrays, queries, encoder, head, threads, sample=0):
    source = arrays["features"]
    width = source.shape[1]
    groups = len(queries)
    if sample:
        count = min(groups, sample)
        rows = np.arange(count, dtype=np.int64) * groups // count
    else:
        rows = range(groups)
    counts = defaultdict(lambda: np.zeros(2 + len(FEATURE_NAMES), dtype=np.int64))
    output = None if path is None else np.lib.format.open_memmap(
        path, mode="w+", dtype=source.dtype, shape=(len(source), width + len(FEATURE_NAMES)))
    start = monotonic()

    def score(row):
        return background_features(row, split, arrays, queries, encoder, head)

    try:
        with threadpool_limits(limits=1, user_api="blas"), ThreadPoolExecutor(max_workers=threads) as executor:
            for offset in range(0, len(rows), 64):
                end = min(offset + 64, len(rows))
                for lo, hi, selected, features, scenario in executor.map(score, rows[offset:end]):
                    if output is not None:
                        output[lo:hi, :width] = source[lo:hi]
                        output[lo:hi, width:] = 0
                        output[lo:hi, width:][selected] = features
                    nonzero = np.count_nonzero(features, axis=0)
                    for key in ("overall", str(scenario)):
                        counts[key][:2] += (1, len(features))
                        counts[key][2:] += nonzero
                if end == len(rows) or end % 1024 == 0:
                    print(f"Candidate neighborhood {split}: {end:,}/{len(rows):,} playlists", flush=True)
        if output is not None:
            output.flush()
    finally:
        del output

    elapsed = monotonic() - start
    diagnostics = {}
    for name, (groups_done, candidate_rows, *nonzero) in counts.items():
        fractions = np.asarray(nonzero) / max(1, candidate_rows)
        diagnostics[name] = {"playlists": int(groups_done), "candidate_rows": int(candidate_rows),
                             "feature_nonzero_fraction": dict(zip(FEATURE_NAMES, fractions.tolist(), strict=True))}
    return {"elapsed_seconds": elapsed, "seconds_per_1000_playlists": 1000 * elapsed / max(1, len(rows)),
            "groups": diagnostics}


def run(args):
    from .augment_hard import FIELDS, link_or_copy, load_split
    from .boosted_search import write_json

    if not args.screen_groups and args.output.exists():
        raise FileExistsError(f"Use a new cache destination: {args.output}")
    metadata = json.loads((args.source / "meta.json").read_text(encoding="utf-8"))
    names = metadata["feature_names"]
    if set(names).intersection(FEATURE_NAMES):
        raise ValueError("The source cache already contains candidate-neighborhood features.")
    if int(metadata.get("training_head", 0)) != args.head:
        raise ValueError("Use the source cache's fixed training head for candidate-neighborhood features.")

    start = monotonic()
    graph, queries = rebuild_inputs(args, metadata)
    split_names = ("validation",) if args.screen_groups else ("validation", "train")
    arrays = {split: load_split(args.source, split, queries[split], len(names)) for split in split_names}
    options = {"max_playlists": args.max_playlists, "max_tracks": args.max_tracks,
               "batch_size": args.batch_size, "cache_size": args.cache_size}
    encoder = CandidateNeighborhood(graph, **options)
    report = {"source": str(args.source), "head": args.head, "threads": args.threads, "options": options,
              "graph_playlists": int(graph.matrix.shape[0]), "graph_interactions": int(graph.matrix.nnz),
              "embedding_dimensions": encoder.dimensions, "setup_seconds": monotonic() - start}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.screen_groups:
        report["validation"] = process_split(None, "validation", arrays["validation"], queries["validation"],
                                             encoder, args.head, args.threads, sample=args.screen_groups)
        path = args.output.with_name(f"{args.output.name}.neighborhood-screen.json")
        write_json(path, report)
        print(f"Candidate-neighborhood validation timing saved to {path}", flush=True)
        return

    with TemporaryDirectory(dir=args.output.parent, prefix=f".{args.output.name}-") as temporary:
        stage = Path(temporary) / "cache"
        stage.mkdir()
        for split in split_names:
            report[split] = process_split(stage / f"{split}_features.npy", split, arrays[split], queries[split],
                                          encoder, args.head, args.threads)
            for field in FIELDS[1:]:
                name = f"{split}_{field}.npy"
                link_or_copy(args.source / name, stage / name)
        for name in ("pair_coverage.json", metadata.get("track_text_idf")):
            if name and (args.source / name).is_file():
                link_or_copy(args.source / name, stage / name)
        metadata["feature_names"] = [*names, *FEATURE_NAMES]
        metadata["candidate_neighborhood"] = {"head": args.head, "max_playlists": args.max_playlists,
                                             "max_tracks": args.max_tracks}
        write_json(stage / "meta.json", metadata)
        write_json(stage / "candidate_neighborhood_report.json", report)
        stage.rename(args.output)
    print(f"Candidate-neighborhood cache saved to {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--source", type=Path, default=Path("artifacts/highscore-large-joint-pairs/cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore-large-neighborhood/cache"))
    parser.add_argument("--reference-checkpoint", type=Path, default=Path("artifacts/fm-transformer/fm_transformer.pt"))
    parser.add_argument("--transformer-checkpoint", type=Path, default=Path("artifacts/ensemble/transformer/fm_transformer.pt"))
    parser.add_argument("--head", type=int, default=300)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-playlists", type=int, default=12)
    parser.add_argument("--max-tracks", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--cache-size", type=int, default=16_384)
    parser.add_argument("--screen-groups", type=int, default=0,
                        help="Time this many validation groups and write a JSON report beside the output cache path.")
    args = parser.parse_args()
    if (args.head < 50 or min(args.threads, args.max_playlists, args.max_tracks, args.batch_size) < 1
            or min(args.cache_size, args.screen_groups) < 0):
        parser.error("Use a head of at least 50, positive processing budgets, and nonnegative cache and screen sizes.")
    run(args)


if __name__ == "__main__":
    main()
