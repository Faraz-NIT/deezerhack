"""Add pair-transition evidence to a fixed candidate cache and measure novelty."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from .augment_audio import checkpoint_support, collaborative_support
from .augment_hard import FIELDS, link_or_copy, load_split
from .boosted_search import write_json
from .data import load_catalog, load_embeddings, load_training, paths
from .highscore import additional_training
from .pair_transitions import PairTransitions
from .retrieval import TitleIndex


class CompactVectors:
    def __init__(self, catalog_size, ids, vectors):
        self.lookup = np.full(catalog_size, -1, dtype=np.int32)
        self.lookup[ids] = np.arange(len(ids), dtype=np.int32)
        self.vectors = vectors

    def __getitem__(self, ids):
        rows = self.lookup[ids]
        valid = rows >= 0
        out = np.zeros((*rows.shape, self.vectors.shape[1]), dtype=self.vectors.dtype)
        out[valid] = self.vectors[rows[valid]]
        return out


def rebuild_inputs(args, metadata, *, catalog=None, official_queries=None):
    if catalog is None:
        catalog = load_catalog(args.dataset, audio=False, collaborative_embeddings=False)
    matrix, titles, training, validation, _ = load_training(args.dataset, catalog, 5000, 1000, 2026, ordered=True)
    original_groups = int(metadata.get("original_training_groups", 5000))
    extension = int(metadata.get("extra_rank_playlists", 0))
    if len(training) != 5000 or len(validation) != 1000 or original_groups not in (0, 5000):
        raise ValueError("The original ranking and validation masks could not be reproduced.")
    if extension < 0 or not (original_groups + extension):
        raise ValueError("The source cache needs a recognized ranking-training split.")
    if not original_groups:
        training = []
    if extension:
        support = collaborative_support(args.dataset, catalog)
        original, original_report = checkpoint_support(args.reference_checkpoint, catalog, support)
        expanded, expanded_report = checkpoint_support(args.transformer_checkpoint, catalog, support)
        matrix, titles, more = additional_training(extension)(matrix, titles, original, original_report,
                                                              expanded, expanded_report)
        if len(more) != extension:
            raise ValueError("The extra ranking-training masks could not be reproduced.")
        training.extend(more)
    if official_queries is not None:
        queries = {"test": official_queries}
    else:
        queries = {"validation": validation} if args.screen_only else {"validation": validation, "train": training}

    # Embeddings affect only the choice of unordered pairs, so load just those visible seed IDs.
    random_seeds = [query.seeds for group in queries.values() for query in group if query.scenario == "title_random_25"]
    compact = catalog.collaborative
    if compact is None and random_seeds:
        needed = np.unique(np.concatenate(random_seeds))
        lookup = {catalog.ids[track]: row for row, track in enumerate(needed)}
        if lookup:
            encoded = load_embeddings(paths(args.dataset, "tracks"), "collaborative_embedding", lookup)
            if encoded is not None:
                compact = SimpleNamespace(vectors=CompactVectors(len(catalog.ids), needed, encoded.vectors))
    categories = SimpleNamespace(artist=catalog.artist, collaborative=compact)
    del catalog
    transpose = matrix.T.tocsr()
    print("Building the title index for pair-transition evidence", flush=True)
    retriever = SimpleNamespace(matrix=matrix, transposed=transpose, catalog=categories,
                                frequency=np.diff(transpose.indptr), lengths=np.diff(matrix.indptr),
                                title_index=TitleIndex(titles, preprocess=True))
    return PairTransitions(retriever), queries


def coverage_row(ids, labels, query, scorer, pair, novel_limit):
    proposed = scorer.proposals(*pair)
    if len(np.unique(proposed)) != len(proposed) or np.isin(proposed, query.seeds, kind="sort").any():
        raise ValueError(f"Pair-transition proposals repeat candidates or contain visible seeds for {query.id!r}.")
    novel = proposed[~np.isin(proposed, ids, kind="sort")][:novel_limit]
    relevant = int(np.isin(novel, query.target, kind="sort").sum())
    existing = int(labels.sum())
    return (len(proposed), len(novel), relevant, relevant > 0, existing / query.target_count,
            (existing + relevant) / query.target_count)


def process_split(path, split, arrays, queries, scorer, threads, novel_limit):
    catalog_size = scorer.retriever.matrix.shape[1]
    title_index = scorer.retriever.title_index
    matches = title_index.matches((query.title for query in queries if len(query.seeds) >= 2), min(threads, 4))
    source = arrays["features"]
    width = source.shape[1]
    offsets = arrays["offsets"]
    diagnostic = defaultdict(list)

    def score(row):
        lo, hi = offsets[row:row + 2]
        ids = arrays["ids"][lo:hi]
        labels = arrays["labels"][lo:hi]
        query = queries[row]
        if ids.min() < 0 or ids.max() >= catalog_size or len(np.unique(ids)) != len(ids):
            raise ValueError(f"{split} cache group {row} has duplicate or out-of-catalog candidate IDs.")
        if np.isin(ids, query.seeds, kind="sort").any():
            raise ValueError(f"{split} cache group {row} contains a visible track.")
        if not np.array_equal(np.isin(ids, query.target, kind="sort"), labels):
            raise ValueError(f"{split} labels for group {row} differ from its reconstructed hidden tracks.")
        visible = SimpleNamespace(title=query.title, seeds=query.seeds, scenario=query.scenario, seed_count=query.seed_count)
        pair = scorer.score(visible, matches.get(query.title, ()))
        features = scorer.features(ids, *pair) if path is not None else None
        measures = coverage_row(ids, labels, query, scorer, pair, novel_limit) if split == "validation" else None
        return lo, hi, query.scenario, features, measures

    output = None if path is None else np.lib.format.open_memmap(
        path, mode="w+", dtype=source.dtype, shape=(len(source), width + len(scorer.feature_names)))
    try:
        with ThreadPoolExecutor(max_workers=threads) as executor:
            for start in range(0, len(queries), 128):
                end = min(start + 128, len(queries))
                for lo, hi, scenario, features, measures in executor.map(score, range(start, end)):
                    if output is not None:
                        output[lo:hi, :width] = source[lo:hi]
                        output[lo:hi, width:] = features
                    if measures is not None:
                        diagnostic["overall"].append(measures)
                        diagnostic[str(scenario)].append(measures)
                if end == len(queries) or end % 1024 == 0:
                    print(f"Pair transitions {split}: {end:,}/{len(queries):,} playlists", flush=True)
        if output is not None:
            output.flush()
    finally:
        del output

    fields = ("mean_source_proposals", "mean_novel_proposals", "mean_novel_relevant", "fraction_with_novel_relevant",
              "existing_candidate_recall", "candidate_recall_with_novel")
    report = {}
    for scenario, records in diagnostic.items():
        values = np.asarray(records)
        report[scenario] = {**dict(zip(fields, values.mean(axis=0).tolist(), strict=True)),
                            "playlists": len(records), "novel_relevant_total": int(values[:, 2].sum())}
    return report


def store_coverage(path, report, novel_limit):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, {"novel_limit": novel_limit, "validation": report})
    for scenario, metrics in report.items():
        print(f"{scenario}: {metrics['novel_relevant_total']} novel positives, "
              f"candidate recall {metrics['existing_candidate_recall']:.6f} -> {metrics['candidate_recall_with_novel']:.6f}",
              flush=True)


def run(args):
    if not args.screen_only and args.output.exists():
        raise FileExistsError(f"Use a new cache destination: {args.output}")
    metadata = json.loads((args.source / "meta.json").read_text(encoding="utf-8"))
    names = metadata["feature_names"]
    if not args.screen_only and set(names).intersection(PairTransitions.feature_names):
        raise ValueError("The source cache already contains pair-transition features.")
    scorer, queries = rebuild_inputs(args, metadata)
    arrays = {split: load_split(args.source, split, group, len(names)) for split, group in queries.items()}
    if args.screen_only:
        report = process_split(None, "validation", arrays["validation"], queries["validation"], scorer,
                               args.threads, args.novel_limit)
        store_coverage(args.output.parent / "pair_coverage.json", report, args.novel_limit)
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=f".{args.output.name}-") as temporary:
        stage = Path(temporary) / "cache"
        stage.mkdir()
        for split, group in queries.items():
            report = process_split(stage / f"{split}_features.npy", split, arrays[split], group, scorer,
                                   args.threads, args.novel_limit)
            for name in FIELDS[1:]:
                filename = f"{split}_{name}.npy"
                link_or_copy(args.source / filename, stage / filename)
            if split == "validation":
                store_coverage(stage / "pair_coverage.json", report, args.novel_limit)
        names.extend(scorer.feature_names)
        metadata["pair_rerank"] = True
        (stage / "meta.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        stage.rename(args.output)
    print(f"Pair-transition cache saved to {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--source", type=Path, default=Path("artifacts/highscore-large-seeds/cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore-large-pairs/cache"))
    parser.add_argument("--reference-checkpoint", type=Path, default=Path("artifacts/fm-transformer/fm_transformer.pt"))
    parser.add_argument("--transformer-checkpoint", type=Path, default=Path("artifacts/ensemble/transformer/fm_transformer.pt"))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--novel-limit", type=int, default=130)
    parser.add_argument("--screen-only", action="store_true", help="Report validation novelty without writing feature matrices.")
    args = parser.parse_args()
    if args.threads < 1 or args.novel_limit < 1:
        parser.error("Use positive thread and novelty budgets.")
    run(args)


if __name__ == "__main__":
    main()
