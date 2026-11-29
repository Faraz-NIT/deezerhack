"""Screen local Gram and optionally matched continuation on the fixed validation split."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np

from .augment_audio import checkpoint_support, collaborative_support
from .augment_hard import load_split
from .boosted_search import write_json
from .data import load_catalog, load_training
from .highscore import additional_training
from .local_gram import LocalGramNeighbors


def rebuild_graph(args, metadata, *, with_title_index=False):
    """Recreate the source branch's positional graph without ANN or dense embeddings."""
    catalog = load_catalog(args.dataset, audio=False, collaborative_embeddings=False)
    matrix, titles, original_training, validation, _ = load_training(
        args.dataset, catalog, 5000, 1000, 2026, ordered=True)
    if len(original_training) != 5000 or len(validation) != 1000:
        raise ValueError("The original ranking and validation masks could not be reproduced.")
    extension = int(metadata.get("extra_rank_playlists", 0))
    if extension < 0 or int(metadata.get("original_training_groups", 5000)) not in (0, 5000):
        raise ValueError("The source cache needs a recognized ranking-training split.")
    if extension:
        support = collaborative_support(args.dataset, catalog)
        original, original_report = checkpoint_support(args.reference_checkpoint, catalog, support)
        expanded, expanded_report = checkpoint_support(args.transformer_checkpoint, catalog, support)
        matrix, titles, more = additional_training(extension)(matrix, titles, original, original_report,
                                                              expanded, expanded_report)
        if len(more) != extension:
            raise ValueError("The graph's additional ranking masks could not be reproduced.")
    del catalog
    transpose = matrix.T.tocsr()
    graph = SimpleNamespace(matrix=matrix, transposed=transpose,
                            frequency=np.diff(transpose.indptr), lengths=np.diff(matrix.indptr))
    if with_title_index:
        from .retrieval import TitleIndex

        print("Building the shared matched-continuation title index", flush=True)
        graph.title_index = TitleIndex(titles, preprocess=True)
    return graph, validation


def screen_source(scorer, queries, arrays, reference, threads, proposals, *, scenario=None, title_matches=None):
    """Evaluate a source's ordered proposals against cached candidates and hidden tracks."""
    cache_size = scorer.retriever.matrix.shape[1]
    selected = [i for i, query in enumerate(queries) if scenario is None or query.scenario == scenario]
    if not selected:
        raise ValueError("The source screen has no matching validation playlists.")
    matches = title_matches or {}

    def check(row):
        query = queries[row]
        lo, hi = arrays["offsets"][row:row + 2]
        ids, values, labels = arrays["ids"][lo:hi], reference[lo:hi], arrays["labels"][lo:hi]
        if (ids.min() < 0 or ids.max() >= cache_size or len(np.unique(ids)) != len(ids)
                or np.isin(ids, query.seeds).any() or not np.array_equal(np.isin(ids, query.target), labels)):
            raise ValueError(f"Validation group {row} differs from its reconstructed mask.")
        visible = SimpleNamespace(title=query.title, seeds=query.seeds, scenario=query.scenario, seed_count=query.seed_count)
        ranked = scorer.proposals(*scorer.score(visible, matches.get(visible.title)), limit=proposals)
        if (len(np.unique(ranked)) != len(ranked) or np.isin(ranked, query.seeds).any()
                or (len(ranked) and (ranked.min() < 0 or ranked.max() >= cache_size))):
            raise ValueError(f"Source proposals contain duplicate, out-of-catalog or visible IDs in row {row}.")
        relevant = np.isin(ranked, query.target)
        new_hits = int((relevant & ~np.isin(ranked, ids)).sum())
        order = np.lexsort((ids, -values))
        below_head = int((relevant & ~np.isin(ranked, ids[order[:100]])).sum())
        old_hits = int(labels.sum())
        measures = (len(ranked), int(relevant.sum()), new_hits,
                    below_head,
                    int((relevant & ~np.isin(ranked, ids[order[:50]])).sum()),
                    old_hits / query.target_count, (old_hits + new_hits) / query.target_count,
                    new_hits / query.target_count, below_head / query.target_count)
        return str(query.scenario), measures

    start = monotonic()
    grouped = defaultdict(list)
    with ThreadPoolExecutor(max_workers=threads) as executor:
        for offset in range(0, len(selected), 128):
            for name, measurements in executor.map(check, selected[offset:offset + 128]):
                grouped["overall"].append(measurements)
                grouped[name].append(measurements)
            print(f"{type(scorer).__name__}: {min(offset + 128, len(selected)):,}/{len(selected):,} playlists", flush=True)

    fields = ("proposals", "relevant", "novel_relevant", "relevant_outside_top100", "relevant_outside_top50",
              "original_candidate_recall", "candidate_recall_with_proposals", "extra_raw_candidate_recall",
              "candidate_recall_outside_top100")
    reports = {}
    for name, rows in grouped.items():
        values = np.asarray(rows)
        sourced = int(np.count_nonzero(values[:, 0]))
        reports[name] = {"playlists": len(values), "sourced_playlists": sourced,
                         "fraction_with_source_proposals": sourced / len(values),
                         "novel_relevant_total": int(values[:, 2].sum()),
                         "means_per_playlist": dict(zip(fields, values.mean(axis=0).tolist(), strict=True))}
    return {"source_seconds": monotonic() - start, "validation": reports}


def run(args):
    metadata = json.loads((args.source / "meta.json").read_text(encoding="utf-8"))
    start = monotonic()
    graph, queries = rebuild_graph(args, metadata, with_title_index=args.with_matched)
    arrays = load_split(args.source, "validation", queries, len(metadata["feature_names"]))
    reference = (np.load(args.reference_scores, mmap_mode="r", allow_pickle=False) if args.reference_scores
                 else arrays["reference"])
    if reference.shape != arrays["reference"].shape or reference.dtype.kind != "f" or not np.isfinite(reference).all():
        raise ValueError("Reference scores must be a finite float array aligned with the candidate cache.")
    report = {"setup_seconds": monotonic() - start, "graph_playlists": graph.matrix.shape[0],
              "graph_interactions": int(graph.matrix.nnz), "proposal_limit": args.proposals,
              "reference_scores": str(args.reference_scores) if args.reference_scores else "cached PatternKNN"}
    gram = LocalGramNeighbors(graph, args.max_rows, args.ridge)
    report["local_gram"] = {"max_rows": args.max_rows, "ridge": args.ridge,
                            **screen_source(gram, queries, arrays, reference, args.threads, args.proposals)}
    if args.with_matched:
        from .matched_continuation import SCENARIO, MatchedContinuation

        matcher = MatchedContinuation(graph)
        matches = graph.title_index.matches((query.title for query in queries if query.scenario == SCENARIO),
                                            min(args.threads, 4))
        report["matched_continuation"] = screen_source(matcher, queries, arrays, reference, args.threads, args.proposals,
                                                        scenario=SCENARIO, title_matches=matches)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    for name in ("local_gram", "matched_continuation"):
        if name not in report:
            continue
        overall = report[name]["validation"]["overall"]
        means = overall["means_per_playlist"]
        print(f"{name}: {overall['sourced_playlists']}/{overall['playlists']} playlists with proposals, "
              f"{overall['novel_relevant_total']} novel positives, extra raw recall {means['extra_raw_candidate_recall']:.6f}, "
              f"below-top100 recall {means['candidate_recall_outside_top100']:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--source", type=Path, default=Path("artifacts/highscore-large-seeds/cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/local-gram/coverage.json"))
    parser.add_argument("--reference-checkpoint", type=Path, default=Path("artifacts/fm-transformer/fm_transformer.pt"))
    parser.add_argument("--transformer-checkpoint", type=Path, default=Path("artifacts/ensemble/transformer/fm_transformer.pt"))
    parser.add_argument("--reference-scores", type=Path, help="Optional frozen validation scores aligned with the source cache.")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--proposals", type=int, default=160)
    parser.add_argument("--max-rows", type=int, default=2304)
    parser.add_argument("--ridge", type=float, default=0.40)
    parser.add_argument("--with-matched", action="store_true", help="Also screen matched continuation with the shared graph.")
    args = parser.parse_args()
    if min(args.threads, args.proposals, args.max_rows) < 1 or args.ridge <= 0:
        parser.error("Use positive retrieval budgets and ridge penalty.")
    run(args)


if __name__ == "__main__":
    main()
