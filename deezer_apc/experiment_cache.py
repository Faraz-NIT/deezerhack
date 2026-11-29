"""Share a fixed split and its retrieval features across reranking experiments."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import json
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np

from .__main__ import evaluate, model_scores, ranking, write_submission
from .data import load_catalog, load_queries, load_training
from .ensemble import select_rows
from .fm_transformer import TransformerSource, train
from .retrieval import Retriever
from .transformer_ensemble import build_transformer


def load_pipeline(args, extra_training=None, background_attributes=None):
    catalog = load_catalog(args.dataset, audio=False, title_metadata=True)
    matrix, titles, rank_train, validation, _ = load_training(
        args.dataset, catalog, 5000, 1000, 2026, ordered=True, background_attributes=background_attributes,
    )
    if len(rank_train) != 5000 or len(validation) != 1000:
        raise ValueError("The original ranking split could not be reproduced.")
    original = SimpleNamespace(output=args.output, threads=args.threads, seed=2026,
                               transformer_checkpoint=args.reference_checkpoint)
    model, inputs, training = train(catalog, matrix, validation, original)
    if extra_training is not None:
        expanded, detail = build_transformer(catalog, matrix, validation, args)
        matrix, titles, additional = extra_training(matrix, titles, inputs, training, expanded.inputs, detail["training"])
        rank_train.extend(additional)
    retriever = Retriever(catalog, matrix, titles, args.threads, getattr(args, "candidates", 950), sequence=True, preprocess=True,
                          rp3beta=True, transformer=TransformerSource(model, inputs, args.threads, False))
    if background_attributes is not None:
        retriever.playlist_attributes = background_attributes
    if extra_training is None:
        expanded, _ = build_transformer(catalog, matrix, validation, args)
    feature_names = (*retriever.feature_names, "expanded_fm_transformer_similarity")
    ranker = lgb.Booster(model_file=str(args.reference_ranker))
    if list(feature_names) != ranker.feature_name():
        raise ValueError("The winning reference ranker must match the original feature names.")
    return catalog, rank_train, validation, retriever, expanded, ranker, feature_names


def candidates(queries, retriever, transformer, pattern, threads, log_label):
    base = retriever.prepare(queries)
    profiles, _, _ = transformer.prepare(queries, 1)

    def build(row):
        query = queries[row]
        if pattern is None:
            tracks, features, fusion = retriever.candidate_features(query, base, row)
            values = np.column_stack((features, transformer.similarity(tracks, profiles[row])))
            return (tracks, values, fusion), None

        scored = pattern.score(query, base[0].get(query.title, ()))
        proposals = pattern.proposals(*scored)
        tracks, features, fusion, base_count = retriever.candidate_features(query, base, row, extra_ids=proposals)
        values = np.column_stack((features, transformer.similarity(tracks, profiles[row])))
        indexes = select_rows(tracks, fusion, base_count, {"pattern": (proposals, 80)}, ("pattern",), retriever.budget)
        baseline = (tracks[:base_count], values[:base_count], fusion[:base_count])
        selected_tracks = tracks[indexes]
        boosted_values = np.column_stack((values[indexes], pattern.features(selected_tracks, *scored)))
        return baseline, (selected_tracks, boosted_values, fusion[indexes])

    with ThreadPoolExecutor(max_workers=threads) as executor:
        for start in range(0, len(queries), 128):
            end = min(start + 128, len(queries))
            yield from executor.map(build, range(start, end))
            if end == len(queries) or end % 512 == 0:
                print(f"{log_label} candidates: {end:,}/{len(queries):,}", flush=True)


def save_split(folder, split, queries, rows, reference):
    folder.mkdir(parents=True, exist_ok=True)
    tracks, features, fusion = zip(*rows, strict=True)
    fields = {
        "ids": np.concatenate(tracks), "features": np.concatenate(features), "fusion": np.concatenate(fusion),
        "labels": np.concatenate([np.isin(ids, query.target).astype(np.uint8)
                                   for ids, query in zip(tracks, queries, strict=True)]),
        "offsets": np.r_[0, np.cumsum([len(ids) for ids in tracks], dtype=np.int64)],
        "target_count": np.array([query.target_count for query in queries], dtype=np.int32),
        "scenario": np.array([query.scenario for query in queries]), "reference": np.concatenate(reference),
    }
    for key, values in fields.items():
        np.save(folder / f"{split}_{key}.npy", values, allow_pickle=False)


def score_reference(ranker, rows, width, threads):
    return list(model_scores(ranker, [(ids, features[:, :width], fusion) for ids, features, fusion in rows], threads))


def build_cache(args, rank_train, validation, retriever, transformer, ranker, feature_names, pattern):
    names = {"cache": feature_names}
    if pattern is not None:
        names["boosted"] = (*feature_names, *pattern.feature_names)
    reports = {}
    for split, queries in (("validation", validation), ("train", rank_train)):
        rows = list(candidates(queries, retriever, transformer, pattern, args.threads, split))
        for index, (variant, columns) in enumerate(names.items()):
            selected = [row[index] for row in rows]
            reference = score_reference(ranker, selected, len(feature_names), args.threads)
            save_split(args.output / variant, split, queries, selected, reference)
            if split == "validation":
                report, _ = evaluate(queries, selected, reference, (1.0,))
                reports[variant] = {"feature_names": columns, "reference": report[1.0], "candidate_budget": 950}
                print(f"{variant} reference: {report[1.0]['overall']}", flush=True)
    original = reports["cache"]["reference"]["overall"]["score"]
    if args.expected_reference_score is not None and not np.isclose(
        original, args.expected_reference_score, rtol=0, atol=1e-8
    ):
        raise ValueError(f"The saved reference scored {original} instead of {args.expected_reference_score}.")
    for variant, report in reports.items():
        (args.output / variant / "meta.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def submit(args, catalog, retriever, transformer, ranker, feature_names, pattern):
    from importlib import import_module

    predictor = import_module(args.predictor).load_predictor(args.spec)
    queries = load_queries(args.dataset, catalog)

    def predictions():
        rows = candidates(queries, retriever, transformer, pattern, args.threads, "test")
        offset = 0
        while block := list(islice(rows, 128)):
            chosen = [pair[int(pattern is not None)] for pair in block]
            reference = score_reference(ranker, chosen, len(feature_names), args.threads)
            for (ids, features, fusion), prior in zip(chosen, reference, strict=True):
                scores = predictor(ids, features, fusion, queries[offset].scenario, prior)
                yield ranking(ids, scores)
                offset += 1

    write_submission(args.output / "submission.csv", queries, predictions(), catalog)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--output", type=Path, default=Path("artifacts/parallel"))
    parser.add_argument("--reference-checkpoint", type=Path, default=Path("artifacts/fm-transformer/fm_transformer.pt"))
    parser.add_argument("--transformer-checkpoint", type=Path, default=Path("artifacts/ensemble/transformer/fm_transformer.pt"))
    parser.add_argument("--reference-ranker", type=Path, default=Path("artifacts/ensemble/ranker.txt"))
    parser.add_argument("--expected-reference-score", type=float, help="Validate against a locally measured score.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--boosted", action="store_true")
    parser.add_argument("--predictor")
    parser.add_argument("--spec", type=Path)
    args = parser.parse_args()
    if bool(args.predictor) != bool(args.spec):
        parser.error("A submission requires both --predictor and --spec.")
    args.seed = 2026
    args.output.mkdir(parents=True, exist_ok=True)
    catalog, rank_train, validation, retriever, transformer, ranker, feature_names = load_pipeline(args)
    pattern = None
    if args.boosted:
        from .boosted_retrieval import PatternKNN

        pattern = PatternKNN(retriever)
    if args.predictor is None:
        build_cache(args, rank_train, validation, retriever, transformer, ranker, feature_names, pattern)
    else:
        submit(args, catalog, retriever, transformer, ranker, feature_names, pattern)


if __name__ == "__main__":
    main()
