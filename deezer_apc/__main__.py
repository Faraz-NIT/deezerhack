import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import tempfile
import time

for thread_variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[thread_variable] = "1"

import lightgbm as lgb
import numpy as np

from .data import FAMILIES, load_catalog, load_queries, load_training, paths
from .retrieval import Retriever


K = 50
DISCOUNTS = 1 / np.log2(np.arange(2, K + 2))
IDEAL = np.r_[0.0, DISCOUNTS.cumsum()]


def candidates(retriever, queries, label, workers):
    if not queries:
        return
    print(f"Preparing {label} ({len(queries):,} playlists)", flush=True)
    prepared = retriever.prepare(queries)
    start_time = time.monotonic()

    def retrieve(row):
        return retriever.candidate_features(queries[row], prepared, row)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(queries), 128):
            end = min(start + 128, len(queries))
            yield from pool.map(retrieve, range(start, end))
            if end == len(queries) or end % 512 == 0:
                print(f"{label}: {end:,}/{len(queries):,} ({time.monotonic() - start_time:.1f}s)", flush=True)


def fit_ranker(retrieval, queries, threads, iterations, seed, feature_names):
    chunks, labels, groups = [], [], []
    for query, (ids, features, _) in zip(queries, retrieval, strict=True):
        target = np.isin(ids, query.target)
        if target.any() and not target.all():
            chunks.append(features)
            labels.append(target.astype(np.int8))
            groups.append(len(target))
    if not groups:
        raise ValueError("No masked ranking playlist had both positive and negative retrieved candidates.")

    train = lgb.Dataset(np.concatenate(chunks), label=np.concatenate(labels), group=groups,
                        feature_name=list(feature_names))
    del chunks, labels
    print(f"Training LambdaRank on {sum(groups):,} candidates from {len(groups):,} playlists", flush=True)
    return lgb.train({
        "objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [50],
        "lambdarank_truncation_level": 60, "num_leaves": 47, "min_data_in_leaf": 40,
        "learning_rate": 0.06, "feature_fraction": 0.9, "lambda_l2": 1.0, "max_bin": 127,
        "force_col_wise": True, "num_threads": threads, "verbosity": -1, "seed": seed,
    }, train, num_boost_round=iterations)


def normalize(scores):
    return (scores - scores.min()) / max(float(np.ptp(scores)), 1e-8)


def ranking(ids, scores):
    return ids[np.lexsort((ids, -scores))[:K]]


def model_scores(model, rows, threads):
    for start in range(0, len(rows), 128):
        block = rows[start:start + 128]
        boundaries = np.cumsum([len(ids) for ids, _, _ in block])[:-1]
        yield from np.split(model.predict(np.concatenate([feats for _, feats, _ in block]), num_threads=threads), boundaries)


def scores_for(hits, target_count):
    return float(DISCOUNTS[:len(hits)] @ hits) / IDEAL[min(K, target_count)], hits.sum() / target_count


def summarize(rows):
    ndcg, recall_at_50, candidate_recall = np.mean(rows, axis=0)
    score = 2 * ndcg * recall_at_50 / (ndcg + recall_at_50) if ndcg and recall_at_50 else 0.0
    return {"playlists": len(rows), "ndcg_at_50": float(ndcg), "recall_at_50": float(recall_at_50),
            "score": float(score), "candidate_recall": float(candidate_recall)}


def evaluate(queries, candidates_per_query, scores_per_query, weights):
    grouped = {weight: defaultdict(list) for weight in weights}
    rows = {weight: [] for weight in weights}
    for query, (ids, _, fusion), model_score in zip(queries, candidates_per_query, scores_per_query, strict=True):
        candidate_hits = np.isin(ids, query.target).sum()
        candidate_recall = candidate_hits / query.target_count
        fusion, model_score = normalize(fusion), normalize(model_score)
        for weight in weights:
            score = (1 - weight) * fusion + weight * model_score
            hits = np.isin(ranking(ids, score), query.target)
            values = (*scores_for(hits, query.target_count), candidate_recall)
            grouped[weight][query.scenario].append(values)
            grouped[weight]["overall"].append(values)
            rows[weight].append((*values, candidate_hits, hits.sum(), query.target_count))
    metrics = {weight: {name: summarize(group) for name, group in groups.items()} for weight, groups in grouped.items()}
    return metrics, {weight: np.asarray(values) for weight, values in rows.items()}


def scenario_rows(queries):
    groups = defaultdict(list)
    for row, query in enumerate(queries):
        groups[query.scenario].append(row)
    return {name: np.asarray(rows) for name, rows in groups.items()}


def tune_scenarios(records, groups, fallback):
    diagnostic = records[fallback].copy()
    weights = {}

    def preferred(rows):
        if len(rows) < 36:
            return fallback
        quality = {weight: summarize(values[rows, :3])["score"] for weight, values in records.items()}
        winner = max(quality, key=quality.get)
        return winner if quality[winner] - quality[fallback] >= 0.003 else fallback

    for scenario, rows in groups.items():
        first, second = rows[::2], rows[1::2]
        left, right = preferred(first), preferred(second)
        diagnostic[first] = records[right][first]
        diagnostic[second] = records[left][second]
        if left == right and left != fallback:
            weights[scenario] = left
    cross_fitted = summarize(diagnostic[:, :3])
    global_score = summarize(records[fallback][:, :3])["score"]
    if cross_fitted["score"] < global_score + 0.001:
        weights = {}
    return weights, cross_fitted


def analyze_errors(records, groups, weights, fallback):
    results = {}
    for scenario, rows in groups.items():
        values = records[weights.get(scenario, fallback)][rows]
        candidates, hits, target = values[:, 3:].T
        results[scenario] = {
            "playlists": len(rows),
            "no_candidate_hits": int(np.count_nonzero(candidates == 0)),
            "candidates_found_but_no_top_50_hits": int(np.count_nonzero((candidates > 0) & (hits == 0))),
            "at_least_one_top_50_hit": int(np.count_nonzero(hits > 0)),
            "mean_hidden_tracks": float(np.mean(target)),
        }
    return results


def write_submission(path, queries, predictions, catalog):
    stream = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                         prefix=path.name + ".", suffix=".part", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("playlist_id", "rank", "track_id"))
            for query, tracks in zip(queries, predictions, strict=True):
                if len(tracks) != K or len(set(tracks)) != K or np.isin(tracks, query.seeds).any():
                    raise ValueError(f"Invalid recommendations for playlist {query.id!r}")
                writer.writerows((query.id, rank, catalog.ids[track]) for rank, track in enumerate(tracks, 1))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Wrote {path}: {len(queries):,} playlists, {K * len(queries):,} recommendations", flush=True)


def evaluate_transformer(source, queries, candidates):
    _, nearest, _ = source.prepare(queries, candidates)
    grouped = defaultdict(list)
    for query, candidate_ids in zip(queries, nearest, strict=True):
        unseen = candidate_ids[(candidate_ids >= 0) & ~np.isin(candidate_ids, query.seeds)][:candidates]
        hits = np.isin(unseen, query.target)
        values = (*scores_for(hits[:K], query.target_count), hits.sum() / query.target_count)
        grouped[query.scenario].append(values)
        grouped["overall"].append(values)
    return {scenario: summarize(rows) for scenario, rows in grouped.items()}


def run(args):
    for family in FAMILIES:
        if family != "audio" or args.audio:
            paths(args.dataset, family)
    catalog = load_catalog(args.dataset, args.audio, title_metadata=args.preprocess)
    test = load_queries(args.dataset, catalog)
    print(f"Test scenarios: {dict(Counter(query.scenario for query in test))}", flush=True)
    rank_count = 0 if args.baseline_only else args.rank_playlists
    use_transformer = args.transformer_playlists > 0 or args.transformer_checkpoint is not None
    matrix, titles, training, validation, cleaning = load_training(
        args.dataset, catalog, rank_count, args.validation_playlists, args.seed,
        ordered=args.sequence or use_transformer, audit=args.preprocess,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    transformer = None
    transformer_report = None
    if use_transformer:
        from .fm_transformer import TransformerSource, train

        if catalog.collaborative is None:
            raise ValueError("FM-Transformer requires usable collaborative embeddings.")
        encoder, track_inputs, training_report = train(catalog, matrix, validation, args)
        transformer = TransformerSource(encoder, track_inputs, args.threads,
                                        retrieve_candidates=not args.transformer_rerank_only)
        standalone = evaluate_transformer(transformer, validation, args.candidates) if validation and transformer.index is not None else {}
        transformer_report = {"training": training_report, "standalone_validation": standalone,
                              "rerank_only": args.transformer_rerank_only}
        (args.output / "fm_metrics.json").write_text(json.dumps(transformer_report, indent=2) + "\n", encoding="utf-8")
        if standalone:
            print(f"FM-Transformer standalone validation: {standalone['overall']}", flush=True)
    retrieval = Retriever(catalog, matrix, titles, args.threads, args.candidates, sequence=args.sequence,
                         factors=args.factors, factor_iterations=args.factor_iterations, seed=args.seed,
                         preprocess=args.preprocess, rp3beta=args.rp3beta, transformer=transformer)
    if cleaning:
        cleaning["canonical_title_groups"] = len(retrieval.title_index.cleaned)
        cleaning["artist_name_keys"] = len(retrieval.artist_names)
        print(f"Preprocessing audit: {cleaning}", flush=True)

    test_rows = list(candidates(retrieval, test, "Test retrieval", args.threads))
    baseline = (ranking(ids, fusion) for ids, _, fusion in test_rows)
    write_submission(args.output / "submission_baseline.csv", test, baseline, catalog)

    validation_rows = list(candidates(retrieval, validation, "Validation retrieval", args.threads))
    coverage = None
    if validation_rows:
        coverage = {
            "catalog": float(np.mean([len(query.target) / query.target_count for query in validation])),
            "retrieval_playlists": float(np.mean([np.count_nonzero(retrieval.frequency[query.target]) / query.target_count
                                                  for query in validation])),
        }
        print(f"Validation target coverage: {coverage}", flush=True)
    model = None
    if training:
        rank_rows = candidates(retrieval, training, "Training retrieval", args.threads)
        model = fit_ranker(rank_rows, training, args.threads, args.iterations, args.seed, retrieval.feature_names)
        model.save_model(str(args.output / "ranker.txt"))

    selected = 1.0 if model else 0.0
    scenario_weights = {}
    if validation_rows:
        if model:
            val_scores = model_scores(model, validation_rows, args.threads)
            metrics, records = evaluate(validation, validation_rows, val_scores, (0.0, 0.5, 1.0))
        else:
            metrics, records = evaluate(validation, validation_rows, (fusion for _, _, fusion in validation_rows), (0.0,))
        selected = max(metrics, key=lambda weight: metrics[weight]["overall"]["score"])
        groups = scenario_rows(validation)
        cross_fitted = None
        if model and args.scenario_blend:
            scenario_weights, cross_fitted = tune_scenarios(records, groups, selected)
        result = {"selected_model_weight": selected, "sequence": args.sequence, "factors": args.factors,
                  "factor_iterations": args.factor_iterations if args.factors else 0,
                  "preprocess": args.preprocess, "rp3beta": args.rp3beta, "preprocessing_audit": cleaning,
                  "scenario_model_weights": scenario_weights, "cross_fitted_scenario_blend": cross_fitted,
                  "validation_errors": analyze_errors(records, groups, scenario_weights, selected),
                  "validation_target_coverage": coverage, "validation": metrics}
        if transformer_report is not None:
            result["fm_transformer"] = transformer_report
        (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2), flush=True)

    if model and (selected or scenario_weights):
        predictions = (
            ranking(ids, (1 - weight) * normalize(fusion) + weight * normalize(score))
            for query, (ids, _, fusion), score in zip(test, test_rows, model_scores(model, test_rows, args.threads), strict=True)
            for weight in (scenario_weights.get(query.scenario, selected),)
        )
    else:
        predictions = (ranking(ids, fusion) for ids, _, fusion in test_rows)
    write_submission(args.output / "submission.csv", test, predictions, catalog)


def main():
    parser = argparse.ArgumentParser(description="Train and run the playlist continuation model.")
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--rank-playlists", type=int, default=6500)
    parser.add_argument("--validation-playlists", type=int, default=1200)
    parser.add_argument("--candidates", type=int, default=950)
    parser.add_argument("--iterations", type=int, default=180)
    parser.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--audio", action="store_true", help="Load optional audio embeddings into ranking features.")
    parser.add_argument("--sequence", action="store_true", help="Use track order in playlist neighbors and co-occurrence.")
    parser.add_argument("--preprocess", action="store_true", help="Audit track cleaning and match canonical titles and artist names.")
    parser.add_argument("--rp3beta", action="store_true", help="Add three-hop graph retrieval with a track popularity penalty.")
    parser.add_argument("--scenario-blend", action="store_true", help="Cross-validate ranking blend weights per playlist scenario.")
    parser.add_argument("--factors", type=int, default=0, help="Enable weighted matrix factorization with this many latent factors.")
    parser.add_argument("--factor-iterations", type=int, default=6, help="Number of iterations for weighted matrix factorization.")
    transformer = parser.add_mutually_exclusive_group()
    transformer.add_argument("--transformer-playlists", type=int, default=0, help="Train the FM-Transformer on this many masked playlists.")
    transformer.add_argument("--transformer-checkpoint", type=Path, help="Load a saved FM-Transformer trained on this dataset and split.")
    parser.add_argument("--transformer-epochs", type=int, default=3)
    parser.add_argument("--transformer-batch-size", type=int, default=128)
    parser.add_argument("--transformer-rerank-only", action="store_true", help="Use FM-Transformer similarity on the existing candidate pool.")
    parser.add_argument("--baseline-only", action="store_true", help="Skip fitting the LightGBM model.")
    args = parser.parse_args()
    if args.candidates < K or args.rank_playlists < 0 or args.validation_playlists < 0 or min(args.iterations, args.threads) < 1:
        parser.error("Use at least 50 candidates, nonnegative playlist counts and positive threads and iterations.")
    if args.factors < 0 or args.factor_iterations < 1:
        parser.error("Use a nonnegative factor count and positive factor iterations.")
    if args.transformer_playlists < 0 or min(args.transformer_epochs, args.transformer_batch_size) < 1:
        parser.error("Use a nonnegative Transformer training count and positive epoch and batch sizes.")
    if args.transformer_rerank_only and not (args.transformer_playlists or args.transformer_checkpoint):
        parser.error("Enable or load the Transformer to score the existing candidate pool.")
    run(args)


if __name__ == "__main__":
    main()
