import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import lru_cache
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

from .__main__ import K, scores_for, summarize

import lightgbm as lgb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .data import load_catalog, load_queries, load_training
from .retrieval import RP3_ALPHA, RP3_BETA, RP3_MODEL_NEIGHBORS, RP3_POSTINGS_LIMIT, RP3Beta, highest, seed_postings


SPLIT_SCHEMA = pa.schema([
    ("playlist_id", pa.string()), ("scenario", pa.string()), ("title", pa.string()),
    ("normalized_title", pa.string()), ("seed_track_ids", pa.list_(pa.string())),
    ("target_track_ids", pa.list_(pa.string())), ("seed_count", pa.int32()), ("target_count", pa.int32()),
])
CANDIDATE_SCHEMA = pa.schema([
    ("playlist_id", pa.string()), ("track_id", pa.string()), ("rank", pa.int32()),
    ("rp3beta_score", pa.float32()), ("rp3beta_model_feature", pa.float32()),
])


def write_split(path, queries):
    rows = []
    for query in queries:
        if len(query.seed_ids) != query.seed_count:
            raise ValueError(f"Seed count mismatch in {query.id}")
        if query.target_ids is not None:
            if len(query.target_ids) != query.target_count or set(query.seed_ids) & set(query.target_ids):
                raise ValueError(f"Invalid target split in {query.id}")
        rows.append({
            "playlist_id": query.id, "scenario": query.scenario,
            "title": query.raw_title, "normalized_title": query.title or None,
            "seed_track_ids": query.seed_ids, "target_track_ids": query.target_ids,
            "seed_count": query.seed_count, "target_count": query.target_count if query.target_ids is not None else None,
        })
    pq.write_table(pa.Table.from_pylist(rows, schema=SPLIT_SCHEMA), path, compression="zstd")


def sum_seed_scores(scored_seeds):
    tracks, scores = zip(*scored_seeds)
    ids, inverse = np.unique(np.concatenate(tracks), return_inverse=True)
    return ids, np.bincount(inverse, weights=np.concatenate(scores)).astype(np.float32)


def make_retriever(matrix, top_k, max_seeds):
    index = matrix.T.tocsr()
    graph = RP3Beta(np.diff(matrix.indptr), np.diff(index.indptr))
    empty = np.empty(0, np.int32), np.empty(0, np.float32)

    @lru_cache(maxsize=32_768)
    def neighbors(seed):
        playlists, _ = seed_postings(index, seed, RP3_POSTINGS_LIMIT)
        if not len(playlists):
            return empty, empty
        local = matrix[playlists]
        ids, inverse = np.unique(local.indices, return_inverse=True)
        scores = graph.scores(seed, playlists, np.diff(local.indptr), ids, inverse)
        unseen = ids != seed
        ids, scores = ids[unseen], scores[unseen]
        return highest(ids, scores, top_k + max_seeds), highest(ids, scores, RP3_MODEL_NEIGHBORS)

    def retrieve(query):
        if not len(query.seeds):
            return empty[0], empty[1], empty[1]
        expanded, standard = zip(*(neighbors(int(seed)) for seed in query.seeds))
        ids, scores = sum_seed_scores(expanded)
        unseen = ~np.isin(ids, query.seeds)
        ids, scores = highest(ids[unseen], scores[unseen], top_k)

        standard_ids, standard_scores = sum_seed_scores(standard)
        positions = np.searchsorted(standard_ids, ids)
        matched = positions < len(standard_ids)
        matched[matched] = standard_ids[positions[matched]] == ids[matched]
        feature = np.zeros(len(ids), dtype=np.float32)
        feature[matched] = standard_scores[positions[matched]]
        return ids, scores, feature

    return retrieve


def export_candidates(folder, split, queries, retrieve, song_ids, threads, top_k):
    counts = Counter(playlists=len(queries), rows=0, with_candidates=0, without_seeds=0, at_requested_limit=0)
    metrics = defaultdict(list)
    path = folder / f"rp3beta_{split}.parquet"
    with ThreadPoolExecutor(max_workers=threads) as pool, pq.ParquetWriter(path, CANDIDATE_SCHEMA, compression="zstd") as writer:
        for start in range(0, len(queries), 128):
            block = queries[start:start + 128]
            columns = [[] for _ in CANDIDATE_SCHEMA]
            for query, (ids, scores, feature) in zip(block, pool.map(retrieve, block), strict=True):
                limit = len(ids)
                if (limit > top_k or len(np.unique(ids)) != limit or np.isin(ids, query.seeds).any()
                        or np.any(~np.isfinite(scores) | (scores <= 0)) or np.any(scores[1:] > scores[:-1])):
                    raise ValueError(f"Invalid candidates for {query.id}")
                counts["rows"] += limit
                counts["with_candidates"] += limit > 0
                counts["without_seeds"] += query.seed_count == 0
                counts["at_requested_limit"] += limit == top_k
                for destination, values in zip(columns, (
                    [query.id] * limit, [song_ids[i] for i in ids.tolist()], range(1, limit + 1), scores, feature,
                ), strict=True):
                    destination.extend(values)
                if split == "validation":
                    hits = np.isin(ids, query.target)
                    result = (*scores_for(hits[:K], query.target_count), hits.sum() / query.target_count)
                    metrics[query.scenario].append(result)
                    metrics["overall"].append(result)
            writer.write_table(pa.Table.from_arrays(columns, schema=CANDIDATE_SCHEMA))
            end = start + len(block)
            if end % 1024 == 0 or end == len(queries):
                print(f"{split}: {end:,}/{len(queries):,} playlists, {counts['rows']:,} candidate rows", flush=True)
    if pq.ParquetFile(path).metadata.num_rows != counts["rows"]:
        raise ValueError(f"Candidate file row count mismatch for {split}")
    return dict(counts), {scenario: summarize(rows) for scenario, rows in metrics.items()}


def write_reports(folder, reference, metrics, raw_metrics):
    ranker = lgb.Booster(model_file=str(reference / "ranker.txt"))
    feature_list = {
        "objective": "lambdarank",
        "candidate_budget": 950,
        "iterations": ranker.current_iteration(),
        "features_in_model_order": ranker.feature_name(),
        "audio_embeddings_used": False,
    }
    (folder / "lightgbm_features.json").write_text(json.dumps(feature_list, indent=2) + "\n", encoding="utf-8")
    fields = ("playlists", "ndcg_at_50", "recall_at_50", "score", "candidate_recall")
    with (folder / "validation_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("model", "scenario", *fields))
        writer.writeheader()
        for model, report in (("combined_retrieval_lightgbm", metrics), ("rp3beta_export_unreranked", raw_metrics)):
            for scenario, values in report.items():
                writer.writerow({"model": model, "scenario": scenario, **values})


def write_readme(folder, metadata):
    config, counts = metadata["config"], metadata["counts"]
    text = f"""# RP3beta handoff

The three `rp3beta_*.parquet` files contain standalone RP3beta predictions before candidate fusion and LightGBM. Each row has `playlist_id`, `track_id`, `rank`, `rp3beta_score` and `rp3beta_model_feature`. Higher scores come first. The export retains up to {config['top_k']:,} candidates per playlist and removes visible tracks. Title-only playlists appear in the inputs, with zero RP3beta rows.

`rp3beta_score` sums graph scores across visible seed tracks. This export uses up to {config['export_neighbors_per_seed']:,} neighbors per seed for broader coverage. `rp3beta_model_feature` uses the {RP3_MODEL_NEIGHBORS}-neighbor cap from the existing LightGBM pipeline and is zero where that version supplied no score. Both use the same scores for individual seed–candidate pairs, with alpha {RP3_ALPHA}, beta {RP3_BETA} and a maximum of {RP3_POSTINGS_LIMIT:,} playlist postings per seed.

| Inputs | Scored candidates | Playlists | Candidate rows |
|---|---|---:|---:|
| `rank_train_inputs.parquet` | `rp3beta_rank_train.parquet` | {counts['rank_train']['playlists']:,} | {counts['rank_train']['rows']:,} |
| `validation_split.parquet` | `rp3beta_validation.parquet` | {counts['validation']['playlists']:,} | {counts['validation']['rows']:,} |
| `test_inputs.parquet` | `rp3beta_test.parquet` | {counts['test']['playlists']:,} | {counts['test']['rows']:,} |

The training and validation files reproduce the masks from seed {config['seed']}. They include the visible title and seeds, scenario, and exact hidden track IDs, including any missing from the catalog. The test inputs use the local query data. All playlist and track IDs are strings. Keep this export as private as the input files.

For a unified ranker, exclude the rank-training and validation playlist IDs from the data used to fit candidate generators. Union the resulting candidate sources on `(playlist_id, track_id)` and retain each source's score, rank and presence as separate features. Join on `playlist_id` to get `target_track_ids`. A candidate has label 1 when its `track_id` is in that list. Group LightGBM rows by playlist and score against the full hidden target list.

`lightgbm_features.json` lists the exact feature order from the saved LightGBM model. Features cover retrieval and fusion scores, track frequency and catalog popularity, artist and album overlap, visible playlist context, collaborative cosine and magnitude signals, sequence scores, RP3beta and title matches. The saved run used zero-filled audio features.

`validation_metrics.csv` reports the original combined model and the expanded RP3beta ranking on the same holdout. Candidate recall uses the source's whole shortlist. NDCG and recall use the first 50 ranks. The `score` column is the harmonic mean of macro NDCG@50 and macro Recall@50.
"""
    (folder / "README.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Bundle RP3beta scores and matching local splits for a shared ranker.")
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--reference", type=Path, default=Path("artifacts/preprocessed-rp3beta"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/rp3beta_handoff.zip"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--rank-playlists", type=int, default=5000)
    parser.add_argument("--validation-playlists", type=int, default=1000)
    parser.add_argument("--top-k", type=int, default=1000)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.rank_playlists, args.validation_playlists, args.top_k, args.threads) < 1:
        parser.error("Playlist counts, candidate limit and thread count must be positive.")

    reference = json.loads((args.reference / "metrics.json").read_text(encoding="utf-8"))
    report = reference["validation"][str(reference["selected_model_weight"])]
    catalog = load_catalog(args.dataset, audio=False, collaborative_embeddings=False)
    test = load_queries(args.dataset, catalog, retain_ids=True)
    matrix, _, rank_train, validation, _ = load_training(
        args.dataset, catalog, args.rank_playlists, args.validation_playlists, args.seed, ordered=True, retain_ids=True,
    )
    actual_scenarios = Counter(query.scenario for query in validation)
    expected_scenarios = {scenario: stats["playlists"] for scenario, stats in report.items() if scenario != "overall"}
    splits = {"rank_train": rank_train, "validation": validation, "test": test}
    all_ids = {query.id for queries in splits.values() for query in queries}
    if (len(rank_train) != args.rank_playlists or len(validation) != args.validation_playlists
            or actual_scenarios != expected_scenarios or len(all_ids) != sum(map(len, splits.values()))):
        raise ValueError("Exported split does not match the saved reference run.")
    max_seeds = max(query.seed_count for queries in splits.values() for query in queries)
    retrieve = make_retriever(matrix, args.top_k, max_seeds)
    metadata = {
        "config": {"seed": args.seed, "top_k": args.top_k, "export_neighbors_per_seed": args.top_k + max_seeds,
                   "rank_playlists": args.rank_playlists, "validation_playlists": args.validation_playlists},
        "indexed_playlists": matrix.shape[0], "indexed_interactions": matrix.nnz,
        "counts": {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        folder = Path(directory)
        names = {"rank_train": "rank_train_inputs", "validation": "validation_split", "test": "test_inputs"}
        raw_metrics = {}
        for split, queries in splits.items():
            write_split(folder / f"{names[split]}.parquet", queries)
            counts, metrics = export_candidates(folder, split, queries, retrieve, catalog.ids, args.threads, args.top_k)
            metadata["counts"][split] = counts
            raw_metrics.update(metrics)
        write_reports(folder, args.reference, report, raw_metrics)
        write_readme(folder, metadata)
        (folder / "export_summary.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        files = sorted(folder.iterdir())
        partial = folder / "handoff.zip"
        with ZipFile(partial, "w") as archive:
            for path in files:
                archive.write(path, arcname=path.name)
        with ZipFile(partial) as archive:
            if archive.testzip() is not None:
                raise ValueError("Handoff ZIP integrity check failed")
        partial.replace(args.output)
    print(f"Wrote {args.output} ({args.output.stat().st_size / 2**20:.1f} MiB)", flush=True)


if __name__ == "__main__":
    main()
