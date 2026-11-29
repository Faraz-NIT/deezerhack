# Deezer playlist continuation handoff

The best completed run scored **0.2163681966** on the original 1,000-playlist validation split. Its NDCG@50 was **0.2401174209** and its Recall@50 was **0.1968940533**. The official CSV contains 350,000 predictions for 7,000 playlists. The public leaderboard score is a separate measurement.

- Read [ARCHITECTURE.md](ARCHITECTURE.md) for the exact selected model and feature sets.
- Read [REPRODUCE.md](REPRODUCE.md) to regenerate predictions or rebuild the experimental caches.
- Read [EXPERIMENTS.md](EXPERIMENTS.md) before running more experiments.
- `deezer_apc/` contains the runnable source. `README.md` records earlier experiments. `artifacts/` preserves the original paths for selected model recipes, metrics and predictions.
- `artifacts/highscore/joint-blend-submission/submission.csv` is the verified **0.21637** ensemble export.
- `MANIFEST.sha256` fingerprints every archived file except itself. After extracting the ZIP, run `sha256sum -c MANIFEST.sha256` from the extracted directory on Linux.

The recipient should obtain the organizer’s Parquet files with their own authorized account. The full dataset, multi-gigabyte candidate caches, personal access codes, and AWS credentials are outside this archive. Keep the provided Parquet shard names, their sort order, and the anonymized string IDs unchanged.

## Copyable briefing for the next AI

> Continue this Deezer automatic playlist continuation project using the extracted folder as the working directory. Read `START_HERE.md`, `ARCHITECTURE.md`, `REPRODUCE.md`, and `EXPERIMENTS.md` first. The current reference is the 0.2163681966 validation ensemble, and the improvement target discussed was 0.2400 on the same ordered 1,000-playlist validation split. Reproduce the reference before changing the pipeline. Use distinct run directories, keep feature schemas and candidate rows aligned, and train new components on disjoint or out-of-fold playlists. Compare score, NDCG@50, Recall@50, and scenario metrics. Keep the official test labels out of model development. Only produce a leaderboard submission from a verified 350,000-row UTF-8 CSV with the `playlist_id,rank,track_id` header.
