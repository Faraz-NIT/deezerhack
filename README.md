# Playlist continuation

Train and run a playlist recommender using local Parquet files. The project includes retrieval, ranking, and evaluation code.

## Local inputs

Place one or more Parquet shards in each of the following directories under a data folder. Choose your own shard names.

| Directory | Required columns | Optional columns |
| --- | --- | --- |
| `catalog/` | `song_id` (string) | `popularity_rank`, `artist_id`, `album_id`, `artist_name`, `collaborative_embedding`, `collaborative_embedding_scale` |
| `train/` | `playlist_id` (string), `tracks` (list of strings) | `title` |
| `queries/` | `playlist_id` (string), `tracks` (list of strings) | `title` |
| `audio/` (with `--audio`) | `song_id` (string), `audio_embedding` (list of numbers) | `audio_embedding_scale` |

Track IDs in playlist rows refer to `song_id` in the catalog. A query's `tracks` are the tracks already visible in the playlist. Provide enough catalog tracks to return 50 recommendations per query after excluding its visible tracks.

Keep input data, model files, and generated predictions outside your Git checkout.

## Run the baseline

Install the Python dependencies, then pass the paths to your own inputs and outputs.

```sh
python -m pip install -r requirements.txt
python -m deezer_apc --dataset /path/to/local-inputs --output /path/to/local-output \
  --baseline-only --validation-playlists 0
```

The output includes `submission.csv` with `playlist_id`, `rank`, and `track_id` columns. Run `python -m deezer_apc --help` for training, validation, and optional feature flags.

The C++ kernels under `thunder_v2/` operate on arrays supplied by the caller.
