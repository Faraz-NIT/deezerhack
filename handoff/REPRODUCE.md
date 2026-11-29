# Reproducing the best run

Use Linux with Python 3.12, four CPU threads, at least 30 GiB of RAM, and space for the dataset and intermediate caches. The original run used a 200-GiB volume. Fetch the organizer’s train playlists, official test inputs, track metadata, and optional audio shards with your own access. The best model requires the audio shards. Keep them under `dataset/` in the organizer’s layout.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
```

## Checkpoints and official predictions

The archive contains the verified final CSV and the complete frozen A+B recipe. `CHECKPOINTS.md` records the contents and any missing files. The saved joint checkpoint and track-text IDF are required to replay the joint branch from its saved parameters. If absent, restore them from the original EC2 project or rebuild C below. Other package versions can affect exact replay.

```bash
.venv/bin/python -u -m deezer_apc.slate_submission --prefetch \
  --left-cache artifacts/highscore/cache --right-cache artifacts/highscore-metadata/cache \
  --union-scorer deezer_apc.union_head_ranker artifacts/highscore/union-head-extended/recipe.json \
  --threads 3 --output artifacts/highscore/anchor-export \
  --export-heads artifacts/highscore/anchor-export/heads.npz

.venv/bin/python -u -m deezer_apc.highscore --output artifacts/highscore-large-seeds/official-shortlists \
  --threads 4 --candidates 2600 --extra-rank-playlists 16000 --new-training-only \
  --feedback --seed-context --sources pattern exact metadata aliases projected semantic quality --test-cache-head 300

.venv/bin/python -u -m deezer_apc.score_test_cache --cache artifacts/highscore-large-seeds/official-shortlists/cache \
  --threads 4 --recipe artifacts/highscore-large-joint/ranker/recipe.json \
  --output artifacts/highscore-large-joint/export --multimodal-checkpoint artifacts/fm-multimodal/fm_multimodal.pt \
  --track-text-idf artifacts/highscore-large-text/cache/track_text_idf.npz

.venv/bin/python -u -m deezer_apc.head_export --left artifacts/highscore/anchor-export/heads.npz \
  --right artifacts/highscore-large-joint/export/heads.npz --method boundary_score --right-weight 0.50 \
  --output artifacts/replayed/submission.csv
```

The last command is sufficient if both original scored heads are present, along with the exact test and track metadata shards. The verified CSV’s SHA-256 is `49621e849de105d265cd5c5279d8179a6f6cb8f9f6d8809d18f2873754d0a75e`. Each playlist needs ranks 1–50, unique valid catalog tracks, and no observed seed tracks.

## Rebuild C for experiments

Run from a writable project copy with fresh output destinations for new caches. Append feature sets in the order shown. The bare `--relative` gives the winning recipe an empty slate-relative feature list.

```bash
.venv/bin/python -u -m deezer_apc.highscore --output artifacts/highscore-large --threads 3 \
  --candidates 2600 --extra-rank-playlists 16000 --new-training-only --train-head 300 --feedback \
  --sources pattern exact metadata aliases projected semantic quality
.venv/bin/python -u -m deezer_apc.fm_multimodal --threads 1
.venv/bin/python -u -m deezer_apc.augment_seed_context --source artifacts/highscore-large/cache \
  --output artifacts/highscore-large-seeds/cache
.venv/bin/python -u -m deezer_apc.augment_multimodal --threads 1
.venv/bin/python -u -m deezer_apc.augment_track_text
.venv/bin/python -u -m deezer_apc.join_augmentations --extra artifacts/highscore-large-seeds/cache \
  artifacts/highscore-large-multimodal/cache artifacts/highscore-large-text/cache
.venv/bin/python -u -m deezer_apc.wide_ranker --cache artifacts/highscore-large-joint/cache \
  --threads 1 --output artifacts/highscore-large-joint/ranker --rerank-top 300 --iterations 360 \
  --checkpoints 90 180 270 --leaves 79 --recall-weight 0.45 --relative --data-sample-strategy goss
```

For fixed-holdout fusion comparisons, `python -m deezer_apc.compare_anchor --help` describes the aligned A, B, and C cache inputs. The A and B shortlist parameters are recorded in their `cache/meta.json` files. Their saved ensemble reference also requires `artifacts/highscore/union-head-extended/validation_scores.npy` and `validation_top50.npy` from the original run or a replay using the saved predictor. Keep the validation playlist order, candidate IDs, offsets, target counts, and scenario labels aligned. The cache file schema is in `deezer_apc/ranker_search.py` and `deezer_apc/highscore.py`.
