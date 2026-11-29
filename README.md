# Deezer playlist continuation

This CPU pipeline retrieves candidate tracks from collaborative embeddings, track co-occurrence, similar playlists and titles, artist and album matches, and popularity. LightGBM ranks the candidates using those retrieval scores and extra similarity features. The title index combines exact title matches with word and character TF-IDF. Audio embeddings are optional.

## GPU pipeline and results

The Thunder GPU workflow builds on the CPU baseline with learned retrieval, cross-encoder and tree-based ranking, and playlist-neighbor retrieval. R16 scored **0.227868** on 10,000 fixed validation playlists and **0.225018** on 5,000 reserve playlists. These are local measurements. [GPU pipeline](thunder_v2/PIPELINE.md) · [Experiments](thunder_v2/recent_round/RESULTS.md) · [Finalist ensemble comparison](thunder_v2/fast_sprint/finalists/run/metrics.json)

The repository contains training and evaluation code, setup scripts, experiment recipes, and metrics. Obtain the challenge Parquet files through your participant account. Paths to checkpoints, cached features, and submission CSVs in the experiment notes refer to files generated or restored in a training workspace.

## EC2 setup

From Windows PowerShell, use the verified account and region to launch the Ubuntu worker. The launch script defaults to an `r7i.xlarge` in Paris with an encrypted 200-GiB gp3 volume. The instance ID and SSH key are saved in the ignored `.ec2` directory.

```powershell
aws login --profile deezerchallenge --region eu-west-3
powershell -NoProfile -ExecutionPolicy Bypass -File ops/launch.ps1 -Account (Read-Host 'Expected AWS account ID')
```

Copy `deezer_apc`, `ops` and `requirements.txt` to `~/deezer-apc` on the worker. Then, on EC2, install the dependencies and download the Parquet shards using the temporary code from the team data page.

```bash
cd ~/deezer-apc
bash ops/bootstrap.sh
bash ops/download.sh
.venv/bin/python -u -m deezer_apc --threads 4
```

To use audio similarities during ranking, add `--include-audio` to the download and `--audio` to the model command. Use `--baseline-only` to finish after retrieval and validation. The CLI exposes the candidate budget, LightGBM iteration count and masked playlist counts via `--help`.

## Retrieval experiments

`--sequence` matches the positions of visible tracks in neighboring playlists and gives weight to tracks near the end of the visible prefix. In the random-25 scenario it uses local co-occurrence in both directions. [Creamy Fireflies’ position-aware challenge approach](https://arxiv.org/html/2010.06233#S6.SS1.SSS2)

`--factors 48 --factor-iterations 6` adds weighted matrix factorization trained on the retrieval playlists. It retrieves tracks from a seed-based profile and from profiles averaged across title matches, then passes both scores to LightGBM. [Volkovs et al., Two-stage Model for Automatic Playlist Continuation at Scale](https://www.cs.utoronto.ca/~mvolkovs/recsys2018_challenge.pdf)

To compare with the original run on the same random split, keep the seed, masked playlist counts, ranker iterations and candidate budget fixed. Give each run its own output directory.

```bash
.venv/bin/python -u -m deezer_apc --sequence --factors 48 --factor-iterations 6 \
  --threads 4 --rank-playlists 5000 --validation-playlists 1000 --iterations 120 \
  --output artifacts/sequence-latent
```

On the same 1,000 held-out playlists, the original model scored 0.1915, position-aware retrieval scored 0.1949, and position-aware retrieval with matrix factorization scored 0.1931. The position-aware run used the original 950-candidate budget and 120 LightGBM iterations. Its submission is saved under `artifacts/sequence/`.

`--preprocess` audits duplicate, empty and unknown playlist track entries. It adds candidates from equivalent titles and exact artist names alongside the existing title search. For example, `R and B 90's Playlist` and `R&B 1990s` share a lookup key. Original playlist and song IDs stay in the submission.

`--rp3beta` follows playlist-to-track-to-playlist-to-track paths through the training graph. It weights shorter shared playlists more and applies a popularity penalty to destination tracks. The implementation estimates paths from capped postings and caches scores for tracks used as seeds. [Christoffel et al., Blockbusters and Wallflowers](https://doi.org/10.1145/2792838.2800180)

`--scenario-blend` tests different LightGBM and retrieval weights per scenario. It estimates the effect by choosing weights on one half of each scenario and evaluating on the other, then reversing the halves. The run keeps the global blend if the cross-fitted gain falls below the threshold or the folds disagree on the scenario weight. `metrics.json` records the chosen weights and counts playlists that had zero candidate hits or lost all candidate hits by rank 50.

```bash
.venv/bin/python -u -m deezer_apc --sequence --preprocess --rp3beta --scenario-blend \
  --threads 4 --rank-playlists 5000 --validation-playlists 1000 --iterations 120 \
  --output artifacts/preprocessed-rp3beta
```

This run scored 0.1958 on the same holdout, with NDCG@50 of 0.2173 and Recall@50 of 0.1782. The scenario blend selected the global LightGBM ranking. `artifacts/preprocessed-rp3beta/submission.csv` contains the new predictions.

## FM-Transformer

The CPU pilot uses one causal attention layer with eight heads and width 128. It projects the frozen collaborative track vectors and adds learned artist, album and popularity features. Audio vectors are available with `--audio` when those shards have been downloaded. The model learns from several hidden tracks per masked playlist and samples eligible negatives. It uses FAISS to retrieve candidates for LightGBM. The existing title retriever serves title-only playlists. [Deezer's represent-then-aggregate paper](https://arxiv.org/abs/2304.09061)

```bash
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
.venv/bin/python -u -m deezer_apc --sequence --preprocess --rp3beta --scenario-blend \
  --threads 4 --rank-playlists 5000 --validation-playlists 1000 --iterations 120 \
  --transformer-playlists 50000 --transformer-epochs 3 --transformer-batch-size 128 \
  --output artifacts/fm-transformer
```

`fm_training.json` records loss and runtime per epoch. `fm_transformer.pt` saves the epoch with the best sampled validation loss. `fm_metrics.json` reports standalone neural retrieval, and `metrics.json` reports the hybrid ranker on the same holdout as the RP3beta run. For inference experiments on the same dataset and split, pass `--transformer-checkpoint artifacts/fm-transformer/fm_transformer.pt` in place of `--transformer-playlists`.

Add `--transformer-rerank-only` to score the existing candidate pool with the neural model. On the 1,000-playlist holdout, the Transformer retrieval hybrid scored 0.1953. The reranking run scored 0.1968 with the original 42.03% candidate recall, compared with 0.1958 for the RP3beta reference. Its submission is saved under `artifacts/fm-transformer-rerank/`.

## Ensemble comparison

The ensemble command compares multilingual title retrieval, a larger Transformer and audio–collaborative fusion individually against the saved FM-Transformer reranker. It also trains a joint ranker. All comparisons use the same held-out playlists and candidate budget. The title and audio variants reserve some shortlist slots for new candidates. The Transformer adds a ranking score over the existing shortlist.

```bash
bash ops/download.sh --only audio-embeddings
.venv/bin/python -u -m deezer_apc.ensemble --output artifacts/ensemble
```

To reuse a trained larger Transformer, add `--transformer-checkpoint artifacts/ensemble/transformer/fm_transformer.pt`. Use `--workflows title transformer` for a comparison with the core dataset. The command writes per-scenario metrics for each variant and generates a CSV with the strongest ranker on the shared holdout.

The 200,000-playlist Transformer feature scored 0.1981, compared with 0.1968 for the reference, 0.1966 for multilingual title retrieval, 0.1970 for audio fusion and 0.1975 for the joint ranker. The audio run used 6.96 million tracks with usable vectors, projected to 96 dimensions for CPU retrieval. The selected output is `artifacts/ensemble/submission.csv`.

To compare session KNN with and without the larger Transformer, use the same holdout and shortlist with the saved Transformer checkpoint. SKNN adds votes from nearby playlists and a forward-position vote for ordered prefixes. The random-25 scenario uses order-independent votes, and title-only playlists receive zero SKNN scores.

```bash
.venv/bin/python -u -m deezer_apc.ensemble --workflows transformer sknn \
  --transformer-checkpoint artifacts/ensemble/transformer/fm_transformer.pt \
  --output artifacts/sknn-ensemble
```

With the same 950-candidate shortlist, the reference plus SKNN scored 0.1977 and the larger Transformer plus SKNN scored 0.1968. The larger Transformer led overall at 0.1981. The combined model scored 0.1823 in the one-track scenario, compared with 0.1814 for the larger Transformer.

## RecGPT pilot

This offline comparison uses the authors' pretrained RecGPT, MPNet, and four-token FSQ checkpoint. It encodes only song, artist, and album names needed by a stratified sample of the existing holdout. Each variant can reorder the top 100 results from the saved larger Transformer ranker. It compares zero-shot RecGPT with a 10% RecGPT blend and a 10% metadata cosine blend. Queries without usable seeds keep their original ranking.

```bash
bash ops/recgpt_assets.sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false \
  .venv/bin/python -u -m deezer_apc.recgpt_pilot
```

The pilot writes scores and metadata coverage to `artifacts/recgpt/pilot/metrics.json`. It defaults to CPU. A CUDA-enabled PyTorch environment can run the same pilot with `--device cuda`.

On 200 playlists from the original holdout, the saved Transformer scored 0.1811, zero-shot RecGPT scored 0.1261 within the same shortlist, the 10% RecGPT blend scored 0.1813, and the 10% metadata cosine blend scored 0.1806. The small blend gain supports keeping the larger Transformer as the submission model.

## Parallel ranking experiments

The parallel workflows share the original 5,000 ranking-training playlists and 1,000 validation playlists. PatternKNN adds sequence matches and title-conditioned playlist votes. Its full-candidate LambdaMART scored 0.20062 alone and 0.20160 in an 80/20 blend with the previous Transformer ranker. The neural listwise blend scored 0.19914, the calibrated LambdaMART blend scored 0.19884, and continued LambdaMART scored 0.19874 in a blend. The previous reference scored 0.19808.

Run these commands from the EC2 project to rebuild the cache, fit the selected model, and generate the test submission.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv/bin/python -u -m deezer_apc.experiment_cache --boosted
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -u -m deezer_apc.boosted_search \
  --models full --seed 2026 --output artifacts/parallel/boosted-full
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv/bin/python -u -m deezer_apc.experiment_cache \
  --boosted --output artifacts/parallel/winner --predictor deezer_apc.boosted_search \
  --spec artifacts/parallel/boosted-full/recipe.json
```

The selected validation report is `artifacts/parallel/boosted-full/metrics.json` and the submission is `artifacts/parallel/winner/submission.csv`.

## Wider candidate lists

The 1,900-track shortlist combines PatternKNN, exact playlist matches, and EASE. Its full-list ranker scored 0.21121 on the original 1,000 validation playlists. The 2,400-track shortlist adds artist and album neighbors, song-version aliases, and embedding similarities to the strongest proposed tracks. Their candidate union covers 52.65% of held-out tracks.

The saved two-list checkpoint scored 0.21363 with 0.23620 NDCG@50 and 0.19499 Recall@50. It combines a learned union ranker, the full-list ranker, and the metadata ranker at 45%, 40%, and 15%. The union ranker was trained on 5,500 additional masked playlists excluded from the frozen ranker's training, the retrieval graph, and both Transformer checkpoints.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 .venv/bin/python -u -m deezer_apc.slate_submission \
  --left-cache artifacts/highscore/cache --right-cache artifacts/highscore-metadata/cache \
  --union-scorer deezer_apc.union_head_ranker artifacts/highscore/union-head-extended/recipe.json \
  --threads 3 --output artifacts/highscore/best-submission
```

The checkpoint's metrics and recipe are in `artifacts/highscore/union-head-extended/`. The two cache directories supply the frozen feature configurations used by the scorer.

## Evaluation and output

Masked ranking and validation playlists are disjoint from each other and from the playlists indexing title, popularity and track interactions. The mask proportions follow the six official scenarios. The validation report compares retrieval, LambdaRank and an equal-weight blend using macro NDCG@50, macro Recall@50 and their harmonic mean. Candidate recall measures how many hidden tracks were retrieved before ranking.

- `artifacts/submission_baseline.csv` is available as soon as all test candidates have been retrieved.
- `artifacts/submission.csv` uses the strongest ranking method on the validation split.
- `artifacts/metrics.json` contains the overall and per-scenario results and selected blend weight.
- `artifacts/ranker.txt` contains the fitted LightGBM booster.

Each submission uses the official `playlist_id,rank,track_id` header, with 50 distinct unseen catalog tracks for every playlist ID in the primary test shard. A standard 7,000-playlist shard produces 350,000 recommendation rows. [Deezer challenge documentation](https://hackdeezer.unaite.fr/info)
