# Thunder Compute playlist continuation

The `v3t3` model scored **0.22282496** on the fixed 10,000-playlist validation set. Its test-scenario-weighted NDCG@50 was **0.24990200** and Recall@50 was **0.20104194**. The archived run produced 350,000 predictions for 7,000 test playlists and logged zero popularity fills. The score is from local validation.

## Replay the archived model locally

Install Python 3.11 or newer with NumPy, PyArrow and XGBoost. The archived booster was saved by XGBoost **3.4.1**. Run this from the repository root after the artifacts listed below have been copied into `thunder_v2/dz/`.

```text
python thunder_v2/tools/replay_v3t3.py --root thunder_v2/dz --output thunder_v2/submission_v3t3.csv --expected-sha256 d4987315d24ebbdd8809e989393d0543ee519badf939d7a7a72a59627f41cf7c
```

You can also pass `--verify-against thunder_v2/dz/sub/v3t3.csv` to compare directly with the archived CSV. The program scores on CPU and reads the cached matrices in batches of 256 queries with four threads by default. The output defaults to `dz/sub/v3t3_replay.csv` under `thunder_v2/`. The checksum is verified before publishing the output.

The [replay program](tools/replay_v3t3.py) assembles FP32 features in the saved order, treats infinities as missing values, and picks the 300 highest `xenc2_z` candidates for each playlist. It applies the saved booster through zero-based `best_iteration=175` inclusive, using **176 boosting rounds**. It preserves the original array sort behavior for ties. The catalog and test seed arrays supply the original string IDs and verify that each playlist receives 50 distinct, unseen tracks.

| Path under `thunder_v2/dz/` | Contents |
| --- | --- |
| `feat/v3+cooc+nn+ver+seqsc+xenc+xenc2+prf+nn2+nn2s+dnn+dhy_t3_r3.json` | Trained XGBoost booster |
| `feat/v3_test_cand.npy` | `[7000, 600]` candidate catalog indices in original row order |
| `feat/v3_test_X.npy`, `feat/v3_features.json` | Base test feature matrix and ordered column names |
| `feat/v3_test_<block>.npy`, `feat/v3_<block>_features.json` | One pair per extra block listed below |
| `proc/track_ids.parquet`, `proc/test_meta.parquet` | Catalog and official test playlist ID mapping |
| `proc/test_indptr.npy`, `proc/test_indices.npy` | Visible seed tracks as CSR offsets and catalog indices |
| `feat/item_stats.npz` | Background track frequencies for the original fallback |
| `sub/v3t3.csv` | Archived reference for byte-for-byte verification |

## GPU build order

The source layout under `thunder_v2/dz/` mirrors the original `~/dz/` tree. For an end-to-end rebuild, use Linux with CUDA-enabled PyTorch and XGBoost, plus NumPy, PyArrow, SciPy, pandas and Hugging Face Transformers. The title model uses `intfloat/multilingual-e5-base`. The original GPU had an A100 with 80 GB of VRAM and 94 GB of host RAM. Several original scripts construct paths from `~/dz/`, and the preprocessing scripts use `/home/ubuntu/dz/`. Run them against that layout or update the paths as a set. Holdout feature arrays and neural embeddings take substantially more disk than CPU replay inputs.

### 1. Prepare data and freeze the split

Place the original Parquet release under `~/dz/dataset/` with `tracks/`, `playlists/train/`, `playlists/test-input/` and `embeddings-audio/`. `code/prep.py --audio` writes the encoded catalog, track metadata, compact playlist CSR arrays and the quantized collaborative and audio data to `proc/`. Run `code/split.py` on the prepared tables. The prep-side `audio_pca.py` uses the quantized audio arrays to write `proc/audio_pca128.npy` and `proc/audio_has.npy`. The GPU cross-encoder consumes the 128-dimensional PCA array.

```bash
cd ~/dz/code
python prep.py --audio
python split.py
# Run the prep-side script after making it available in this code directory.
python audio_pca.py
```

Preserve the original dataset, row order and `proc/holdout.npz` for a faithful rebuild. The encoder assigns integer IDs using sorted shard paths and their stored row order. The split samples 110,000 original training playlists with NumPy seed `20261128`. It masks rows using six test scenario shapes and falls back to a shorter scenario for shorter playlists. Twenty-five randomly sampled tracks retain their original order. The pipeline uses the original 7,000-row test input and scenario codes derived from visible seed count and title availability.

Use holdout rows `[0, 10000)` for validation and `[10000, 110000)` for supervised ranking. Keep all 110,000 original playlist rows out of the collaborative retrieval graph, graph-derived item statistics and two-tower training. Dense-neighbor scoring also masks them when querying the exported playlist embeddings. When training the ranker, use cross-encoder scores for each ranking row from a fold that excluded that row. Validation and test features average fold models. The official scenario weights are `702, 682, 710, 722, 3500, 684` divided by 7,000 in `code/common.py`. Compute the harmonic mean after combining the per-scenario NDCG and Recall means.

### 2. Generate source candidates and build v3

Run the playlist-neighbor variants and query statistics, and generate the sequence/metadata sources from the saved parameter files.

```bash
cd ~/dz/code
python knn_src.py knnA,knnB,knnC,knnS,knnL,knnT,knnT2 500
python knn3.py qf
bash ~/dz/seq/run_all.sh
```

The `nn` candidate source and feature block use the **run1** two-tower checkpoint, originally exported from `nn/run1/last.pt` into `nn/out/`. The `nn/out/` snapshot has the matching `train.py`, `infer.py` and `nnlib.py`. From that directory, `python train.py --name run1 --minutes 32 --elr 0.003 --eval_min 5` matches the recorded training arguments. The fit is time-limited, so use the archived `nn/out/model.pt` for an exact replay of the retriever weights. To regenerate the source arrays in a separate directory, use `python infer.py --ckpt model.pt --out "$HOME/dz/nn/out-rebuild"` from `~/dz/nn/out`.

The `title` source uses fuzzy title k-NN with fine-tuned multilingual-e5-base embeddings and an artist-name match. `title/ft.py` trains the title encoder. `title/art.py ... gen <outdir> '<artist JSON>'` generates the final title lists using the artist parameters in `title/out/metrics.json`.

`code/build.py v3 600` accepts each source as `name=prefix[:limit]` and a query-statistics entry `qf=$HOME/dz/src/qf`. It fuses the candidate lists with reciprocal rank `1 / (60 + zero_based_rank)`. Source files use `<prefix>_<holdout|test>_<ix|sc>.npy`. Pass sources in the order recorded in `feat/v3_features.json`: `knnA`, `knnB`, `knnC`, `knnS`, `knnL`, `knnT`, `knnT2`, `fwd`, `sym`, `meta`, `title`, `nn`, `ease`, `fwdonly`, `artcf`. The KNN prefixes live under `src/` and the item-source prefixes under `seq/out/`. Stage the native `title/out/` and `nn/out/` lists under source prefixes such as `src/title` and `src/nn` because their native names start at `holdout_ix.npy` or `test_ix.npy`. The original per-source `build.py` arguments are absent from the handoff, so use the saved v3 candidates and feature arrays for byte-for-byte reproduction.

### 3. Add features on the fixed slate

The v3 candidate rows stay fixed while the later models supply scores. Original feature blocks use FP16 arrays shaped `[Q, 600, width]`. Keep this concatenation order for `rank3.py`.

| Block | Width | Producer or source |
| --- | ---: | --- |
| `X` | 86 | `code/build.py` attaches source scores and ranks, RRF, background counts, seed match and query statistics |
| `cooc` | 17 | `code/cooc.py v3 1000` |
| `nn` | 3 | `code/nnfeat.py v3`, using `nn/out/` |
| `ver` | 8 | `code/ver.py v3`, using normalized track title and artist |
| `seqsc` | 16 | `seq/cs_run.py` and `seq/cs_assemble.py`. The final columns cover raw and relative scores for `fwd,sym,fwdonly,meta,artcf,ease,wrmf,ease60`. |
| `xenc` | 2 | Two-fold cross-encoder v1 logits and within-playlist z-scores |
| `xenc2` | 2 | Five-fold cross-encoder `x2a` logits and within-playlist z-scores |
| `prf` | 3 | Playlist-neighbor feedback from the first-stage ranker |
| `nn2` | 3 | Two-tower dot products from `nn/out_v2/` |
| `nn2s`, `dnn`, `dhy` | 3 each | `code/src2block.py` attaches top-list scores and ranks from the second retriever and the dense and hybrid playlist neighbors |

Finish `seqsc` before training `xenc2`. In `~/dz/seq`, run `python cs_run.py v3 fwd,sym,fwdonly,meta,artcf,ease`, then use `seq/job2.sh` for the saved WRMF configuration, EASE-60k candidate scores and final assembly. `cs_assemble.py` applies the score scales tracked in `seq/cs/v3_scales.json`.

Build the feedback scores from the original first stage. It trains on `[60000, 110000)` and provides out-of-sample scores for `[0, 60000)` and test. Keep the final ranker's train window inside those scored rows.

```bash
cd ~/dz/code
python cooc.py v3 1000
python nnfeat.py v3
python ver.py v3
python stage1.py v3 cooc,nn,ver 60000 110000 450
python prf.py src prf '{"k":20,"lam":0.6,"rho":0.95}'
python src2block.py v3 prf "$HOME/dz/src/prf"
```

The later retriever concatenates **runB and runC** into 512-dimensional embeddings. `nn/out_v2/metrics.json` records the training arguments. `nn/infer.py` exports `item_emb.npy`, `item_bias.npy`, query vectors and top-500 lists from the two checkpoints. `nn/embed_pl.py` exports the training playlist embeddings in the same space.

```bash
cd ~/dz/nn
python infer.py --ckpt runB/last.pt runC/last.pt --out "$HOME/dz/nn/out_v2"
python embed_pl.py --ckpt runB/last.pt runC/last.pt --out "$HOME/dz/nn/out_v2"
```

`code/job_t1.sh` records the `nn2`/`nn2s` block commands and two `dense_knn.py` configurations, and ends with the resulting `dnn`/`dhy` source lists. `code/job_t2.sh` maps those lists to the existing v3 candidates. `nn2s` expects the second retriever lists under the `src/nn2` prefix.

Train the two cross-encoders on the fixed v3 slates. The v1 log records eight epochs for two folds. The five-fold configuration below follows the `x2a` training log and writes the two `xenc2` columns to `feat/`.

```bash
cd ~/dz/xenc
python xenc_v1.py v3 all --epochs 8
python xenc.py v3 all --run x2a --nfold 5 --seeds 0 --par 2 --block xenc2 --write 1 \
  --embdir "$HOME/dz/nn/out_v2/" --embkey v2 --blocks X,cooc,nn,ver,seqsc \
  --audio 1 --entdim 0 --qdot 1 --epochs 3
```

### 4. Fit and export the historical v3t3 model

This is the command recorded in the handoff. It reads all 149 feature columns, uses holdout train rows `[10000, 50000)`, and early-stops using rows `[0, 10000)`. The local validation metric therefore also reflects iteration selection.

```bash
cd ~/dz/code
python rank3.py v3 cooc,nn,ver,seqsc,xenc,xenc2,prf,nn2,nn2s,dnn,dhy \
  10000 50000 1200 --topk xenc2_z:300 --name _t3 --submit v3t3
```

The final fit uses XGBoost `rank:ndcg`, GPU `hist`, learning rate 0.08, depth 8, minimum child weight 20, subsample 0.8, column sample 0.7, `max_bin=128`, and top-k LambdaRank with 16 pairs per sample. The run logged **289 seconds** through quantile matrix construction and **502 seconds** elapsed through training, at best iteration 175. Test scoring and export followed. The unfiltered 100,000-query run had previously exhausted host RAM.

## Checkpoints and derived files

- The saved booster and `nn/out/model.pt`, `nn/out_v2/model_0.pt`, `nn/out_v2/model_1.pt`, `xenc/v3_main_A.pt`, `xenc/v3_main_B.pt` and `xenc/v3_x2a_f0of5_s0.pt` through `v3_x2a_f4of5_s0.pt` are trained artifacts. The final ranker uses the cached outputs of the neural models for CPU replay.
- Retrieval lists, feature blocks, neural embedding tables, per-fold logits, and ranked candidate/score arrays are derived artifacts. Save their corresponding column schemas and original row-aligned identifiers. `proc/holdout.npz` and the optional `_val_cand.npy`/`_val_pred.npy` exports support audit of the recorded validation score.
- `nn/out_mm/model.pt` is the later multimodal retriever checkpoint. Its exported vectors and the `prf2`, `sco`, `sknn` and `xenc3` experiments are separate from the archived v3t3 feature list.
