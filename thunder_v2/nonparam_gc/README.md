# NonParamGC on Deezer playlist continuation

This pilot reranks the exact 120 candidates retained by the released R16 scorer and asks whether the top 50 improve. It reuses the frozen B+C two-tower scorer to evaluate new playlist/track combinations. All development, fixed and reserve playlist identities are excluded from the neighbor graph. Each query supplies only its visible seeds.

1. Build a binary playlist–track matrix `X` from the 890,000 donor playlists and eligible metadata tracks. The degree of each node is its row sum in the two-hop graph, including the diagonal. The item row sums equal `X.T @ playlist_lengths`. Playlist row sums equal `X @ track_frequencies`.
2. For each track in the R16 candidate lists, accumulate its two-hop common-donor counts over the full catalog. Rank candidate neighbors by common count divided by the square root of the neighbor's two-hop degree. The query-side degree factor is constant within a row. Fold each new playlist's visible incidence into the playlist graph to find its corresponding two best playlist neighbors. The C++ kernel computes only the rows needed for this experiment.
3. Take the two top playlists and the two top tracks. Normalize each row by its largest similarity. For second-neighbor ratios `a` and `b`, the four normalized aggregation weights are `(3-a-b-ab, b, a, ab)/3`, in the order `00, 01, 10, 11`. The first pair is the strongest graph pair. A separate control explicitly anchors the original query and original track. Unsupported nodes fall back to self.
4. Compute four frozen B+C logits, each equal to the query–track dot product plus track bias. The primary arm combines their sigmoid probabilities. It evaluates `sigmoid(z)-1 = -sigmoid(-z)` in double precision to preserve rankings for high positive logits. An assertion checks that the vanilla probability and vanilla logit return the same base top 50. Matched controls compare raw logits, each side of the graph and the original-pair anchor.
5. Add the graph-minus-original score difference to R16 after scaling within each playlist. Select the blend weight, including zero, using the challenge harmonic score on original rows 62,000–63,499. Freeze it for the next 1,500 rows, the 10,000-playlist fixed panel and the 5,000-playlist reserve.

The published algorithm targets a frozen ranking model. B+C provides scores for arbitrary donor/track combinations in this pipeline. The interaction matrix, masked-playlist fold-in and transfer to the R16 scores are adaptations for this challenge. The graph construction follows the paper's inverse-square-root degree normalization and maximum-weight rescaling. [Paper](https://doi.org/10.1145/3705328.3748058) · [Authors' implementation](https://github.com/zyouyang/RecSys2025_NonParamGC)

## Replaying

Use the project Linux environment with NumPy, SciPy and its existing R16 evaluation dependencies. The C++ compiler must support OpenMP. Make `thunder_v2/tools` and `thunder_v2/public_recall_resume/head_fusion` importable in Python, or use their equivalent paths on Thunder. Keep `trial.py` and `two_hop.cpp` together. The archived model/data root defaults to `~/dz`.

```bash
OPENBLAS_NUM_THREADS=1 python3 trial.py \
  --reserve /dev/shm/deezer_native_aligned_reserve_r13/reserve_65000_70000.npz \
  --out /dev/shm/nonparamgc_replay --threads 8
python3 audit.py --out /dev/shm/nonparamgc_replay --holdout ~/dz/proc/holdout.npz
```

The output directory must be new. The optional `--reuse-items item_nbrs.npz` reuses the saved item neighbors after checking their candidate roster. Supplying `--platt SLOPE INTERCEPT` adds a separately labeled calibrated-probability diagnostic at weight 0.025. Its parameters must come from a disjoint calibration roster. The primary comparison is independent of those parameters.

## Results on the released R16 ranking

The first 1,500 development playlists selected a graph correction weight of 0.025. The next 1,500 playlists, the 10,000 fixed playlists and the 5,000 reserve playlists all favored the incumbent on the challenge metric.

| Panel | R16 | R16 with NonParamGC | Correct tracks gained / displaced |
| --- | ---: | ---: | ---: |
| Confirmation | 0.232519 | 0.231111 | 215 / 260 |
| Fixed | 0.227868 | 0.227275 | 1,462 / 1,600 |
| Reserve | 0.225018 | 0.224502 | 727 / 802 |

For the calibrated variant, `calibrate_native.py` used 240,000 candidate scores from 2,000 earlier development playlists with indices 60,000–61,999. This variant improved reserve by 0.000160 and lost on both confirmation and fixed. A separate single-sided control smoothed each track's actual R16 score wherever R16 had scored its neighbor in the same top 120. On fixed validation this covered 44.0% of candidate positions and gained 41 correct tracks while displacing 48. [Full experiment](metrics.json) · [Probability calibration](calibration.json) · [Direct R16 control](r16_items/metrics.json)

The direct R16 control reads the rankings saved by adding `--export-heads` to the main command.

```bash
python3 r16_item_scores.py --proc ~/dz/proc \
  --graph /dev/shm/nonparamgc_replay/item_nbrs.npz \
  --heads /dev/shm/nonparamgc_replay/heads --out /dev/shm/nonparamgc_replay/r16_items
```
