# Scoring pair and trigger proposals outside the original v3 candidate pool

The released xenc2 and xenc3 checkpoints consume per-candidate feature rows that were recorded against v3's original 600 tracks per playlist. Their inputs include target attention over the seed tracks, item and title vectors, and separate tabular information from upstream recommenders. The saved out-of-fold logits are aligned by candidate position. A track absent from v3 has no corresponding tabular row or archived logit.

For xenc2 the 130 tabular features comprise 86 base features, 17 co-occurrence features, three neural scores, eight version-group features and 16 sequence scores. Among the base values are the score, within-source normalized score and rank from 15 retrievers, along with fused rank, number of contributing sources, seed/metadata statistics and seven query features. xenc3 additionally uses the nn2s, nn2, dnn, dhy, prf2, sco and sknn blocks and normalizes tabular features within the candidate list. Raw song embeddings and metadata cannot supply that upstream candidate membership, the source scores or their list-relative ranks. Exact extrapolation would require reconstructing those feature generators and specifying how to normalize a changed slate. [Archived feature names](../../dz/feat/v3_features.json) · [Deployed configuration](../../dz/xenc/STATUS.md) · [Original forward pass](../../dz/xenc/xenc.py)

The no-tabular ablation reached 0.19525 in its archived validation experiment. Its configuration set `valonly=1`; that training path wrote validation predictions and metrics and skipped saving model weights. The preserved Thunder directory contains the metrics and log. Fold 0 also trained on the second half of the masked roster, which overlaps the current reserve and replication sets. Its historical score does not establish performance on these reporting rows. [Ablation configuration](../../dz/xenc/v3_n_notab_f0of2_s0_metrics.json)

## Frozen candidate-aware adaptation

The R10 `expanded_attention` checkpoint uses seed-conditioned attention, frozen B+C track and playlist embeddings, track bias, frequency and cosine features. Its normalized native score uses the strongest and 50th native score in the candidate roster. It can score real arbitrary tracks after supplying the entire new roster. The original R10 experiment trained on windows 10,000–49,999 and 80,000–109,999, disjoint from all training and reporting rows used here. Restoring weights includes checking the training-roster digest and independently replaying the archived R10 proposal scores. This model supplies a separate score from xenc2/xenc3. Earlier trials scored different item pools drawn from native and multimodal retrieval. This trial restricts all new candidates to pair/trigger proposals outside v3's 600. [Frozen scorer implementation](../../tools/outsider_attention_reranker.py)

Each playlist retains R16’s candidate list, with these outside tracks appended to compute normalization. The treatment and missing-feature controls have equal candidates and share metadata features, original R16 information, source ranks and normalized native scores. Both receive the attention score for incumbent tracks. Only the treatment sees attention scores, combined logits and the corresponding differences from the rank-50 reference on genuine outsiders. A gradient-boosted classifier learns track relevance. Separate Platt calibrations for incumbents and outsiders are fitted on reserved original playlist rows, which also establish candidate thresholds. A separate development panel chooses the threshold. Inference can exchange up to four outsiders for low-scoring incumbents at ranks 39–50. Every other position retains its original R16 value.

```bash
python3 replay.py --out replay
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python3 experiment.py \
  --proof /dev/shm/dz-outsider-r10-proposals/validation.npz --out run
python3 audit.py --run run --v3 ~/dz/feat/v3_holdout_cand.npy \
  --holdout ~/dz/proc/holdout.npz --sources /dev/shm/deezer_recent_round/cf/source_run
```
