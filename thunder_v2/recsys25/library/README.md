# Calibrated popularity on playlist continuation

Forster et al. rerank recommendations by balancing relevance with agreement between a user's history and the popularity distribution of the recommended list. Their experiments concern points of interest. The Deezer adaptation uses the visible part of a playlist and evaluates the challenge’s harmonic mean of NDCG@50 and Recall@50. [RecSys 2025 paper](https://arxiv.org/abs/2507.03503)

The code builds a binary playlist–track matrix from 890,000 complete training playlists outside the archived holdout. A track's popularity equals the number of those playlists containing it. Two prespecified partitions use the 20th and 80th percentiles by catalog tracks or by donor interactions. The latter gives higher resolution among tracks commonly encountered in playlists. Frequency ties stay in the same bucket.

For each seed-bearing playlist, the algorithm greedily selects 50 of the original R16 top 120. At each position it maximizes the weighted difference between the partial list's mean normalized R16 relevance and its Jensen–Shannon divergence from the seed profile. The best remaining track in each of the three buckets suffices for the exact greedy decision. Title-only queries retain the original ranking. Controls use the donor-wide popularity distribution or shuffle seed profiles within the same scenario.

The first 1,500 development playlists select the partition and calibration weight, including zero. Confirmation, fixed and reserve scores use the frozen choice. The labeled active diagnostic uses the best nonzero option from that same development grid.

```bash
python3 calibrated_popularity.py --proc ~/dz/proc \
  --heads /dev/shm/deezer_nonparam_gc/heads --out /dev/shm/deezer_recsys25/library
```

The input score arrays contain the exact R16 top 120 in their released order. They can be reconstructed with the earlier [R16 replay](../../nonparam_gc/README.md). Run `audit.py` against the saved predictions and the original `holdout.npz` to verify catalog eligibility, seeds, scores, track additions, track displacements and paired intervals.

## Outcome

Development selected the item-count quantiles and a calibration weight of 0.025. Fixed seed-to-recommendation divergence improved from 0.06220 to 0.05959 bits. The harmonic score fell on each of the three frozen evaluation panels. The confidence interval for each individual score change crossed zero. [Full comparison and controls](metrics.json) · [Independent paired audit](independent_audit.json)

| Panel | R16 | Calibrated popularity | Correct tracks gained / displaced |
| --- | ---: | ---: | ---: |
| Confirmation | 0.232519 | 0.232413 | 12 / 21 |
| Fixed | 0.227868 | 0.227839 | 94 / 103 |
| Reserve | 0.225018 | 0.224928 | 46 / 56 |
