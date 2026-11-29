# Valuing training-playlist neighbors

Kersbergen et al. use Data Shapley estimates to identify and inspect harmful examples in neighborhood recommenders. This implementation evaluates an accuracy-focused adaptation on Deezer. It predicts whether an individual donor playlist will help R16, taking into account the other playlists retrieved for that query. [RecSys 2025 paper](https://deem.berlin/pdf/illoominate-cr.pdf)

Each query retrieves its six closest eligible playlists in the frozen playlist embedding space. The gallery excludes all 110,000 archived holdout identities. The training game includes all 64 donor coalitions and measures the effect of their binary track votes on the R16 top 120. Its utility is 0.4 × NDCG@50 + 0.6 × Recall@50. Exact enumeration makes the Shapley efficiency identity directly checkable on every training playlist.

The 6,000 training queries occupy positions 70,000–75,999. A tree regressor predicts each donor's marginal contribution from its similarity, track overlap, position, agreement with other retrieved donors, and query scenario. A donor-ID adjustment shrinks toward zero for rare neighbors. At inference, the trained system requires visible query inputs only. Calibration uses rows 62,000–63,499 to choose between adding the reliability-weighted votes directly and adding the difference from ordinary votes. Both settings allow zero weight. Fixed, reserve and confirmation use the locked setting. The controls include ordinary votes and a permutation of the learned donor weights within each playlist.

The authors' KMC-Shapley algorithm estimates values across a neighborhood recommender’s training collection. This pilot measures exact values in a six-neighbor game and generalizes them across queries with a learned weighting model. It leaves the underlying donor data intact.

Run `shapley_donors.py --out /dev/shm/deezer_recsys25/donor` on the existing Thunder data root, with `../library` and the [R16 head replay](../../public_recall_resume/head_fusion/r16_frozen_head_fusion.py) importable. The [independent evaluator](../library/audit.py) checks the ranked outputs against the original hidden-track and seed sets.

The training set supplied 33,392 distinct donor identities. Of 36,000 query–donor valuations, 27,070 were nonzero. About 13.4% of donor occurrences on fixed and reserve had an identity encountered during fitting. Development selected a direct vote correction of 0.005. Each paired score-change interval included zero. [Locked choice and controls](metrics.json) · [Independent paired audit](independent_audit.json)

| Panel | R16 | Shapley-weighted voting | Correct tracks gained / displaced |
| --- | ---: | ---: | ---: |
| Confirmation | 0.232519 | 0.232514 | 5 / 3 |
| Fixed | 0.227868 | 0.227819 | 43 / 52 |
| Reserve | 0.225018 | 0.225050 | 24 / 18 |
