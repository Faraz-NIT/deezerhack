# Complementary audio and collaborative retrieval

Meta's Mosaic study introduces cosine redundancy loss to encourage a fleet of specialist user embeddings to contribute additional information. This playlist experiment applies a related penalty to the correlation between a frozen teacher's scores and a specialist's scores over the same hard-negative songs. It is an adaptation of the redundancy principle. [Mosaic, RecSys 2026](https://doi.org/10.1145/3773078.3831897) · [Conference abstract](https://recsys.acm.org/recsys26/contributions/)

The specialist reads the frozen B+C playlist vector, collaborative and audio means for the observed tracks, their standard deviations, a recency-weighted mean, and the mask scenario. The 25-track random scenario uses equal weights for its position-dependent summary. An MLP produces a new 256-dimensional query for the two 128-dimensional song feature sets. Training adds this query's song logit to the original B+C logit. Both arms fit the same multi-positive contrastive loss on the same positives and teacher-mined negatives. The challenger also penalizes the positive part of the centered cosine correlation between the teacher's and specialist's negative scores, squared, with coefficient 0.65. Native encoder and item representations are frozen.

The training sampler takes 65,536 disjoint donor rows from the two existing independently masked fresh-view archives. Each archive includes the actual visible-only B+C hidden state, up to 12 positives and 128 negative tracks. All 110,000 original holdout aliases are excluded. The four training epochs alternate the two sampled views and use all nonempty seed scenarios. Title-only playlists retain the original R16 predictions. The saved donor IDs support direct verification of the exclusion.

For every retained seeded evaluation query, the experiment exhaustively scores all 8,249,131 eligible metadata tracks using each specialist alone, each specialist added to the native teacher, and the teacher alone. It removes visible songs before selecting the 120 best scores. The gallery search uses half-precision matrix multiplication. Equal scores at the cutoff can be ordered differently on other hardware. The release rule transfers the change in reciprocal rank from the native teacher to its specialist-augmented counterpart onto R16's top 120, operating on the full union of candidates. It may replace and reorder multiple tracks anywhere in the final 50. Each arm separately selects a blend strength using development rows 62,000–63,499. The remaining development rows, fixed and reserve compare with archived R16 and identical-strength controls. Those reporting panels have already been used in earlier experiments.

## Standalone supervision

The first trial's specialist received its gradients through the combined teacher-plus-specialist scores and only saw the teacher's hard negatives. On fixed validation its raw scores produced 371,557 distinct tracks. Only 27.4% of its recommendations occurred anywhere across the 110,000 original benchmark playlists, compared with 91.6% of native recommendations. The models already produced negative average correlation with the native teacher, leaving little overlap for the positive-correlation penalty to suppress. Each raw specialist found just one correct track on fixed and one on reserve. Both combined models selected an ensemble weight of zero. At the prespecified active blend of 0.45, the redundancy-penalized model gained 2,400 correct tracks and displaced 3,312 on fixed. [Raw outputs and metrics](run/metrics.json) · [Independent ranking and retrieval audit](run/independent_audit.json) · [Catalog coverage](run/catalog_coverage.json)

The second trial trains the specialist directly on an expanded bank of current-batch positives and 768 uniformly sampled catalog songs per batch, while retaining the original hard-negative objective at weight 0.2. Batch-positive sampling probabilities are estimated from the fit rows. Only sampled negatives receive an inclusion correction. Exact membership in each full training donor playlist recognizes additional relevant songs; visible seed songs are masked. A learned coefficient scales the item frequency prior computed strictly on the 65,536 training donors. At serving, the standalone scoring function matches this model's learned multimodal dot product and frequency bias. A separate fused source adds these scores to native scores at weight 0.35.

### Full-catalog retrieval in the second trial

| Seeded Recall@120 | Confirmation | Fixed | Reserve |
| --- | ---: | ---: | ---: |
| Native teacher | 0.26329 | 0.26235 | 0.26147 |
| Ordinary specialist | 0.13500 | 0.13897 | 0.13941 |
| Specialist with redundancy penalty | 0.13377 | 0.13868 | 0.13882 |
| Teacher plus ordinary specialist | 0.26201 | 0.26240 | 0.26049 |
| Teacher plus specialist with redundancy penalty | 0.26204 | 0.26222 | 0.26039 |

Training directly for standalone retrieval recovered considerable catalog coverage. The ordinary specialist found 17,518 hidden tracks absent from the teacher’s top 120 on fixed validation and 8,369 on reserve. The redundancy penalty yielded 17,506 on fixed and 8,405 on reserve. It reduced terminal mean negative-score correlation with the teacher from 0.221 to 0.216. Its marginal retrieval contribution was mixed across panels. [Training history](standalone_run/training.json) · [Candidate coverage and release metrics](standalone_run/metrics.json)

Both second-trial rank-transfer models again selected zero weight on development. At the predefined 0.45 blend, the redundancy-penalized policy gained 1,689 hidden tracks and displaced 1,916 on fixed, scoring 0.226569. On reserve it gained 870 and displaced 986, scoring 0.224240. The fixed and reserve R16 reference scores were 0.227868 and 0.225018. These retrieval sources would require a more selective downstream use to improve the challenge metric. Across the full 110,000-playlist archive, 96.3% of recommendations from the ordinary standalone retriever now appeared in at least one playlist. [Independent ranking and retrieval audit](standalone_run/independent_audit.json) · [Catalog coverage](standalone_run/catalog_coverage.json)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python3 -u specialist.py \
  --views /dev/shm/dz-fresh-r12-views-retry --donors 65536 --out run
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python3 -u specialist.py \
  --views /dev/shm/dz-fresh-r12-views-retry --donors 65536 --standalone --out standalone_run
python audit.py --run run --root /path/to/local/thunder_v2
python audit.py --run standalone_run --root /path/to/local/thunder_v2
```
