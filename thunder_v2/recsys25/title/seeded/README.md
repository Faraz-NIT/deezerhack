# Seed-conditioned title retrieval

This experiment targets playlists with a title and the first ten tracks, the setting for 3,500 of the 7,000 official test playlists. All other playlists retain their archived R16 recommendations. The first ten visible tracks define a collaborative embedding centroid. The raw inputs and hidden tracks come from the original published split.

Each title retrieves 24 similar donor titles. Each donor contributes its 96 most frequent tracks. The frozen variant uses multilingual E5 title similarity. The adapted variant also uses the distribution over 196 content themes estimated by the previously trained title classifier. Both variants additionally weight a donor vote by agreement between the visible seed centroid and the donor title's empirical content centroid. The agreement weight approaches one for donor titles represented by very few sampled playlists. Independent estimates of raw and seed-conditioned Recall@100 distinguish the contribution of the visible tracks from that of the title adapter.

Two matched gradient-boosted rankers share native R16 ranks and scores, B+C logits, popularity, seed–track similarities, artist and album matches and frozen seed-conditioned donor votes. Only the adapted ranker gains the additional donor votes, 100 resulting candidates, and song similarity to a theme profile formed from the geometric mean of the seed-based and title-based topic probabilities. Already visible songs are excluded from both new sources.

The rankers fit on a deterministic random sample of at most 3,000 qualifying playlists from original rows 60,000–61,999 and 70,000–79,999. The disjoint selection rows are 62,000–63,499. Both models have the same boosting settings and select their blend independently from the same seven values, including unchanged R16. The result files also include a frozen control at exactly the adapted strength and an active diagnostic at 0.025. Each reporting panel records the harmonic mean both across all six scenarios with the official mixture and separately for title plus ten.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 python joint/seeded.py \
  --training seed_train.npz --model result/topic_adapter.pt --out seeded
python audit.py --folder seeded --holdout ~/dz/proc/holdout.npz
```

## Held-out results

Standalone source recall at 100 averages each playlist's share of hidden tracks recovered. The final-score columns report the competition metric over all six scenarios.

| Panel | Frozen title | Frozen title + seeds | Learned title themes + seeds | R16 final score | Frozen ranker at selected 0.025 | Theme ranker at selected zero |
|---|---:|---:|---:|---:|---:|---:|
| Confirmation | 0.085878 | 0.088347 | 0.084939 | 0.232519 | 0.232524 | 0.232519 |
| Fixed | 0.080698 | 0.085598 | 0.085344 | 0.227868 | 0.227809 | 0.227868 |
| Reserve | 0.079876 | 0.084621 | 0.084645 | 0.225018 | 0.224956 | 0.225018 |

On fixed, conditioning the plain title retriever on visible seeds recovered 1,286 additional hidden-track occurrences in the source's top 100. Its count of correct songs outside R16's existing top 120 rose from 4,428 to 4,890. The learned theme source returned 4,997 correct songs beyond the same boundary. At the selected frozen blend, no outside song entered the final top 50. Reordering the native candidates gained 59 correct memberships and displaced 72 on fixed, then gained 18 and displaced 30 on reserve. The learned theme variant returned the original ranking at the strength selected on development. The evidence supports using seed agreement when constructing a candidate source. The deployed ranking remains R16.
