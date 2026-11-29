# Distilled ranking over competing playlist retrieval sources

Taobao's NextGen feeds upstream rank scores into the item representation and final selection, then learns incremental gains using list context. This trial adapts the residual-scoring idea. It trains a small slate encoder for playlist continuation, with hidden-track membership as supervision. [NextGen, RecSys 2026](https://doi.org/10.1145/3773078.3831881) · [Conference abstract](https://recsys.acm.org/recsys26/posters-2/)

Each seeded playlist’s candidate set is the union of R16’s first 120, the native retrieval model’s first 120 across the catalog, and the first 120 from the ordinary standalone audio/collaborative specialist. The two retrievers consider all 8,249,131 eligible songs. Every candidate is rescored by both sources, including track-level native dot product and bias, specialist collaborative and audio contributions, and its frequency bias. Additional inputs include ranks and membership from all three sources, normalized within-list logits, seed similarities, artist/album agreement, and popularity.

The itemwise control uses two feed-forward blocks. The challenger replaces its second copy of each item representation with a soft mixture of four pooled list representations. A candidate can thereby use competing candidates' information during scoring. Both networks add a learned residual to the same archived R16 log-rank prior. They optimize multi-positive listwise cross-entropy and a soft distillation target from the prior with weight 0.18. Either model can admit a candidate beyond the first 120 or reorder any number of the 50 output positions. Title-only playlists retain R16.

The train rows are 60,000–61,999 and 73,000–75,999. The models choose their blend on 62,000–63,499. Reporting uses 63,500–64,999 for confirmation, 0–9,999 for fixed, 65,000–69,999 for reserve, and 76,000–79,999 as separate replication. The replication rows are held out from this ranker's fit and selection. Some previous project experiments evaluated these original rows. The specialist is frozen throughout; its own 65,536 source training playlists exclude all 110,000 original masked evaluation aliases.

A diagnostic using the true hidden labels starts from R16's top 50 and the native retriever's top 120. Perfect ordering of this pool would give a fixed score of 0.3391. Adding the ordinary specialist's top 120 yields 15,063 additional correct top-50 selections and raises the ideal score to 0.3694. Reserve rises from 0.3395 to 0.3696. Both diagnostic pools omit R16 ranks 51–120, which the actual trained ranker can also use. [Diagnostic calculation](candidate_ceiling.py) · [Results](candidate_ceiling.json)

Both models selected a full-strength residual on development, where the context ranker increased the score from 0.222273 to 0.222865. On every reporting panel, the selected models underperformed R16. All 50 final recommendations per playlist still came from R16's original 120 tracks. The new retriever increased the number of accessible true songs, while residual training against an R16 rank prior concentrated actual changes among its incumbent candidates. [Ranking results and admissions](run/metrics.json) · [Model-selection record](run/lock.json)

| Panel | R16 | Itemwise ranker | List-context ranker | Context gains / displacements |
| --- | ---: | ---: | ---: | ---: |
| Confirmation | 0.232519 | 0.230900 | 0.230880 | 302 / 381 |
| Fixed | 0.227868 | 0.227117 | 0.227076 | 2,148 / 2,466 |
| Reserve | 0.225018 | 0.224436 | 0.224351 | 1,124 / 1,212 |
| Separate replication | 0.227038 | 0.226276 | 0.226066 | 839 / 933 |

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python3 -u ranker.py --out run
python audit.py --run run --root /path/to/local/thunder_v2
```
