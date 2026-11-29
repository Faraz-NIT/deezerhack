# Replacing one R16 track with a seed-conditioned title recommendation

For playlists with a title and the first ten tracks, the existing title retriever finds songs missing from R16's first 120. The experiment asks whether the new song deserves one of the last eight places in the visible list of 50. Yang et al. show the importance of top-K truncation and propose a quantile-based softmax loss. This experiment takes inspiration from their cutoff analysis and directly estimates the signed utility of a particular exchange. [Yang et al., KDD 2025](https://arxiv.org/abs/2508.05673)

Each query can introduce at most one track from outside R16's top 120 at ranks 43 through 50. The incoming group includes up to four tracks each by seed-conditioned multilingual title support, the B+C song logit, and seed-centroid cosine, all drawn from the same title list. R16 scores, seed-track similarities, artist/album matches and title votes are observed for both tracks. Each playlist has equal total weight when fitting pair targets. The pointwise control uses the same incoming and incumbent candidates and learns each song's probability of being hidden, then picks the pair with the largest probability difference.

The pair regressor uses incoming features, incumbent features and their differences. Its target is the binary difference in hidden-track membership multiplied by the exact per-playlist Recall@50 and NDCG@50 change for that slot. The two components use the derivative of the harmonic mean at NDCG 0.25 and Recall 0.20, fixed before fitting. Tied outcomes have zero utility. The models use shallow gradient-boosted trees with a fixed training schedule.

Zhang found that evaluating every ranker on an anchor's candidate list can change model selection when the deployed pipelines use different retrieval sources. Here the parent retains its exact ranking, and each challenger is allowed to introduce a title recommendation from beyond the parent’s 120. A full-pipeline score captures both the incoming and displaced track. [Zhang, RecSys 2026](https://doi.org/10.1145/3773078.3831829)

Fit uses eligible rows 60,000–61,999 and 70,000–79,999. One in five is held out to estimate percentiles of the highest-scoring swap. A separate 1,500-playlist selection panel chooses how often to swap, including the option to retain every incumbent. Reporting uses the next 1,500 confirmation playlists, 10,000 fixed, and 5,000 reserve. The .20 coverage policy is also evaluated regardless of selection to reveal what happens when the scorer is activated. All 110,000 masked playlist aliases are excluded from title-vote donors. The historic frozen multilingual encoder previously used fixed validation during its development, and these reporting panels have been used in earlier rounds.

The corroboration variant adds donor counts for candidates that share at least one, two, three or four observed seeds with the same playlist. It calculates popularity-relative lift from each count and adds a rarity-weighted sum of seed evidence. These extra features use full donor playlists after excluding all 110,000 masked aliases. Both scorers receive the same features. The independently selected models and the matched-coverage comparisons use the same training and reporting pipeline as the first trial.

## Results

The first trial trained on 392,184 exchanges for 4,654 playlists. Of those exchanges, 48,662 would have changed the number of correct tracks. Another 1,151 queries supplied the score thresholds. Development selected abstention for both models. When the pairwise scorer activated at a nominal 20% of eligible queries, it replaced 929 tracks on fixed validation, gaining 28 hits and displacing 75. It gained 18 and displaced 39 on reserve. The real title candidates in this experiment had too little precision to cover the cost of the displaced tracks. [Full metrics](run/metrics.json) · [Independent raw-label audit](run/independent_audit.json)

With higher-order donor evidence, the pairwise model selected the nominal 20% policy. On fixed validation it introduced 872 tracks, recovered 19 hits and removed 45, for a score of 0.227812. On reserve it gained 14 and displaced 27, reaching 0.224956. Confirmation gained four and displaced six, scoring 0.232453. The pointwise control again selected abstention. At matched nominal coverage, the pointwise control yielded 0.227827 on fixed and 0.225023 on reserve. The donor evidence did not produce a consistent improvement over R16. [Donor-support metrics](support/metrics.json) · [Independent audit](support/independent_audit.json)

An optimistic upper bound allows any missing hidden song to replace the earliest incorrect track among ranks 43 through 50 on every qualifying playlist. On fixed validation, 4,822 substitutions would raise the harmonic score from 0.227868 to 0.250926. On reserve, 2,384 substitutions would raise 0.225018 to 0.248322. A route to 0.26 on these panels needs changes beyond a single boundary slot in this scenario. [Oracle computation](ceiling.py) · [Ceilings across the three panels](ceiling.json)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 python3 -u title_boundary.py --out run
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 python3 -u title_boundary.py --donor-support --out support
python3 audit.py --run run --holdout ~/dz/proc/holdout.npz --reference /dev/shm/deezer_recsys25/title/seeded
python3 audit.py --run support --holdout ~/dz/proc/holdout.npz --reference /dev/shm/deezer_recsys25/title/seeded
```
