# Conditional song-triplet counts

Shang and Goto use recurring triplets to augment short news and retail sessions. Their results motivated a narrower question for playlist completion. Given a candidate song and two visible songs, does their joint occurrence add information beyond all three pairwise associations? Our experiment scores existing Deezer candidates using unordered playlist membership. [Primary research](https://doi.org/10.1080/18824889.2025.2547442)

All 110,000 archived holdout playlists are excluded from the donor corpus. Each remaining playlist contributes at most one count per song. For each query, the method selects up to six seed pairs appearing together in at least three donors. Selection combines support and cosine-normalized pair frequency and uses only visible tracks.

For each eligible seed pair and candidate, the scorer counts the eight presence/absence combinations over donors. A log-linear model holding all three pairwise margins fixed gives the expected frequency of the triple under zero three-way interaction. The matched controls use the observed conditional frequency and this expected frequency separately. The primary correction is the difference of their smoothed log scores. All three methods share the pairs, donor corpus, R16 top-120 candidates and per-query scale. This trial cannot introduce songs beyond those 120.

Rows 62,000 through 63,499 select a single correction strength including zero. Rows 63,500 through 64,999 are the confirmation panel. The full 10,000 fixed and 5,000 reserve playlists evaluate the selected strength. If selection chooses zero, a predeclared 0.015 diagnostic shows the direction of an active intervention. Reported scores apply the six official scenario weights before the harmonic mean. The independent check verifies the archived R16 predictions, computes scored placements from the raw hidden tracks, and uses 1,000 paired, scenario-stratified bootstrap replicates.

Run the experiment on Thunder with the existing project data and frozen broad rankings.

```bash
OPENBLAS_NUM_THREADS=1 python3 experiment.py --threads 5 --out run
```

Run the independent check locally after copying the generated rankings and metrics into the output folder.

```powershell
python thunder_v2/recent_round/cf/audit.py --project thunder_v2 --out thunder_v2/recent_round/cf/run
```

## Candidate expansion

The separate expansion experiment permits one new recommendation per playlist at rank 50. Up to three supported seed pairs retrieve tracks from donors sampled across the 890,000 training playlists. One source votes using donors containing both seed tracks. Its control uses an equal number of donors split between playlists containing only the first seed and playlists containing only the second. Both remove every visible track and every song already in R16's top 120 before ranking their 64 proposals. Each donor gets inverse-square-root playlist-length weight, with a deterministic sample of at most 256 songs for unusually long donors. The union of the two proposal lists is shared by the ranking models.

Two matched boosted regressors predict whether an incoming track would gain or lose a hit against the outgoing track. Both have native embedding scores, train frequency and the pairwise null on the shared proposal pool. The full model also sees observed triplet counts and joint donor votes. Training uses the same 3,000 original rows (70,000–72,999), with equal weight per training query. Each model independently selects an abstention threshold on the 1,500 development selection rows. The report includes an always-replace diagnostic and the marginal arm at the full model's threshold. All reporting panels are separate from the fitting and threshold selection for these models. Historical project tuning used some of the same reporting panels.

```bash
OPENBLAS_NUM_THREADS=1 python3 expand.py --threads 5 --out outside_run
```

```powershell
python thunder_v2/recent_round/cf/audit.py --project thunder_v2 --out thunder_v2/recent_round/cf/outside_run
```

The observed-minus-expected score on the native head selected 0.005 and scored 0.227869 on fixed and 0.225008 on reserve. Paired 95% intervals for both deltas crossed zero. In the expansion trial, two-seed donors retrieved 12,397 correct recommendations outside R16's first 120 on fixed validation and 6,051 on reserve, compared with 10,432 and 5,046 from donors containing a single seed. The boundary models selected abstention for both feature sets. [Native-head audit](run/independent_audit.json) · [Expansion metrics](outside_run/metrics.json) · [Final-rank audit](outside_run/independent_audit.json)

## Learning which retrieval requests to spend

CAPTS assigns historical interactions downstream credit for the successful recommendations their retrieval channels return. The Deezer adaptation learns from hidden tracks in 1,500 original training rows. Each recovered track shares its credit among all seed/channel requests that proposed it. A regression tree ensemble predicts the expected credit of making a request from its seed position, train frequency, artist repetition and collaborative similarity to the visible seeds. [CAPTS at RecSys 2026](https://doi.org/10.1145/3773078.3831883)

There are two channels. One retrieves item neighbors from sampled playlists among the 890,000 training donors. The other retrieves the closest tracks in audio-embedding space with the same artist. Neither proposes songs already visible or in R16's top 120. Each routing policy gets four requests with 16 eligible songs per request. The union is ranked by reciprocal neighbor position and cut to a common per-query budget of up to 32 distinct suggestions. The controls alternate channels across evenly spaced seeds or spend all four requests in a single channel. A playlist must support four eligible requests per channel to make those comparisons. Queries that cannot meet the budgets keep their original ranking.

A shared boundary model fits on the subsequent 1,500 training playlists. Each policy independently chooses its abstention threshold on the separate 1,500 development selection playlists. The reporting panels retain the original full competition scenario mixture. Saved candidate lists support a direct comparison at equal proposal depth.

```bash
OPENBLAS_NUM_THREADS=1 python3 trigger.py --threads 5 --out trigger_run
```

At equal budgets, learned routing found 6,312 correct tracks on fixed validation, compared with 3,836 for alternating channels and 5,854 for the collaborative-only control. On reserve the counts were 2,950, 1,814 and 2,856. The paired interval for learned routing over collaborative-only included zero on reserve. The boundary policy selected abstention. [Trigger results](trigger_run/metrics.json) · [Independent audit of candidates and final rankings](trigger_run/independent_audit.json)

`export_sources.py` reproduces both donor channels and exports the learned and alternating trigger lists in rank order. The existing trigger evaluation inputs use the saved lists verbatim. The exporter loads the visible seed fields and donor exclusion roster from the original holdout. Its fit, selection, confirmation, fixed, reserve and replication files have disjoint original playlist indices. The independent multi-slot fitting set uses rows 60,000–61,999 and 73,000–75,999, and rows 76,000–79,999 are reserved for replication.
