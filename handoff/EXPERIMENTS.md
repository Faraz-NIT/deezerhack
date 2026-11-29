# Experiment record

The numbers below are from the original fixed 1,000-playlist validation set unless described as a diagnostic. `README.md` and the archived `metrics.json` files contain earlier runs and per-scenario details.

| Experiment | Score |
| --- | ---: |
| Original hybrid baseline | 0.1915 |
| Position-aware retrieval | 0.1949 |
| Position-aware preprocessing and RP3beta | 0.1958 |
| Initial FM-Transformer reranker | 0.1968 |
| Larger FM-Transformer feature | 0.19808 |
| PatternKNN and earlier ranker blend | 0.20160 |
| Wider A LambdaMART | 0.21121 |
| Frozen A+B ensemble | 0.21363 |
| Seed-context C blended with frozen A+B | 0.21583 |
| **Joint audio/text/seed-context C blended with frozen A+B** | **0.21637** |

Standalone C results were 0.21285 for the larger ranker, 0.21421 with seed context, 0.21389 with track text, 0.21189 with gated audio features, and 0.21448 with all three enhancements. The shortlist-context neural ranker reached 0.21364. Its blend did not exceed the existing leader. The two-swap tail specialist scored 0.21531 against its 0.21583 reference. CatBoost, OOF stacking, direct FM head tuning, and several rule-based bonuses were below the final ensemble. The 200-query zero-shot RecGPT pilot did not justify promoting it. Pair-conditioned transition retrieval and title+10 late interaction passed synthetic tests and have no confirmed real-data uplift in the handoff.

## Fixed validation design

The repository reconstructs 5,000 ranking-training masks and 1,000 validation masks using the original sorted Parquet shards and random seed 2026. The validation scenario counts are 100 title only, 98 title+1, 101 first 5, 103 first 10, 500 title+10, and 98 title+random 25. The 5,000/1,000 groups are excluded from the retrieval graph. The extensions add 5,500 or 16,000 masked groups separate from the two frozen FM training samples and remove those added groups from graph indexing. The validation set has been used for model selection. The saved lexical IDF uses unlabeled track text from the training and validation candidate and seed IDs, then stays frozen at serving.

The official metric averages binary-relevance NDCG@50 and Recall@50 across playlists separately, then takes their harmonic mean. The recall denominator is the full hidden count. The implementation uses `scores_for` and `summarize` in `deezer_apc/__main__.py`. The 0.24012 NDCG of the best model and the 0.21637 harmonic score measure different quantities.

## Experiments worth finishing

1. Screen pair-conditioned transitions on the existing C shortlist first. The feature augmenter is `deezer_apc.augment_pair_transitions`. Its `--screen-only` mode measures how many newly retrieved validation positives the source can add. Then train on the unseen appended groups if the candidates are complementary.
2. Test title+10 candidate-to-seed late interaction using `deezer_apc.seed_interaction`. Treat a policy that promotes many marginal tracks cautiously. Use an appended-only development split or out-of-fold predictions for selecting cutoffs and blending weights before evaluating the frozen 1,000.
3. Track retrieval coverage and ranking separately. A read-only oracle on the **0.21583 seed-context blend** found a mean 3.40 relevant tracks at ranks 51–100 and 15.90 further down the raw retrieved slates. Promoting up to two actual positives from ranks 51–100 would yield about 0.24666 if their relevance were known. That is a diagnostic upper bound for those swaps. Title+10 offered the largest aggregate opportunity.
