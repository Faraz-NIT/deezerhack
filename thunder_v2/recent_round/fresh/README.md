# Fresh validation of two-seed playlist retrieval

The two-seed donor search found more hidden tracks than its capacity-matched one-seed control on both untouched cohorts. Its ranker scored 0.201514 on the 4,200-playlist blind cohort and 0.204269 on the separate 2,100-playlist replication. The final top-50 improvement over the frozen standalone baseline was small enough that both paired 95% intervals included zero.

| Prespecified model | Blind H@50 | Replication H@50 |
|---|---:|---:|
| Frozen ordinary model | 0.201391 | 0.203908 |
| Refit with ordinary sources | 0.201587 | 0.204177 |
| One-seed donor search with refit | 0.201475 | 0.203752 |
| Two-seed donor search with refit | 0.201514 | 0.204269 |

The two-seed arm gained 294 correct tracks and displaced 254 on blind. It gained 123 and displaced 96 on replication. Its paired H difference from ordinary was +0.000123 [−0.000100, +0.000356] and +0.000361 [−0.000042, +0.000801], respectively. Its differences from the refit using ordinary sources alone were −0.000073 and +0.000092. Neither interval against that refit excluded zero.

## The stronger reference on the same playlists

The existing frozen ensemble averages ordinary and combined model probabilities for their shared candidates and uses the combined score for new artist or exposure-weighted ALS candidates. Replaying each arm on its own candidate pool produced identical ordinary recommendations in all 315,000 rank positions. The frozen ensemble scored highest on both reporting cohorts.

| Frozen model | Blind H@50 | Replication H@50 |
|---|---:|---:|
| Combined model using ALS and artist candidates | 0.202858 | 0.204338 |
| Equal probability blend with ordinary | **0.202904** | **0.204996** |

The equal blend improved over ordinary by +0.001513 [0.000881, 0.002103] on blind and +0.001088 [0.000158, 0.002059] on replication. It gained 1,441 and displaced 1,275 correct tracks on blind and gained 669 and displaced 593 on replication. The selected two-seed arm finished 0.001390 behind this blend on blind and 0.000727 behind on replication. The interval for that difference included zero on replication. Combining the pair source with this frozen ensemble was outside this comparison. [Matched results](run/stronger/metrics.json), [checkpoint digests](run/stronger/protocol.json).

## Where retrieval improved

Each eligible query received the same number of offers from both methods, up to 64. The two-seed method retrieves tracks from donors containing both members of an observed seed pair. Its control uses matched numbers of donors containing just one member. Both side pools exclude the first 120 native candidates and observed seeds. The score comparison also includes title-only and one-seed queries where the trained arms preserve the ordinary ranking.

| Retrieval statistic | Blind | Replication |
|---|---:|---:|
| Total candidate slots per method | 194,931 | 97,807 |
| Hidden track occurrences retrieved, two-seed vs one-seed | 8,170 vs 6,314 | 4,118 vs 3,320 |
| Official-mix candidate recall difference, two-seed minus one-seed | +0.00776 | +0.00592 |
| Paired 95% interval for candidate recall difference | [+0.00625, +0.00933] | [+0.00381, +0.00777] |
| Correct two-seed offers outside ordinary top 50 | 7,191 | 3,704 |
| Number of those offers entering the two-seed model's top 50 | 23 | 6 |

Most newly correct top-50 tracks came from rescoring existing candidates. Membership in the two-seed source alone was insufficient to rank the large majority of its relevant offers above existing tracks.

## Cohorts and provenance

The deterministic protocol allocated 3,500 playlist identities for training, 700 for blend selection, 4,200 for the first blind evaluation and 2,100 for replication. All 10,500 identities were distinct and excluded the 22,800 playlists used in earlier fresh-cohort studies. Each mask used another scenario than that playlist's old archive mask. The six scenario proportions follow the organizer's distribution, and the five- and ten-track prefix masks require sufficient playlist length. The evaluation uses the harmonic mean of scenario-weighted mean NDCG@50 and Recall@50 and 1,600 scenario-stratified paired bootstrap draws.

The ordinary model combines frozen neural playlist retrieval, playlist neighbors and exact-title evidence. Its donor graph is the exact complement of all 110,000 reserved identities, containing 890,000 playlists. Native early stopping only saw the earlier prefix of the archive. The supplied pretrained embeddings are shared inputs with upstream training provenance unspecified. The ordinary model, independently trained fresh heads and challenge submission ensemble are separate systems. These values estimate effects for this standalone model and these synthetic masks. A public leaderboard improvement remains unverified.

The three heads use the same 100-tree XGBoost recipe. The 700-playlist selection cohort chose interpolation weights of 0.25 for the generic refit, 0.75 for the one-seed head and 0.25 for the two-seed head. Training and selection read only their dedicated label file. The blind ranks and model hashes were saved before the evaluation process opened report labels.

The independent local audit reconstructed the underlying song sets for every reporting playlist from the original holdout, checked visible-track exclusion and all nine saved rankings, and reproduced scores and correct-track additions/displacements. It checked the ordinary, combined and artist models against local copies and found zero overlap between the archived artist model's four rosters and the 110,000 reserved identities. [Protocol](run/protocol.json), [split roster](run/roster.json), [model and ranks hashes](run/lock.json), [metrics](run/metrics.json), [independent audit](run/independent_audit.json), [candidate conversion](run/conversion.json).

## Related research

Wang et al. (RecSys 2025) evaluate candidate generators through their effect on the downstream recommendation decision. Their method handles action-set changes in logged user interactions. The Deezer remasks provide the complete held-out set for each observed playlist, allowing us to score gained and displaced tracks directly. [Off-Policy Evaluation of Candidate Generators in Two-Stage Recommender Systems](https://cdn.amazon.science/c4/f9/66932e364785bdf271d0fb867408/scipub-approval152129-37504163-offpolicy-evaluation-of-candidate-generators-in-twostage-recommender-systems.pdf)
