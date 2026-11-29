# Why four submissions can all display 0.209

In a scenario with 700 public playlists, the last two submissions tied on their rounded harmonic score in **77.94%** of draws from their fixed-validation predictions. All four tied in **0.87%**. The organizers have not disclosed the public subset size. The last model gained **0.000126** over the previous one on fixed validation and lost **0.000677** on the separate confirmation block.

## Replay

All four official CSV digests match the previously audited local files. Replaying the four rank lists against the same 10,000 fixed playlists reproduced all published NDCG@50, Recall@50 and harmonic scores at their reported precision. Xenc uses the Linux release's sorting order, including ties. Cross-attention uses the released correction, original candidate lists, and original neighborhood weights. The equal ensemble and joint tower use the archived final lists. The historical Xenc and cross validation runs included 37 and 40 track predictions beyond the later metadata-only limit, respectively, across 500,000 predictions each. We retained those entries to reproduce the historical comparison. [Source ranks, digests and raw results](metrics.json) · [Cross-attention replay](replay_cross.py)

| Submission | Fixed NDCG@50 | Fixed Recall@50 | Fixed harmonic score |
| --- | ---: | ---: | ---: |
| Xenc3 stack | 0.252311 | 0.202900 | 0.224924 |
| Wider cross-attention | 0.254564 | 0.204952 | 0.227080 |
| Equal ensemble | 0.255312 | 0.205643 | 0.227802 |
| Joint tower | 0.255349 | 0.205824 | 0.227928 |

The four public rows displayed 0.252, 0.179 and 0.209. The latest two submissions shared 347,501 of the 350,000 playlist–track pairs. The oldest and latest shared 325,049. These counts describe membership over the entire test set. Which changes reached the public subset is unknown. [Comparison of actual submitted files](../../../recsys25/consensus/historical_csv_overlap.json)

The latest two shared 49.626 tracks per playlist on fixed validation and 49.643 on official inputs. The earliest and latest shared 46.270 and 46.436 respectively. For the latest comparison on fixed validation, 3,737 replacements gained 311 hidden tracks and displaced 311. The small harmonic gain reflects rank or playlist-weight effects despite zero net added hits. For the earliest-to-latest comparison, 37,296 replacements gained 4,257 hidden tracks and displaced 3,126. [Hits and rank agreement across panels](movement.json)

## How often rounding would hide the local gains

### Where the final upload actually changed

Reading all 350,000 submitted ranks directly, the joint tower added 2,499 tracks to the equal ensemble's top 50. Of those, zero entered ranks 1–20, one entered 21–30, six entered 31–40 and 2,492 entered 41–50. Existing tracks still moved within the list, including 5,425 changed positions in the top ten. Among the 311 newly correct tracks on fixed validation, 310 entered ranks 41–50. On reserve, 164 of 165 entered there. Reordering the top ten contributed +0.000017 to the fixed NDCG difference and −0.000091 on reserve. [Official and local rank deciles](delivery.json), [local NDCG attribution](gain_deciles.json).

To check whether the upload changed fewer or shallower recommendations than validation, we matched local playlists to the official distribution across the six scenarios, the number of replaced top-50 tracks (0, 1, 2 and 3 or more), and changed positions in the top ten (0, 1 and 2 or more). The joint tower's estimated advantage over the equal ensemble changed from +0.000126 to +0.000149 on fixed and from −0.000003 to −0.000017 on reserve. At least 6,988 of the 7,000 official queries had a local observation in their exact match cell; the remaining queries used same-scenario averages. For the oldest-to-latest release pair, matching still left estimated gains of +0.002947 on fixed and +0.002271 on reserve. The location of changes helps explain why the two recent uploads looked alike. This reweighting assumes that hidden outcomes within matching cells resemble local outcomes. It cannot verify the private membership or labels of the public evaluation subset. [Delivery audit](delivery.py).

Each of 12,000 simulated public panels sampled playlists with replacement from the fixed validation corpus. The primary simulation fixed scenario counts to the proportions of the official test. Each model ranked exactly the same playlists in each draw. Scores use the arithmetic-mean playlist NDCG and recall on the simulated panel, followed by the harmonic mean, before rounding each metric to three decimals. The assumed representative sample size varies. The organizers have not supplied its value. A second simulation drew scenario counts at random under the official mixture. Both simulations assume that local per-playlist accuracy and model differences transfer to unseen public playlists. Reuse of the fixed set for training decisions and model selection limits that assumption. [Simulation code](measure.py)

| Assumed public playlists | All four tie on harmonic score | Latest two tie on harmonic score | All four tie on all three metrics at any values |
| ---: | ---: | ---: | ---: |
| 100 | 1.24% | 58.34% | 0.025% |
| 350 | 1.63% | 70.98% | 0.067% |
| 700 | 0.87% | 77.94% | 0.033% |
| 1,400 | 0.16% | 81.91% | 0 of 12,000 |
| 3,500 | 0.01% | 85.39% | 0 of 12,000 |
| 7,000 | 0 of 12,000 | 87.08% | 0 of 12,000 |

At 700 playlists, the latest model beat the earliest in 99.2% of representative draws. The middle 95% of sample differences ranged from +0.00055 to +0.00570. For the latest two the corresponding range was −0.00034 to +0.00075. The published triplet for all four models occurred in zero of 12,000 draws at each size. For any one of these Monte Carlo estimates with zero occurrences, the one-sided 95% upper bound from simulation error is 0.025%. This bound concerns the model simulation, whose assumptions do not bound the real leaderboard probability.

The directly observed historical public score level is lower than fixed validation. A sensitivity test allowed any shared shift in NDCG and recall needed to reproduce the first public triplet. It kept local model differences within each draw, and sampled the unrounded first-model metrics uniformly from the rounding bins consistent with all three displayed values. At 700 assumed playlists all four matched the public triplet in 7 of 12,000 draws. The directly observed public scores cannot establish which source of shift produced the tie. [Full sensitivity grid](metrics.json)

## Disjoint playlists and the hidden-track count

| Archived release | Fixed, 10,000 | Confirmation, 1,500 | Reserve, 5,000 |
| --- | ---: | ---: | ---: |
| Xenc3 stack | 0.224924 | 0.228781 | 0.222796 |
| Wider cross-attention | 0.227080 | — | 0.224758 |
| Equal ensemble | 0.227802 | 0.232404 | 0.225080 |
| Joint tower | 0.227928 | 0.231727 | 0.225077 |

The Xenc-to-joint difference remained positive on fixed (+0.003003), confirmation (+0.002945), and reserve (+0.002281). The visible public tie for these models therefore persisted despite improvements across several local playlist blocks. All three local blocks use the same data source and masking protocol.

The reserve cross-attention replay checked all 5,000 candidate lists against the correctly anchored correction inputs and verified the released model hash. At an assumed 700 public playlists, 2.36% of representative draws from reserve tied on harmonic score across all four releases. The latest two tied on harmonic score in 82.11% of draws. [Reserve replay provenance](cross_reserve_provenance.json)

For the latest two models, the fixed gain of +0.000126 reversed on the 1,500-playlist confirmation block, from 0.232404 to 0.231727. On the separately reconstructed 5,000-playlist reserve, their scores were 0.225080 and 0.225077. The joint results use the release files pinned by their original family manifest. The equal results use the deployed residual anchor on both panels. Training, past selection and early-stopping exposures vary by ancestor, so these are disjoint playlist blocks for comparison and have historical exposure caveats. [Joint family digests](../../../checkpoints/retrained-towers-experiment/family-recipe.json) · [Equal reserve reconstruction](../../../RESEARCH_NATIVE_ALIGNED_RESERVE.json)

Using only Xenc's public recall to fit a common hidden-length shift raised the local mean hidden count from 59.2 to 76.2. That matched Recall@50 at 0.179, while predicting NDCG@50 of 0.2638, substantially higher than the displayed 0.252. This one-parameter sensitivity model cannot explain the two metrics together. The older visible-input shift comparison also obtained near-chance discrimination between the local and official playlists. Hidden labels and the public subset roster remain unavailable. [Visible-input shift study](../../../public_recall_resume/visible_shift.json)

The original simulator assigned a shorter visible prefix whenever a playlist was too short for its drawn scenario. Excluding these 567 fixed and 269 reserve playlists, then reweighting each remaining scenario to the official mix, gives the following unrounded harmonic scores. This sensitivity assumes the organizers retained only playlists whose originally drawn scenario was feasible. Their construction procedure is unknown. [Mask source](../../../dz/code/split.py) · [All NDCG, recall, harmonic and scenario counts](mask_feasibility.json)

| Release | Fixed, all | Fixed, feasible | Reserve, all | Reserve, feasible |
| --- | ---: | ---: | ---: | ---: |
| Xenc3 | 0.224924 | 0.222959 | 0.222796 | 0.221528 |
| Cross-attention | 0.227080 | 0.225059 | 0.224758 | 0.223381 |
| Equal ensemble | 0.227802 | 0.225716 | 0.225080 | 0.223687 |
| Joint tower | 0.227928 | 0.225802 | 0.225077 | 0.223696 |

Joint-tower fixed recall dropped from 0.205824 to 0.200705, leaving it 0.021705 above the displayed public recall midpoint. NDCG rose from 0.255349 to 0.258073. Only the latest two models exchanged places on reserve, with less than 0.000009 separating them under either mask rule.

Earlier fresh-mask experiments estimated performance for separately trained retrieval rankers. Their 6,000-playlist replication raised harmonic score from 0.19790 to 0.19927. Its recipe explicitly limits the scope to those models and omits full R16 and the four historical submission pipelines. That result supports the standalone retrieval change. [Fresh replication and model hashes](../../../public_recall_resume/replication/recipe.json) · [Replication metrics](../../../public_recall_resume/replication/metrics.json)

A new comparison can reduce further selection bias by reserving identities before fitting, freezing the final ranking arrays before revealing labels, and reporting paired intervals. [Proposed blinded evaluation](BLINDED_EVALUATION.md)
