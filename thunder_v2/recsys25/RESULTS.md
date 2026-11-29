# RecSys 2025 experiments on the Deezer challenge

The paper on playlist generation from titles provided the most consistent new retrieval signal. On playlists with no visible tracks, a multilingual title classifier trained on playlist-content themes found more hidden tracks among its first 100 suggestions than the existing frozen title encoder. Both used the same voting procedure and donor playlists. [Conference program](https://recsys.acm.org/recsys25/accepted-contributions/) · [Title-model paper](https://www.eurecom.fr/publication/8304/download/data-publi-8304.pdf)

| Title-only set | Playlists | Frozen E5 Recall@100 | E5 with learned themes |
| --- | ---: | ---: | ---: |
| Confirmation | 143 | 0.10961 | 0.11289 |
| Fixed | 1,045 | 0.09102 | 0.09241 |
| Reserve | 556 | 0.09546 | 0.09685 |

The theme model recovered 100 net additional hidden tracks on fixed validation and 118 on reserve. Of the correct suggestions, 794 on fixed and 476 on reserve were absent from R16's top 120. The matched E5-only retriever found 783 and 435, respectively. The challenge gives credit for an ordered list of 50 predictions. [Catalog evaluation](title/catalog/metrics.json) · [Learned adapter](title/topic_adapter.pt)

A second experiment trained two title-only rankers on R16 candidates and up to 150 candidates per title source. Both used the native track score, R16 rank, track popularity, title support, and artist/album information. The challenger also used theme votes. Development selected a 0.75 blend for the challenger. Across 10,000 fixed playlists it changed 8,596 positions in top-50 membership, added 411 correct tracks and displaced 467. Three of its 192 promoted tracks from outside the R16 top 120 were correct. The fixed harmonic score fell from 0.227868 to 0.227668. Reserve gained six net hits while the harmonic score edged from 0.225018 to 0.225013. The historic E5 model used fixed validation for model selection. The matched arms shared that encoder. [Joint ranker](title/joint/fit.py) · [Results](title/joint/metrics.json)

## Using the title and first ten tracks together

For 3,500 of the 7,000 official playlists, the title and first ten tracks are available together. On matching validation queries we used the ten visible tracks to weight votes from playlists with similar titles. With the frozen multilingual title encoder, this increased top-100 retrieval on every reporting panel.

| Title and ten visible tracks | Plain title Recall@100 | Seed-weighted title Recall@100 | Extra correct recommendations at 100 | Extra correct recommendations outside R16's top 120 |
| --- | ---: | ---: | ---: | ---: |
| Confirmation | 0.08588 | 0.08835 | 54 | 66 |
| Fixed | 0.08070 | 0.08560 | 1,286 | 462 |
| Reserve | 0.07988 | 0.08462 | 653 | 223 |

Training matched rankers on 3,000 separate playlists tested whether these additional candidates could improve the final top 50. The development-selected blend of 0.025 for the frozen, seed-weighted model scored 0.227809 on fixed and 0.224956 on reserve. R16 scored 0.227868 and 0.225018 respectively. At this blend strength, every final track already belonged to R16's top 120. The ranker that also used the learned title themes selected zero weight. The repeatable gain here comes from conditioning candidate retrieval on the visible tracks. [Implementation](title/joint/seeded.py) · [Full results](title/seeded/metrics.json)

## Audio, collaborative, and ensemble results

| Adaptation | What happened on the challenge |
| --- | --- |
| [MDSBR session-conditioned multimodal filtering](https://doi.org/10.1145/3705328.3748061) | Two models trained on the same 32,768 playlists and searched 8.25 million metadata tracks. Among seeded fixed playlists, Recall@120 was 0.02847 with the learned context filter and 0.02881 with the static filter. The selected transfer kept R16 unchanged. The paper's diffusion module was outside this test. [Audit](retrieval/independent_audit.json) |
| [Semantic IDs for Music Recommendation](https://arxiv.org/html/2507.18800v1) | Fit four residual audio codebooks, then trained matched artist-and-album models using real audio codes, shuffled codes, or metadata alone. The selected correction raised the reserve harmonic score from 0.225018 to 0.225302 and lowered fixed from 0.227868 to 0.227722. The source uses learned RQ-VAE codes and evaluates online radio interactions. This trial used residual K-means and playlist completion. [Results](semantic/metrics.json) |
| [Popularity calibration](https://arxiv.org/abs/2507.03503) | The final track lists better matched the distribution of the visible seeds' popularity. Fixed validation gained 94 correct tracks and displaced 103. Reserve gained 46 and displaced 56. [Audit](library/independent_audit.json) |
| [Neighborhood data valuation](https://staff.fnwi.uva.nl/m.derijke/wp-content/papercite-data/pdf/kersbergen-2025-scalable.pdf) | Scored all 64 coalitions of six donor playlists per fitting query, then learned weights for the donors. Fixed gained 43 hits and displaced 52. Reserve gained 24 and displaced 18. [Audit](donor/independent_audit.json) |
| [Recurrent autoregressive linear modeling](https://ink.library.smu.edu.sg/sis_research/10417/) | Adapted the lag-dependent predictor to five consecutive groups of tracks in frozen collaborative-embedding space and rolled it forward six steps. The model used 218,719 training examples from 120,000 playlists. Correcting R16 by the difference from a matched model that shares weights across lags lost 21 net hits on fixed and 17 on reserve. [Implementation](autoregression/multi_lag.py) · [Audit](autoregression/independent_audit.json) |

A separate ensemble allowed one replacement if at least two of these five families agreed on an incoming and an outgoing track. It gained 12 hits and displaced 21 on fixed validation. A 50% R16 rank-average ensemble gained 26 and displaced 34. These were exploratory comparisons on the same reporting panels. [Ensemble comparisons](consensus/metrics.json)

The two-tower trainer already applies the key idea from the sampled-softmax paper. It subtracts a sampling-frequency correction for negatives and keeps the positive logit uncorrected. The project uses its own mixed sampling distribution. [Existing training loss](../dz/nn/out_v2/train.py#L78) · [Correcting the LogQ Correction](https://arxiv.org/abs/2507.09331)

## Public leaderboard context

All four files shown at 0.209 contained different predictions. The two latest files shared 347,501 of 350,000 playlist–track pairs, an average of 49.643 of the same 50 tracks per playlist. The earliest and latest files replaced 24,951 tracks. The public leaderboard reports rounded metrics on an undisclosed subset. These counts establish how much the files differed across the test set. Public hidden labels would be needed to identify which swaps gained or displaced hits there. [Exact comparison of the four uploaded files](consensus/historical_csv_overlap.json)

## Decision

Keep the seed-weighted title retriever and title-only theme adapter for candidate generation. Across this round, the new rankers and ensembles failed to improve the competition's top-50 harmonic score consistently across the reporting splits. R16 remains the local comparison baseline. No new leaderboard file was uploaded. [Seeded-title ranking audit](title/seeded/independent_audit.json) · [Title-only ranking audit](title/joint/independent_audit.json) · [Audio-code ranking audit](semantic/independent_audit.json)
