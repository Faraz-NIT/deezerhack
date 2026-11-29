# Language of donor playlist titles

This experiment asks whether the language used in a playlist title, or in other titles associated with its visible songs, helps order R16's candidate tracks. Spotify documented a relationship between language and international listening patterns. Deezer and CNRS reported that measurements of local music varied with the data and definition. Here the observed signal is text. The data represent neither a listener's location nor a track's geographic origin. [Spotify study](https://research.atspotify.com/publications/local-trends-in-global-music-streaming) · [Deezer and CNRS reproducibility study](https://arxiv.org/abs/2408.16430)

The 890,000-playlist training library excludes every archived holdout playlist by identity. Each title can supply an explicit language name, distinctive vocabulary, or a sufficiently consistent set of language-specific words. Short generic names produce no label. Scripts shared across languages have their own script-only category. We checked five constructed examples covering English, French, Spanish, Portuguese and German. This check exercises the implementation. The challenge provides no ground truth for playlist-title language.

For each track, the language association is the modal tag among its donor titles. At least three tagged donor playlists and 75% weighted agreement are required. Common identical title strings receive reduced weight. Candidate tracks missing a tag can use an artist estimate when at least four directly tagged training-observed songs agree at 80% purity. A track inherits a donor-title association, which can differ from the language of its sung lyrics.

Every ranking model receives the native rank, training frequency, artist and album agreement, label availability, and similarity to the existing 48-dimensional lyric topic representation. The challenger adds agreement with the evidence supplied by the visible seeds and title. A matched control shuffles track label identities among songs of similar frequency and identical tag provenance. Direct-only scoring isolates the influence of weak artist associations. All arms use the same query eligibility, top-120 songs, fit rows, evaluation rosters and competition scenario mixture.

Three thousand rows from 70,000–72,999 train the models. Rows 62,000–63,499 select their strengths. Reporting uses the subsequent 1,500 confirmation rows, 10,000 fixed rows and 5,000 reserve rows. A prespecified active strength of 0.03 shows what happens if development selects zero.

```bash
OPENBLAS_NUM_THREADS=1 python3 donor_language.py --out donor_run
OPENBLAS_NUM_THREADS=1 python3 rank.py --tags donor_run/donor_language.npz --out donor_run
```

For a separate lyric-language experiment, `extract.py` accepts the six original track metadata shards, verifies their catalog ID order, and exports only the language codes and confidence of the provided lyric excerpts. It can use the reliable-detection setting of CLD2 if installed or the abstaining word-and-script detector. The text source is explicitly recorded when the ranking job runs. [Singing-language identification at ISMIR](https://archives.ismir.net/ismir2021/paper/000014.pdf) · [CLD2](https://github.com/CLD2Owners/cld2)

## Results

The title-based detector tagged 48,378 of 890,000 donor playlists, spanning 5,770 distinct names. French accounted for 27,674 tagged donors and English for 2,889. This skew limits how widely the heuristic can generalize. The data supported direct associations for 153,688 tracks and artist estimates for another 1,474,480. The query gate accepted 4,852 fixed and 2,373 reserve playlists. The raw lyric extracts were unavailable in the active Thunder snapshot.

| Full competition score | R16 | Language association | Matched shuffled labels | Direct track labels only |
| --- | ---: | ---: | ---: | ---: |
| Confirmation | 0.232519 | 0.232496 | 0.232421 | 0.232532 |
| Fixed | 0.227868 | 0.227877 | 0.227897 | 0.227866 |
| Reserve | 0.225018 | 0.225012 | 0.225025 | 0.225014 |

At the selected 0.075 strength the fixed sample gained 52 hits and displaced 42. Reserve gained 33 and displaced 31, yet its harmonic score declined. All three paired 95% intervals for the real-label change included zero. Real labels also fell below shuffled labels on fixed and reserve at the same strength. [Full results](donor_run/metrics.json) · [Independent rank and swap audit](donor_run/independent_audit.json) · [Detector coverage](donor_run/donor_extraction.json)
