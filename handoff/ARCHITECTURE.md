# Best model architecture

The winning export is a **50/50 blend of the frozen two-slate ensemble and a joint audio, text, and seed-context ranker**. The frozen branch scored 0.2136260110 alone. The joint branch scored 0.2144756902 alone. The joint model is a LightGBM LambdaMART ranker. The FM-Transformers produce similarity features used by the ranking pipeline.

```text
Playlist title and visible seeds
  ├─ A: up to 1,900 candidates ─── PatternKNN, exact overlap, EASE ─┐
  ├─ B: up to 2,400 candidates ─── PatternKNN, exact overlap,       │
  │                                metadata, aliases, feedback ──┤
  │             top 150 from each slate → learned A+B union       │
  │             45% union + 40% A wide + 15% B metadata → top 100 ─┤
  └─ C: up to 2,600 candidates → frozen PatternKNN top 300        │
        → seed context + multimodal FM + lexical track features   │
        → 360-tree residual LambdaMART → top 100 ──────────────────┤
                                       50/50 calibrated fusion → top 50
```

## Shared retrieval and track vectors

The base `Retriever` uses track co-occurrence, similar playlists, word and character title retrieval, artist and album matches, collaborative embedding neighbors, playlist-position evidence, RP3beta votes, and popularity. Candidate sources propose tracks that the feature builder scores and deduplicates. The existing PatternKNN ranker provides a frozen prior. Its selected 80/20 blend with the older FM ranker scored 0.2015999349 on the fixed holdout.

Two FM-Transformer checkpoints contribute scores. They were trained on 50,000 and 200,000 masked playlists over three epochs with batch size 128 and AdamW at 0.001. Each uses a 128-dimensional track and playlist space, one causal attention layer with eight heads, a 256-dimensional feed-forward layer, 0.05 dropout, and up to 32 seeds. The track encoder combines projected collaborative embeddings with projected learned 16-dimensional artist, album, and popularity embeddings. The playlist summary is normalized before the candidate dot product. Ordered prefixes use positional embeddings. The random-25 scenario omits positional embeddings. Title-only retrieval comes from the title index and graph sources.

## A+B frozen branch

- A adds PatternKNN, exact playlist overlap, and EASE to the base retriever. It uses a 1,900-track budget and a 240-tree full-list ranker.
- B uses a 2,400-track budget and adds metadata-based neighbors, recording-version aliases, and similarity to strong initial candidates. Its auxiliary metadata ranker uses 120 trees.
- The branch takes the top 150 tracks from each frozen reference list. On their deduplicated union, the 120-tree union ranker learns a correction over calibrated A and B prior scores. Its inputs include shared candidate features, source-relative features, and per-slate score, rank, presence, and spread. It was fit on 5,500 additional masked playlists. The serving recipe blends the learned union score, A’s full-list score, and B’s metadata score at 45%, 40%, and 15%, respectively, with rank-50 cutoff calibration. It exports its top 100 tracks.

Implementation and recipe entry points are `deezer_apc/union_head_ranker.py`, `deezer_apc/slate_submission.py`, and `artifacts/highscore/union-head-extended/recipe.json`.

## C joint branch

Candidate budget 2,600. Its seven added retrieval sources are PatternKNN, exact playlist matches, artist and album metadata neighbors, aliases, projected title embeddings, semantic playlist neighbors, and quality-weighted playlists. Feedback features use strong candidates from the frozen prior.

The joint ranker takes the top 300 frozen-prior tracks. It learns from **94 raw features** including 13 seed-context features, 3 audio-gated FM features, and 9 lexical features, plus **3 prior features**. Seed context covers artist and album concentration, collaborative coherence, endpoint similarity, and alignment with the visible seeds. The audio features are the gated FM score, its delta from the expanded FM score, and observed track-pair audio coverage. The audio-aware checkpoint warm-started from the 200,000-playlist model, projects audio compressed to 96 dimensions into the 128-dimensional track space, and adds it to the collaborative and metadata vector through a learned gate. It used 100,000 background masks, two configured epochs, and hard negatives. The lexical features use hashed TF-IDF for playlist-title affinity to track, artist, album, and lyric text, with comparisons to visible seed lyrics and availability features. Serving uses the saved IDF arrays.

The 360-tree residual LambdaMART uses 79 leaves, learning rate 0.055, GOSS, and recall weighting exponent 0.45. The feature transform has an empty slate-relative feature list. The initial score is `2.5 * (s - s50) / max(s1 - s50, 1e-8)`, where `s` is the frozen prior. The fitted correction is added at weight 1.0. Training used 16,000 additional masks, of which 14,767 had both relevant and irrelevant candidates, and about 4.43 million eligible candidate rows. This branch exports its top 100 tracks.

Implementation and recipe entry points are `deezer_apc/highscore.py`, `deezer_apc/fm_multimodal.py`, `deezer_apc/augment_track_text.py`, `deezer_apc/wide_ranker.py`, `deezer_apc/score_test_cache.py`, and `artifacts/highscore-large-joint/ranker/recipe.json`.

## Final fusion and output

For each branch’s sorted head of size `m <= 100`, a present track with score `s` contributes `(s - s_m) / (s_1 - s_min(50,m))`. An absent track contributes zero. The implementation uses full-range normalization and then ordinal ranks as fallbacks for tied scores. It averages the calibrated branch contributions with weights **0.50/0.50**, breaks ties by internal track ID, and returns the top 50 from the union. The official test input’s visible tracks are excluded. The export uses the source test `playlist_id` and metadata `song_id` strings.

The exact implementation is in `deezer_apc/slate_fusion.py` and `deezer_apc/head_export.py`.
