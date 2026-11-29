# Joint title-only candidate ranker

The frozen-only model sees R16's 120 candidates and 150 additional E5 title-vote candidates before deduplication. The theme model also sees the content-theme retriever's top 150. Both models receive the original R16 rank and score, B+C dot product for every candidate, track popularity and training frequency, artist and album support in the original top 50, and exact-title count and frequency. Each available semantic source contributes its rank, vote, number of distinct supporting titles, and strongest supporting title's share of the vote. The theme model also sees the differences between the two sources' evidence.

Two depth-three gradient-boosted models are trained on the binary hidden-song labels for title-only playlists from original rows 60,000–61,999 and 70,000–79,999. The candidate weight is the inverse square root of the number of hidden tracks in that playlist. The frozen and theme arms each fit 90 trees. They use the same seed, regularization, training identities and stopping point. The strength of each model's correction to the original R16 scores is selected on rows 62,000–63,499. Lower strength wins ties. A theme ranker restricted to the frozen-only candidate pool measures the effect of admitting additional candidates. Playlists in other scenarios retain the archived R16 ranking.

Run the experiment from the existing title experiment directory on the prepared instance. The output records actual training counts, the frozen selection rule and placements against original hidden tracks.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 python joint/fit.py \
  --model result/topic_adapter.pt --out joint/result
python audit.py --folder joint/result --holdout ~/dz/proc/holdout.npz
```

The frozen-only ranker selected zero blend on development. The topic ranker selected 0.75. Its whole-panel score reached 0.23213149 on confirmation, 0.22766842 on fixed and 0.22501250 on reserve, below R16 on all three. Of the suggestions entering the top 50 from outside R16's top 120, 2 of 41 were correct on confirmation, 3 of 192 on fixed and 3 of 128 on reserve. Restricting the topic ranker to the matched frozen candidate pool yielded the same total gained and displaced hits on every panel. The resulting top-50 rankings favor retaining R16.
