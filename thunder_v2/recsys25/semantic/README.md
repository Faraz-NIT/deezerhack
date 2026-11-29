# Shared audio identifiers as learned track features

Mei et al. study shared song embeddings for online radio. The paper reports that content-derived IDs beat random IDs in song-only models and that most of the gap vanishes after artist and genre are added. Their four learned RQ-VAE codebooks and collision tie-breaker motivate the matched content and random controls here. [Semantic IDs for Music Recommendation](https://arxiv.org/html/2507.18800v1)

The Deezer study uses four residual K-means codebooks of 256 centers each on the catalog's audio features. Each stage quantizes the residual left by the preceding stages. Fitting uses a uniform sample of 65,536 tracks with audio, independent of playlist labels. The experiment omits the RQ-VAE encoder, decoder and collision tie-breaker. A playlist scorer learns a shared 32-dimensional embedding for each codeword along with hashed artist and album lookups. A metadata-only arm uses the same artist and album features. The shuffled arm permutes complete four-code tuples between audio-covered catalog tracks, preserving the exact vocabulary, group sizes, collision patterns and feature coverage.

The earlier Deezer experiment used transitions between collaborative code buckets to generate candidates. This study evaluates embedding features inside a trained scorer and gives each control access to the same candidate list. [Earlier retrieval experiment](../../tools/semantic_id_retrieval.py)

All three scorers use the same 32,768 training playlists, four masking epochs, in-batch loss and optimizer. Every original holdout playlist is excluded from that fit. The frozen R16 top 120 supplies the candidates. Selection uses the first 1,500 development playlists to determine the strength of the semantic-minus-metadata score correction. The remaining 1,500 development playlists, 10,000 fixed playlists and 5,000 reserve playlists evaluate that setting. Queries without eligible visible catalog seeds retain R16. A cold-track diagnostic counts hits on songs absent from all 32,768 training playlists.

The experiment reads the model-free masks and metric function from the neighboring retrieval study. Replay with those scripts in the Python path and the saved R16 head panels on the existing instance.

```bash
PYTHONPATH=../retrieval python3 semantic_tracks.py \
  --donors ../retrieval/fit_donors.npy --out /dev/shm/semantic_audio_trial
python3 audit.py --holdout ~/dz/proc/holdout.npz --run /dev/shm/semantic_audio_trial
```

## Results

The selected correction weight of 0.025 gained four net hits on confirmation, lost 41 on fixed validation and gained 20 on reserve. Fixed R16 moved from 0.227868 to 0.227722, with a 95% paired interval for the difference of −0.000300 to +0.000016. Reserve improved from 0.225018 to 0.225302, with a paired interval of +0.000043 to +0.000502.

On the common fixed shortlist, the semantic scorer reached 0.156014 by itself, the shuffled control 0.156180 and the artist/album model 0.160560. The semantic-minus-shuffled paired interval was −0.001627 to +0.001288. On fixed playlists with visible seeds, the corresponding numbers of correct tracks absent from the 32,768 fitting playlists were 13,853, 14,249 and 14,520. The models and codebook are saved with the rankings. R16 remains the selected submission. [Experiment](metrics.json) · [Independent replay](independent_audit.json)
