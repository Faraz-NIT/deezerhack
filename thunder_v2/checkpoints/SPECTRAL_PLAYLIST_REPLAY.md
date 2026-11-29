# Spectral playlist checkpoint

The winning graph model uses 38,313,643 binary playlist–track interactions from 890,000 training playlists. The model stores 192 right singular vectors, the corresponding singular values, the mapping of 262,144 tracks to their original IDs and their square-root graph degrees. It scores tracks against the visible seeds and adds a 2.5% correction to the saved LambdaMART scores before the playlist-specific sparse-neighbor blend.

The joint grid selected the spectral projector on 5,000 playlists and confirmed it on a second 5,000. The fixed score was **0.22768746**, up 0.00003339. The paired 95% interval was −0.00006823 to +0.00014589. The separate reserve fell from 0.22504587 to 0.22497093. The official CSV's SHA-256 is `f2bec09e7c95fe2ed916a23bda4b5e902355198c3bf3a95fab10569386d8871d`.

On the original Thunder project, use the following commands to reproduce all five panels from the stored graph factors. The checkpoint includes the input and output heads, weights, joint model-selection report, official predictions and original-data audit. The processed training interaction matrix and the existing sparse ranking code are shared dependencies on the original machine.

```bash
cd ~/dz/experiment_parallel/research_next/spectral_cf
export PYTHONPATH=../cohort_cooc:../deep_native:../sra_union:../../..
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python3 -u spectral_playlist_graph.py \
  --heads ../metadata_mart_interest_heads \
  --output /dev/shm/dz-spectral-cf-round9-replay \
  --basis ../metadata_spectral_interest_heads/basis.npz \
  --panels development_60000_65000 development_70000_80000 validation reserve_65000_70000 test
python3 -u export_spectral_playlist.py \
  --parent ../metadata_mart_interest_heads \
  --graph /dev/shm/dz-spectral-cf-round9-replay \
  --basis ../metadata_spectral_interest_heads/basis.npz \
  --report mart_joint/metrics.json \
  --output ../metadata_spectral_interest_heads_replay
sha256sum ../metadata_spectral_interest_heads_replay/submission.csv
```
