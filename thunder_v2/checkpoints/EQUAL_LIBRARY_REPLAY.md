# Six-ranker ensemble checkpoint

The saved scoring rule gives 85% weight to the spectral playlist ensemble and 2.5% each to six candidate-aligned scorers. These are a scenario-weighted LambdaMART model, a LambdaMART model with additional joined features, a harmonic-objective tree ranker, its ordinary NDCG control, a multilayer perceptron and TabM. The same six weights apply in all test scenarios. After combining the normalized scores, the existing query-specific playlist-neighbor rule produces the final ranking.

The model scored **0.22780177** on the 10,000 masked validation playlists, with NDCG@50 **0.25531248** and Recall@50 **0.20564308**. It gained 0.00016459 and 0.00031826 on the two development halves. Its fixed gain of 0.00011431 has a paired 95% interval of −0.00001751 to +0.00024699. The 5,000-playlist reserve fell by 0.00002541.

The archive links by SHA-256 to the full spectral parent and contains all six learned models, the common base model, the source and dependency hashes, reference validation rankings, the official submission, and its independent raw-data audit. Use the original Thunder feature tables and restore the parent checkpoint before replay. The output directory must be new.

```bash
cd ~/dz
W="$PWD/experiment_parallel/research_next"
export PYTHONPATH="$W/scenario_library:$W/tabm_interest:$W/joined_interest:$W/dart_interest:$W/harmonic_tree:$W/bag_interest:$W/sequence_controls:$W/scenario:$W/multiinterest:$PWD/experiment_parallel"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python3 -u "$W/scenario_library/train_scenario_library.py" publish \
  --root "$PWD" --heads "$W/metadata_spectral_interest_heads" \
  --parent-score .22768745920642408 --catalog-limit 8249131 \
  --output "$W/scenario_library/results" \
  --successor /dev/shm/deezer_replayed_equal_heads --threads 2 --device cuda
```

The official CSV has SHA-256 `7359af73ca09655235e4ff7a7f8501c47b721ffe12f9795ec50a3c27a5d7b9bb`. The publisher checks the fixed rankings and official submission digest.
