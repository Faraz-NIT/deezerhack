# Scenario-weighted LambdaMART ensemble

The winning arm adds a 96-tree LambdaMART model trained on 24,000 masked playlists and 15,153,629 eligible candidate rows. It uses the 52 wider-candidate features, weights training groups by scenario and hidden-track count, and contributes 5% of the final pre-neighbor blend. It preserves the parent’s playlist-specific sparse matching decision. At the same weight, DART scored 0.22764601 and ordinary LambdaMART scored **0.22765407**.

The checkpoint contains both learned arms, the complete parent ranking panels, the evaluated top 50, the selected settings, the official CSV, its original-data audit, and the publishing source. Earlier checkpoints listed in the manifests and the original Thunder feature tables supply the shared retrieval and ranking components.

```bash
cd ~/dz
W="$PWD/experiment_parallel/research_next"
export PYTHONPATH="$W/dart_interest:$W/harmonic_tree:$W/bag_interest:$W/sequence_controls:$W/scenario"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python3 "$W/dart_interest/train_dart_interest.py" publish \
  --heads "$W/metadata_plain_interest_heads" --parent-score 0.2276405334840039 \
  --catalog-limit 8249131 --output "$W/dart_interest/results" \
  --successor "$W/dart_interest/replayed_heads"
```

The official submission has SHA-256 `a3a9a2fd4c98899fbb24a76ae59bc5a66d97bacf3cba71d5bbd6409cc2f74422`. The test panel replay independently verifies its ordering and checksum. The local validation score is the harmonic mean of NDCG@50 **0.25508474** and Recall@50 **0.20555013** after weighting the six masked scenarios to match the challenge.
