# Wider playlist ranker trained on 32,000 playlists

This model adds a 200-tree, 52-feature LambdaMART ranker to the 0.22762974 ensemble. It uses the same two retrieval towers, candidate sources and sparse playlist-matching policy as its parent. Its training set contains 32,000 masked playlists drawn with seed 43621 from rows 10,000–59,999 and 80,000–109,999. The fit weights account for scenario prevalence and the number of hidden tracks. Before producing its official submission, the final step restricts the candidates to all 8,249,131 tracks in the original metadata.

Across the full development grid, the best selection score belonged to the original 52-feature specification at a 12% blend. That blend also beat its parent on the separate confirmation slice. The 38 additional features in the other experiment are studied in the archived comparison. They are unnecessary for replaying this checkpoint.

Restore the parent archives named in the checkpoint manifests under the original Deezer project root. The saved model and exact parent panels are in the overlay. Regenerating predictions also requires the original Thunder catalog, features, both retrieval towers and sparse ranking implementation. The official submission and validation rankings are included.

```bash
cd ~/dz
W="$PWD/experiment_parallel/research_next"
export PYTHONPATH="$W/bag_interest:$W/scenario:$W/sequence_controls"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python3 "$W/joined_interest/join_interest_features.py" \
  --panels "$W/bagged_interest_heads" --out "$W/joined_interest/batch4" \
  --ensemble --publish "$W/joined_interest/replayed_plain_heads"
python3 "$W/joined_interest/metadata_catalog_heads.py" \
  --parent "$W/joined_interest/replayed_plain_heads" --out "$W/joined_interest/replayed_eligible_heads"
```

The upload file is `replayed_eligible_heads/submission.csv`. The intermediate ranker score was 0.2276403130376056. Restricting predictions to the original metadata and scoring again gives **0.2276405334840039**. The fixed score uses all original hidden targets. The original eligibility mask applies only to recommended tracks.
