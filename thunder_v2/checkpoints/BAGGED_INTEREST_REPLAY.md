# Resampled playlist ranker checkpoint

The model averages candidate logits from two 210-tree LambdaMART models. Each model uses a separate playlist-level bootstrap from the same 64,000 training playlists and weights the six scenarios to match the challenge mix. The resulting shortlist receives 25% weight when combined with the previous attention-gated ensemble. The sparse playlist-matching action stays specific to each playlist.

The fixed validation score is 0.2276297393899391. Each bootstrap model, the selected settings, validation rankings and official submission are included in this overlay. Restore the parent archives from their manifests and retain the original feature matrices in the Deezer project tree.

The following command rebuilds the successor ranking panels and verifies the official submission digest against the run report. Run it from the original project root with a new output directory.

```bash
cd ~/dz
research=experiment_parallel/research_next
export PYTHONPATH="$PWD/$research/bag_interest:$PWD/$research/sequence_controls:$PWD/$research/cross_gate:$PWD/$research/scenario"
python3 "$research/bag_interest/publish_bag_heads.py" \
  --parent "$research/attention_gate_heads" \
  --fit "$research/bag_interest/results" \
  --output "$research/bag_interest/replayed_heads"
```

The selected track lists and corresponding official CSV are in `experiment_parallel/research_next/bag_interest/results`. The paired bootstrap analysis is in `paired_report.json`.
