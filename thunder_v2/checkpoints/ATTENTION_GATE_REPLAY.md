# Seed-attention checkpoint

The frozen gate scored 0.22753985597808288 on 10,000 validation playlists. The package depends on the parent archive `wide-interest-val0.22752138.tar.gz` and the original Deezer feature tree on Thunder. The large item embeddings and feature matrices are listed in the parent manifest. Both archives retain paths relative to `~/dz`.

Run these commands from a copy of the original project tree after restoring the parent and this overlay. The archived official submission provides a byte-for-byte comparison.

```bash
cd ~/dz
research=experiment_parallel/research_next
export PYTHONPATH="$PWD/$research/cross_gate:$PWD/$research/scenario"
python3 "$research/cross_gate/gate_cross_attention.py" \
  --reference "$research/interest_width_heads" \
  --cache "$research/cross_transfer/correction_cache" \
  --output "$research/cross_gate/run" \
  --export-only --submission "$research/cross_gate/replayed.csv"
sha256sum "$research/cross_gate/replayed.csv"
```

The expected SHA-256 is `fcdeb7ea3968b12f9510663a75d64a10424388f97a3affb2ca2c0210ffc4fc24`. The saved validation predictions include the parent, the constant-strength attention comparison and the development-selected gate. The gate applies a strength of 0.15 on eligible playlists where its estimated utility exceeds 0.0002.
