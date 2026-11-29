# Thunder Compute Deezer v3t3 recovery

This directory restores the Thunder Compute workflow described in `../submissions_v2/HANDOFF.md`. It uses that workflow’s independent 10,000-playlist validation split. The recorded harmonic score is **0.2228249606**, with **0.2499020019 NDCG@50** and **0.2010419383 Recall@50**. These are validation measurements.

- [PIPELINE.md](PIPELINE.md) explains the candidate sources, feature blocks, checkpoints, split, and original GPU build commands.
- `dz/code`, `dz/nn`, `dz/xenc`, `dz/seq`, `dz/title`, and `dz/rk` preserve the GPU project layout.
- `dz/feat` contains the exact v3t3 XGBoost booster, test feature blocks, and saved validation candidate scores. `dz/proc` contains the encoded playlist data and ID mappings.
- `dz/nn/out/model.pt` is the original retriever. `dz/nn/out_v2/model_0.pt` and `model_1.pt` are the two selected retrievers in concatenation order. `dz/xenc/v3_x2a_f0of5_s0.pt` through `v3_x2a_f4of5_s0.pt` are the five selected cross-encoder folds. The `v3_main_A.pt` and `v3_main_B.pt` folds produce the earlier cross-encoder feature block.
- `SOURCE_MANIFEST.json` records byte counts, SHA-256 hashes, and the original runtime. The resumable copy is in `tools/pull_thunder.py`. Keep an existing owner-only SSH key and pinned known-host file outside the recovered project.

## Replay the winning CSV on Windows

Run from the workspace root in PowerShell. This uses the saved XGBoost booster and test feature arrays to reproduce the 350,000 prediction rows on CPU.

```powershell
python -m venv thunder_v2/.venv
& thunder_v2/.venv/Scripts/python.exe -m pip install -r thunder_v2/requirements-replay.txt
& thunder_v2/.venv/Scripts/python.exe thunder_v2/tools/replay_v3t3.py `
  --verify-against thunder_v2/dz/sub/v3t3.csv
& thunder_v2/.venv/Scripts/python.exe thunder_v2/tools/audit_v3t3.py `
  --output thunder_v2/VALIDATION_REPLAY.json
```

The replay writes `dz/sub/v3t3_replay.csv`. The original expected SHA-256 is `d4987315d24ebbdd8809e989393d0543ee519badf939d7a7a72a59627f41cf7c`. The audit independently recalculates the six-scenario weighted validation metric from the saved prediction arrays and original hidden-track masks.

Full retraining uses the Linux GPU layout and CUDA runtime in the pipeline guide. Raw organizer shards, large training-feature matrices, and derived retrieval embeddings can be regenerated or restored from the original authorized artifacts when retraining. The local CPU replay already contains the winning run’s inference inputs.
