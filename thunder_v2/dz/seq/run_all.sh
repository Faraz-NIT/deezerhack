#!/bin/bash
# Regenerate every deliverable in ~/dz/seq/out from the tuned params_*.json (about 25 min on a shared A100).
# Tuning (optional, rewrites params_<name>.json): python3 tune.py fwd 6000 2 ; tune.py sym,meta 6000 2 ; tune.py fwdonly 6000 1 ; tune.py artcf 6000 1
set -e
cd ~/dz/seq
export SEQ_BS=${SEQ_BS:-64}            # query batch for dense [B, 8.3M] matrices (64 -> ~6 GB GPU, 100 -> ~7.5 GB)
[ -f ease_B.npy ] || python3 ease_build.py 40000 4000      # EASE closed form, top-40k tracks (peak ~16 GB GPU for ~1 min)
python3 run.py both fwd,sym,meta,ease,fwdonly,artcf 300    # per-scorer top-300 lists for holdout (110k) and test (7k)
python3 blend.py                                           # blend top-500 + metrics.json
python3 check.py
