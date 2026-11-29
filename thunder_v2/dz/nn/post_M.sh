#!/bin/bash
# Runs after the multimodal training (pid given as $1) exits: publish M to out_mm, validate ensembles, tail candidates.
cd ~/dz/nn
while kill -0 "$1" 2>/dev/null; do sleep 5; done
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
CK=~/dz/nn/runM/best.pt
python3 infer.py --ckpt $CK --out ~/dz/nn/out_mm > infer_mm.log 2>&1 &
python3 embed_pl.py --ckpt $CK --out ~/dz/nn/out_mm > embed_mm.log 2>&1 &
wait
python3 ens.py --ckpts ~/dz/nn/runB/last.pt $CK --ws 1,1 > ens_BM.log 2>&1
python3 ens.py --ckpts ~/dz/nn/runB/last.pt ~/dz/nn/runC/last.pt $CK --ws 1,1,1 1,0.7,1 > ens_BCM.log 2>&1
python3 tail_cands.py --dir ~/dz/nn/out_mm > tail_mm.log 2>&1
echo ALLDONE > post_M.done
