#!/usr/bin/env bash
# usage: pipe.sh <tag> <C> <ntrain> <rounds> <submit-name> <source args...>
set -euo pipefail
cd ~/dz/code
tag=$1; C=$2; ntr=$3; rounds=$4; sub=$5; shift 5
python build.py "$tag" "$C" "$@" 2>&1 | tail -4
python cooc.py "$tag" 1000 | tail -1 &
python nnfeat.py "$tag" | tail -1 &
wait
python rank2.py "$tag" "$ntr" rank:ndcg "$rounds" --extra cooc,nn --submit "$sub" 2>&1 | grep -v Warning | tail -8
