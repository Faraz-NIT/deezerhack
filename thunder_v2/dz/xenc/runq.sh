#!/usr/bin/env bash
# usage: runq.sh <par> <file with one "name|args" per line>   -> runs fold-0-of-2 validation-only experiments, <par> at a time
cd ~/dz/xenc
par=$1; f=$2
grep -v '^#' "$f" | grep . | xargs -P "$par" -I{} bash -c 'l="{}"; n="${l%%|*}"; a="${l#*|}"; OMP_NUM_THREADS=1 python3 xenc.py v3 fold 0 --nfold 2 --valonly 1 --run "$n" $a > "exp_$n.log" 2>&1'
echo queue done
