#!/usr/bin/env bash
cd ~/dz/code
P1=xenc2 python prf.py src prf2 '{"k":20,"lam":0.6,"rho":0.95}' 2>&1 | grep -v '⚡' | tail -2
python src2block.py v3 prf2 ~/dz/src/prf2 2>&1 | tail -1
echo PRF2_DONE
