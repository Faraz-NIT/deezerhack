#!/bin/bash
# Follow-up job: final WRMF (256 factors) + EASE at 60k items, lists + candidate scores, then rebuild the v3 seqsc block.
cd ~/dz/seq
export OMP_NUM_THREADS=2 SEQ_BS=64
while pgrep -f "wrmf_train.py wx" > /dev/null; do sleep 3; done
python3 wrmf_train.py wrmf 256 3 1000 1 2 --save > wrmf_final.log 2>&1
(python3 ease2_build.py ease60 60000 0 6 --deliver v3 > e60.log 2>&1) &
python3 run.py both wrmf > run_wrmf.log 2>&1
python3 cs_run.py v3 wrmf > cs_wrmf.log 2>&1
wait
python3 cs_assemble.py v3 fwd,sym,fwdonly,meta,artcf,ease,wrmf,ease60 > cs_asm2.log 2>&1
echo JOB2_DONE >> cs_asm2.log
