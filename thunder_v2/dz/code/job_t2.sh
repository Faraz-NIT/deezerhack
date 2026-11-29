#!/usr/bin/env bash
# wait for the dense sources, attach them as blocks, then test ranker restricted to each query's top-300 by cross-encoder
cd ~/dz/code
until grep -q JOB_DONE ~/dz/job_t1.log; do sleep 10; done
python src2block.py v3 dnn ~/dz/src/dnn 2>&1 | tail -1
python src2block.py v3 dhy ~/dz/src/dhy 2>&1 | tail -1
python rank3.py v3 cooc,nn,ver,seqsc,xenc 10000 50000 1200 --topk xenc_z:300 --name _t2base 2>&1 | grep -E 'RANKER3|best_it|rror'
python rank3.py v3 cooc,nn,ver,seqsc,xenc,prf,nn2,nn2s,dnn,dhy 10000 50000 1200 --topk xenc_z:300 --name _t2 --submit v3t2 2>&1 | grep -E 'RANKER3|best_it|top features|wrote|rror'
echo JOB2_DONE
