#!/usr/bin/env bash
# new retriever (out_v2) features on v3 candidates + test ranker; then dense-neighbour sources from out_v2
cd ~/dz/code
python nnfeat.py v3 ~/dz/nn/out_v2 nn2 2>&1 | tail -2
python src2block.py v3 nn2s ~/dz/src/nn2 2>&1 | tail -1
python rank3.py v3 cooc,nn,ver,seqsc,xenc,prf,nn2,nn2s 10000 50000 1200 --name _t1 --submit v3t1 2>&1 | grep -v Warning | tail -8
python dense_knn.py src dnn '{"variant":"full","cos":true,"K":200,"g":8.0}' ~/dz/nn/out_v2 2>&1 | tail -2
python dense_knn.py src dhy '{"variant":"full","cos":true,"K":1000,"g":10.0,"lam":0.2,"mix":{"tw":0.91,"ta":0.58,"gp":1.43}}' ~/dz/nn/out_v2 2>&1 | tail -2
echo JOB_DONE
