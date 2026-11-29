"""Calibrate outsider admissions while preserving the learned R16 order of other tracks."""

import argparse
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from train import ARMS, DISC, IDEAL, MIX, Features, load_panel, matrix


GRID = (float("inf"), 1., .5, 0., -.5, -1., -1.5)


def decisions(panel,data,logit):
    ptr=np.r_[0,np.cumsum(data["length"])]
    choices=[]
    for i,r in enumerate(panel[0]):
        cells=logit[ptr[i]:ptr[i+1]]
        if len(cells)<=120:
            choices.append(([],[],np.array([])))
            continue
        outside=120+np.argsort(-cells[120:],kind="stable")[:6]
        inside=40+np.argsort(cells[40:50],kind="stable")[:len(outside)]
        choices.append((data["ids"][ptr[i]+outside],inside,cells[outside]-cells[inside]))
    return choices


def materialize(choices,panel,t,h):
    rows,scene,_,base,_=panel
    ranks=base[:,:50].copy()
    vals=np.zeros((len(rows),2))
    recovered=displaced=swaps=0
    for i,(incoming,positions,advantage) in enumerate(choices):
        gold=h["hid_idx"][slice(*h["hid_ptr"][rows[i]:rows[i]+2])]
        count=int((advantage>t).sum())
        if count:
            # Preserve the R16 order of the retained songs. Most likely newcomer gets the highest open position.
            slots=np.sort(positions[:count])
            displaced+=np.isin(ranks[i,slots],gold).sum()
            recovered+=np.isin(incoming[:count],gold).sum()
            ranks[i,slots]=incoming[:count]
            swaps+=count
        hits=np.isin(ranks[i],gold)
        vals[i]=hits@DISC/IDEAL[min(50,len(gold))],hits.sum()/len(gold)
    d,r=MIX@np.stack([vals[scene==s].mean(0) for s in range(6)])
    return ranks,dict(harmonic=2*d*r/(d+r),ndcg=d,recall=r,gained=int(recovered),displaced=int(displaced),slots=swaps)


def run(args):
    args.out.mkdir(parents=True,exist_ok=True)
    models={}
    for arm in ARMS:
        m=xgb.Booster();m.load_model(args.model/(arm+".ubj"));models[arm]=m
    prior=np.load(args.model/"prior.npy")
    with np.load(args.root/"proc/holdout.npz") as z:
        h=dict(z)
    store=Features(args.root)
    report={}
    for name in ("select","confirmation","fixed","reserve","replication"):
        panel=load_panel(args,name,h)
        data=store.build(panel,h,prior)
        cand={k:decisions(panel,data,m.predict(matrix(data,k),output_margin=True)) for k,m in models.items()}
        if name=="select":
            grid={k:{str(t):materialize(c,panel,t,h)[1] for t in GRID} for k,c in cand.items()}
            lock={k:max(GRID,key=lambda t:(g[str(t)]["harmonic"],t)) for k,g in grid.items()}
            (args.out/"lock.json").write_text(json.dumps(dict(thresholds={k:str(v) for k,v in lock.items()},grid=grid),indent=2))
        arms=dict(parent=("enriched",np.inf),locked=("enriched",lock["enriched"]),
                  control=("basic",lock["basic"]),matched=("basic",lock["enriched"]),active=("enriched",-.5))
        ranks={};out={}
        for k,(a,t) in arms.items():
            ranks[k],out[k]=materialize(cand[a],panel,t,h)
        np.savez_compressed(args.out/(name+"_ranks.npz"),rows=panel[0],**ranks)
        report[name]=out
        (args.out/"metrics.json").write_text(json.dumps(report,indent=2))
        print(name,out["locked"],out["active"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--heads",type=Path,default=Path("/dev/shm/deezer_nonparam_gc/heads"))
    p.add_argument("--sources",type=Path,default=Path("/dev/shm/deezer_recent_round/cf/source_run"))
    p.add_argument("--model",type=Path,default=Path("run"))
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
