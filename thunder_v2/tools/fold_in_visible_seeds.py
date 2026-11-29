"""Adapt a frozen playlist query using only its observed songs and the native item tower."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from bag_wider_interest import select_rows
from directional_sequence_control import export, read_panel, score, validate_lists
from item_effect_rerank import rerank
from paired_playlist_score import evaluate


ARMS=("ridge","centroid","permuted_ridge")
WEIGHTS=(0.,.006,.02,.06,.14)
FIT=np.r_[10_000:50_000,80_000:110_000]


def gather_seeds(ptr,idx,rows,limit):
    visible=np.full((len(rows),25),-1,np.int32)
    for j,r in enumerate(rows):
        a,b=ptr[r:r+2]
        seeds=np.unique(idx[a:b])
        valid=seeds[(seeds>=0)&(seeds<limit)]
        visible[j,:len(valid)]=valid
    return visible


def fold(query,seed,visible,target,arm):
    active=visible[:,:,None]
    support=F.normalize(seed,dim=-1)*active
    similarity=(support*F.normalize(query,dim=-1)[:,None,:]).sum(-1)
    margins=(target[:,None]-similarity).clamp_min(0.)*visible
    if arm=="centroid":
        delta=support.sum(1)
    else:
        gram=support@support.transpose(1,2)
        gram.diagonal(dim1=1,dim2=2).add_(.5)
        coefficients=torch.linalg.solve(gram,margins.unsqueeze(-1))
        delta=(support*coefficients).sum(1)
    # Scale the unit-length change by unmet support evidence, equally for both estimators.
    strength=margins.sum(1)/visible.sum(1).clamp_min(1)
    return F.normalize(delta,dim=-1),strength


class QueryBank:
    def __init__(self,args):
        path=args.root/"nn/out_v2"
        self.size=args.limit
        self.item=np.load(path/"item_emb.npy",mmap_mode="r")
        self.h=np.load(path/"q_holdout.npy",mmap_mode="r")
        self.test=np.load(path/"q_test.npy",mmap_mode="r")
        if self.h.shape!=(110000,self.item.shape[1]) or len(self.test)!=7000:
            raise ValueError("Mismatched native queries")
        self.device=torch.device("cuda")
        rng=np.random.default_rng(385941)
        training=np.sort(rng.choice(FIT,12000,replace=False))
        with np.load(args.root/"proc/holdout.npz") as z:
            seeds=gather_seeds(z["seed_ptr"],z["seed_idx"],training,self.size)
            scenarios=z["scenario"][training]
        matches=[[] for _ in range(6)]
        for first in range(0,len(training),256):
            rows=training[first:first+256]
            block=seeds[first:first+len(rows)]
            q=F.normalize(self.tensor(self.h[rows]),dim=-1)
            s=F.normalize(self.tensor(self.item[block.clip(min=0)]),dim=-1)
            sim=(q[:,None,:]*s).sum(-1).cpu().numpy()
            for k in range(6):
                m=(scenarios[first:first+len(rows)]==k)[:,None]&(block>=0)
                if m.any():
                    matches[k].append(sim[m])
        self.target=np.array([np.quantile(np.concatenate(v),.8) if v else 0. for v in matches],np.float32)
        self.scale=np.array([max(.02,np.mean(np.maximum(t-np.concatenate(v),0))) if v else 1.
                             for t,v in zip(self.target,matches,strict=True)],np.float32)

    def tensor(self,array):
        return torch.as_tensor(array.astype(np.float32),device=self.device)

    def evidence(self,f,official=False):
        n=len(f["rows"])
        changes={arm:np.zeros(f["ids"].shape,np.float32) for arm in ARMS}
        seeds=gather_seeds(f["seed_ptr"],f["seed_idx"],np.arange(n),self.size)
        # The control changes only the playlist identity, retaining scenario and support width.
        control=seeds.copy()
        lengths=(seeds>=0).sum(1)
        rng=np.random.default_rng(79817)
        for k in range(6):
            for length in np.unique(lengths[f["scenario"]==k]):
                indexes=np.flatnonzero((f["scenario"]==k)&(lengths==length))
                perm=rng.permutation(indexes)
                control[perm]=seeds[np.roll(perm,1)]
        mappings=self.test if official else self.h
        for start in range(0,n,64):
            stop=min(n,start+64)
            sl=slice(start,stop)
            q=self.tensor(mappings[f["rows"][sl]])
            k=f["scenario"][sl]
            target=self.tensor(self.target[k])
            ids=f["ids"][sl]
            if np.any(ids>=self.size):
                raise ValueError("Candidate outside metadata catalog")
            candidates=F.normalize(self.tensor(self.item[ids.clip(min=0)]),dim=-1)
            for arm in ARMS:
                visible=(control if arm=="permuted_ridge" else seeds)[sl]
                s=self.tensor(self.item[visible.clip(min=0)])
                direct,confidence=fold(q,s,torch.as_tensor(visible>=0,device=self.device),target,arm)
                raw=(candidates@direct.unsqueeze(2)).squeeze(2).cpu().numpy()
                gain=np.clip(confidence.cpu().numpy()/self.scale[k],0.,2.)
                for j,length in enumerate(f["lengths"][sl]):
                    if gain[j] and length>=50:
                        v=raw[j,:length]
                        low,mid,high=np.quantile(v,[.1,.5,.9])
                        changes[arm][start+j,:length]=gain[j]*np.clip((v-mid)/max(high-low,1e-5),-1.5,1.5)
        return changes


def main(args):
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    manifest=json.loads((args.panels/"manifest.json").read_text())
    if not manifest["complete"] or abs(manifest["validation_score"]-args.parent_score)>1e-12:
        raise ValueError("Incorrect frozen parent")
    read=lambda name:read_panel(args.panels/(name+".npz"))
    bank=QueryBank(args)
    dev=select_rows(read("development_60000_65000"),62000,65000)
    changes=bank.evidence(dev)
    split=dev["rows"]<63500
    tuning={}
    for arm in ARMS:
        tuning[arm]={}
        for w in WEIGHTS:
            top=rerank(dev,changes[arm],w)
            tuning[arm][w]=[score(dev,top,mask)["overall"]["score"] for mask in (split,~split)]
    arm,w=max(((a,v) for a in ARMS for v in WEIGHTS),key=lambda p:(tuning[p[0]][p[1]][0],-p[1]))
    confirmed=w>0 and tuning[arm][w][1]>tuning[arm][0.][1]
    fixed=read("validation")
    base=score(fixed,fixed["final_ids"])
    if abs(base["overall"]["score"]-args.parent_score)>1e-12:
        raise ValueError("Fixed parent replay failed")
    changes=bank.evidence(fixed)
    predictions={a:rerank(fixed,changes[a],w or .02) for a in ARMS}
    for top in predictions.values():
        validate_lists(fixed,top)
    metrics={a:score(fixed,top) for a,top in predictions.items()}
    promoted=confirmed and arm!="permuted_ridge" and metrics[arm]["overall"]["score"]>args.parent_score
    result=dict(selected=[arm,w],confirmed=confirmed,promoted=promoted,development=tuning,parent=base,validation=metrics,
                diagnostic_strength=w or .02,target_similarity=bank.target.tolist(),confidence_scale=bank.scale.tolist(),
                paired=evaluate(fixed,predictions[arm],600,9921),calibration_queries=12000,kernel_ridge=.5)
    if promoted:
        np.savez_compressed(args.out/"validation_top50.npz",rows=fixed["rows"],top50=predictions[arm])
        for name in ("reserve_65000_70000","test"):
            f=read(name)
            d=bank.evidence(f,official=name=="test")
            top=rerank(f,d[arm],w)
            validate_lists(f,top)
            if np.any(top>=args.limit):
                raise ValueError("Invalid ranked track")
            if name=="test":
                result["csv_sha256"]=export(args.root,args.out/"submission.csv",f,top)
            else:
                result["reserve"]={"parent":score(f,f["final_ids"]),"challenger":score(f,top)}
    (args.out/"metrics.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(selected=[arm,w],promoted=promoted,fixed={a:m["overall"]["score"] for a,m in metrics.items()})),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--panels",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--parent-score",type=float,required=True)
    p.add_argument("--limit",type=int,default=8249131)
    main(p.parse_args())
