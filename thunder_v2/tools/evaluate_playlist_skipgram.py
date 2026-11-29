"""Evaluate sparse skip-gram models on eligible parent slates and a restricted catalog."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from bag_wider_interest import select_rows
from directional_sequence_control import export, read_panel, score, validate_lists
from item_effect_rerank import rerank, truth
from paired_playlist_score import evaluate
from tail_ceiling import DISCOUNT,IDEAL
from train_playlist_skipgram import ARMS


GRID=(0.,.006,.02,.06,.14)


def evidence(frame,model,mapping,standalone=False,representation="predictive"):
    with np.load(model) as z:
        vocab=z["vocab"]
        item=torch.as_tensor(z["output"],device="cuda").float()
        source=torch.as_tensor(z["input"],device="cuda").float()
        frequency=z["frequency"]
    if representation=="input_cosine":
        source=torch.nn.functional.normalize(source)
        item=source
    adjustment=np.zeros(frame["ids"].shape,dtype=np.float32)
    native=[]
    additional=0
    outside_pool=0
    outside_pool_hits=0
    for start in range(0,len(adjustment),128):
        stop=min(start+128,len(adjustment))
        seeds=[]
        for i in range(start,stop):
            lo,hi=frame["seed_ptr"][i:i+2]
            idx=np.unique(mapping[frame["seed_idx"][lo:hi]])
            seeds.append(idx[idx>=0])
        padded=np.zeros((len(seeds),max(1,max(map(len,seeds)))),np.int32)
        weight=np.zeros(padded.shape,np.float32)
        for i,row in enumerate(seeds):
            if len(row):
                padded[i,:len(row)]=row
                raw=np.maximum(1,frequency[row]).astype(np.float32)**-.12
                weight[i,:len(row)]=raw/raw.sum()
        q=(source[torch.as_tensor(padded,device="cuda").long()]*torch.as_tensor(weight,device="cuda")[:,:,None]).sum(1)
        ids=frame["ids"][start:stop]
        idx=mapping[ids.clip(min=0)]
        slots=torch.as_tensor(idx.clip(min=0),device="cuda").long()
        raw=(q[:,None,:]*item[slots]).sum(2).cpu().numpy()
        for i,row in enumerate(seeds):
            supported=(ids[i]>=0)&(idx[i]>=0)
            if len(row) and supported.sum()>=5:
                v=raw[i,supported]
                lo,mid,hi=np.quantile(v,[.1,.5,.9])
                adjustment[start+i,supported]=np.clip((v-mid)/max(hi-lo,1e-6),-1.5,1.5)
        if standalone and start<2048:
            full=q@item.T
            rr,cc=np.nonzero(weight)
            full[torch.as_tensor(rr,device="cuda"),torch.as_tensor(padded[rr,cc],device="cuda").long()]=-torch.inf
            tops=vocab[full.topk(50,dim=1).indices.cpu().numpy()]
            for i,row in enumerate(seeds):
                if len(row):
                    g=truth(frame,start+i)
                    hit=np.isin(tops[i],g)
                    native.append((hit@DISCOUNT/IDEAL[min(50,len(g))],hit.sum()/len(g)))
                    parent=frame["final_ids"][start+i]
                    additional+=int((hit&~np.isin(tops[i],parent)).sum())
                    existing=np.r_[parent,frame["ids"][start+i,:frame["lengths"][start+i]]]
                    if frame["near_weights"][start+i]:
                        existing=np.r_[existing,frame["near_ids"][start+i]]
                    outsider=~np.isin(tops[i],existing)
                    outside_pool+=int(outsider.sum())
                    outside_pool_hits+=int((hit&outsider).sum())
    mean=np.mean(native,axis=0).tolist() if native else []
    return adjustment,dict(queries=len(native),mean_ndcg_recall=mean,extra_hits_outside_parent=additional,
                           slots_outside_candidate_pool=outside_pool,hits_outside_candidate_pool=outside_pool_hits)


def main(args):
    args.out.mkdir(exist_ok=False,parents=True)
    meta=json.loads((args.panels/"manifest.json").read_text())
    if not meta["complete"]:
        raise ValueError("Incomplete parent")
    with np.load(args.models/(ARMS[0]+".npz")) as z:
        vocab=z["vocab"]
    mapping=np.full(len(np.load(args.root/"proc/track_artist.npy",mmap_mode="r")),-1,dtype=np.int32)
    mapping[vocab]=np.arange(len(vocab))
    read=lambda name:read_panel(args.panels/(name+".npz"))
    dev=select_rows(read("development_60000_65000"),62000,65000)
    fixed=read("validation")
    base=score(fixed,fixed["final_ids"])
    if abs(base["overall"]["score"]-meta["validation_score"])>1e-12:
        raise ValueError("Incorrect parent")
    grid={}
    for name in ARMS:
        d,_=evidence(dev,args.models/(name+".npz"),mapping,representation=args.representation)
        grid[name]={}
        for w in GRID:
            top=rerank(dev,d,w)
            grid[name][w]={label:score(dev,top,mask)["overall"]["score"] for label,mask in
                (("selection",dev["rows"]<63500),("confirmation",dev["rows"]>=63500))}
    choice=max(((a,w) for a in ARMS for w in GRID),key=lambda k:(grid[k[0]][k[1]]["selection"],-k[1]))
    arm,w=choice
    confirmed=w>0 and grid[arm][w]["confirmation"]>grid[arm][0.]["confirmation"]
    ranked,scores,native={},{},{}
    for name in ARMS:
        d,native[name]=evidence(fixed,args.models/(name+".npz"),mapping,True,args.representation)
        ranked[name]=rerank(fixed,d,w or .02)
        validate_lists(fixed,ranked[name])
        scores[name]=score(fixed,ranked[name])
    result=dict(representation=args.representation,development=grid,selected=choice,confirmed=confirmed,parent=base,validation=scores,diagnostic_weight=w or .02,
                standalone_common_seeded_fixed_first_2048=native)
    result["promoted"]=confirmed and scores[arm]["overall"]["score"]>base["overall"]["score"]
    if result["promoted"]:
        result["paired"]=evaluate(fixed,ranked[arm],600,3727)
        np.savez_compressed(args.out/"validation_top50.npz",rows=fixed["rows"],top50=ranked[arm])
        for name in ("reserve_65000_70000","test"):
            f=read(name)
            d,_=evidence(f,args.models/(arm+".npz"),mapping,representation=args.representation)
            top=rerank(f,d,w)
            validate_lists(f,top)
            if np.any(top>=meta["metadata_count"]):
                raise ValueError("Ineligible track")
            if name=="test":
                result["submission_sha256"]=export(args.root,args.out/"submission.csv",f,top)
            else:
                result["reserve"]=dict(parent=score(f,f["final_ids"]),selected=score(f,top))
    (args.out/"metrics.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(selected=choice,promoted=result["promoted"],scores={k:v["overall"]["score"] for k,v in scores.items()})),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--panels",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--representation",choices=("predictive","input_cosine"),default="predictive")
    main(p.parse_args())
