"""Test residual towers on the incumbent's slates and retrieve from all eligible songs."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from cache_interest_width_heads import write_panel
from directional_sequence_control import export,read_panel,score,validate_lists
from export_interest_union import load_near
from item_effect_rerank import rerank
from paired_playlist_score import evaluate
from retrain_residual_towers import ARMS, Gallery, Model, SIZE, WIDTH, cpu_load, cuda, save_json, sha
from spectral_playlist_graph import PANELS


WEIGHTS=(0.,.005,.0125,.025,.05,.1,.2)
METHODS=("native",*ARMS)
DEPTH=120


def parent(args,name):
    if name=="reserve_65000_70000" and args.reserve.is_file():
        return args.reserve
    return args.parent/(name+".npz")


@torch.inference_mode()
def correction(f,models,gallery,queries):
    idx=f["ids"];rows=f["rows"];sc=f["scenario"]
    updates={arm:np.zeros(idx.shape,np.float32) for arm in ARMS}
    for start in range(0,len(rows),96):
        s=slice(start,min(start+96,len(rows)))
        ids=idx[s]
        features=gallery.feat[cuda(ids.clip(min=0)).long()]
        q=cuda(queries[rows[s]])
        cases=cuda(sc[s])
        for arm,m in models.items():
            raw=m.delta(q,cases,features,gallery.proj).cpu().numpy()
            for j,n in enumerate(f["lengths"][s]):
                vals=raw[j,:n]
                lo,mid,hi=np.quantile(vals,[.1,.5,.9])
                updates[arm][start+j,:n]=np.clip((vals-mid)/max(1.e-6,hi-lo),-1.5,1.5)
    return updates


def check(args,models,gallery,q,qtest):
    dev=read_panel(parent(args,"development_60000_65000"))
    masks=((dev["rows"]>=62000)&(dev["rows"]<63500),dev["rows"]>=63500)
    signals=correction(dev,models,gallery,q)
    tuning={}
    for arm in ARMS:
        tuning[arm]={}
        for w in WEIGHTS:
            ranks=rerank(dev,signals[arm],w)
            tuning[arm][w]=[score(dev,ranks,h)["overall"] for h in masks]
    arm,w=max(((a,v) for a in ARMS for v in WEIGHTS),key=lambda t:(tuning[t[0]][t[1]][0]["score"],-t[1]))
    confirmed=w>0 and tuning[arm][w][1]["score"]>tuning[arm][0.][1]["score"]
    diagnostic=w or .025
    record={"development":tuning,"selection_rows":[62000,63500],"confirmation_rows":[63500,65000],"selected":[arm,w],
            "confirmed":bool(confirmed),"diagnostic_weight":diagnostic,"training_sha256":sha(args.fit/"training.json")}
    save_json(args.out/"same_slate.json",record)
    print("Locked same-slate",arm,w,"confirmation",confirmed,flush=True)
    del dev,signals
    for name,key in (("validation","fixed"),("reserve_65000_70000","reserve")):
        f=read_panel(parent(args,name))
        d=correction(f,models,gallery,q)
        old=f["final_ids"]
        ranks={a:rerank(f,x,diagnostic) for a,x in d.items()}
        for z in ranks.values(): validate_lists(f,z)
        record[key]={"native_checkpoint":score(f,old)["overall"],**{a:score(f,v)["overall"] for a,v in ranks.items()}}
        if key=="fixed":
            if abs(record[key]["native_checkpoint"]["score"]-.2278138917706327)>1e-12:
                raise ValueError("Saved native checkpoint failed exact reproduction")
            record["paired_to_parent"]=evaluate(f,ranks[arm],600,63221)
            record["joint_vs_query_paired"]=evaluate(dict(f,final_ids=ranks["query_only"]),ranks["joint"],600,43221)
            np.savez_compressed(args.out/"validation_top50.npz",rows=f["rows"],parent=old,**ranks)
            record["fixed_sha256"]=sha(args.out/"validation_top50.npz")
        else:
            record["reserve_source"]=str(parent(args,name))
    record["promoted"]=bool(confirmed and record["fixed"][arm]["score"]>record["fixed"]["native_checkpoint"]["score"])
    if record["promoted"]:
        path=args.out/"panels";path.mkdir()
        near=load_near(args.root)
        manifest={"validation_score":record["fixed"][arm]["score"],"metadata_count":SIZE,"complete":True,"files":{},
                  "source_parent":str(args.parent),"arm":arm,"weight":w}
        for name in PANELS:
            f=read_panel(parent(args,name))
            delta=correction(f,models,gallery,qtest if name=="test" else q)[arm]
            ranks=rerank(f,delta,w)
            validate_lists(f,ranks)
            out={k:v.copy() for k,v in f.items()}
            for i,n in enumerate(f["lengths"]):
                base=f["scores"][i,:n]
                values=base+w*max(base[0]-base[49],1e-5)*delta[i,:n]
                order=np.argsort(-values,kind="stable")
                out["ids"][i,:n],out["scores"][i,:n]=f["ids"][i,:n][order],values[order]
            out["final_ids"]=ranks
            if name=="test":
                record["submission_sha256"]=export(args.root,args.out/"submission.csv",f,ranks)
                out["submission_sha256"]=np.asarray(record["submission_sha256"])
            file=path/(name+".npz")
            write_panel(file,out,near)
            manifest["files"][file.name]={"sha256":sha(file),"rows":[int(f["rows"][0]),int(f["rows"][-1])+1]}
        save_json(path/"manifest.json",manifest)
    save_json(args.out/"same_slate.json",record)
    print("Same-slate fixed",record["fixed"],"reserve",record["reserve"],"promoted",record["promoted"],flush=True)


def seed_matrix(f):
    n=len(f["rows"])
    matrix=np.full((n,25),-1,np.int32)
    for i,(a,b) in enumerate(zip(f["seed_ptr"][:-1],f["seed_ptr"][1:],strict=True)):
        matrix[i,:b-a]=f["seed_idx"][a:b]
    return matrix


@torch.inference_mode()
def render(args,models,gallery,q,qtest):
    out=args.proposals
    out.mkdir(parents=True,exist_ok=True)
    start=monotonic()
    delta_item=torch.empty((SIZE,WIDTH),device="cuda",dtype=torch.bfloat16)
    for low in range(0,SIZE,65536):
        s=slice(low,min(low+65536,SIZE))
        with torch.autocast("cuda",dtype=torch.bfloat16):
            delta_item[s]=models["joint"].item_change(gallery.feat[s])
    work=(("test","test"),) if args.test_only else (("development","development_60000_65000"),("validation","validation"),("reserve","reserve_65000_70000"))
    for label,name in work:
        f=read_panel(parent(args,name))
        rows=f["rows"]
        samples=cuda((qtest if name=="test" else q)[rows])
        cases=cuda(f["scenario"])
        seeds=seed_matrix(f)
        estimates={k:[] for k in METHODS}
        scores={k:[] for k in METHODS}
        for begin in range(0,len(rows),256):
            end=min(begin+256,len(rows));s=slice(begin,end)
            sample=samples[s];n=len(sample)
            mask=seeds[s]
            ids=torch.arange(n,device="cuda")
            best={k:torch.full((n,DEPTH),-torch.inf,device="cuda") for k in METHODS}
            places={k:torch.full((n,DEPTH),-1,device="cuda",dtype=torch.long) for k in METHODS}
            with torch.autocast("cuda",dtype=torch.bfloat16):
                q0,joint=models["joint"].query(sample,cases[s],gallery.proj)
                _,query_only=models["query_only"].query(sample,cases[s],gallery.proj)
            for lo in range(0,SIZE,65536):
                hi=min(lo+65536,SIZE)
                sl=slice(lo,hi)
                raw=(sample.half()@gallery.items[sl].T+gallery.bias[sl]).float()
                r,c=np.nonzero((mask>=lo)&(mask<hi))
                if len(r):
                    raw[cuda(r).long(),cuda(mask[r,c]-lo).long()]=-torch.inf
                compact=gallery.feat[sl,:WIDTH].to(torch.bfloat16).T
                for k in METHODS:
                    if k=="native":
                        values=raw
                    elif k=="query_only":
                        values=raw+(query_only.bfloat16()@compact).float()/WIDTH**.5
                    else:
                        extra=(joint.bfloat16()@compact).float()+((q0+joint).bfloat16()@delta_item[sl].T).float()
                        values=raw+extra/WIDTH**.5
                    v,p=values.topk(DEPTH,dim=1)
                    pool=torch.cat((best[k],v),1)
                    together=torch.cat((places[k],p+lo),1)
                    best[k],keep=pool.topk(DEPTH,dim=1)
                    places[k]=together[ids[:,None],keep]
            for k in METHODS:
                estimates[k].append(places[k].int().cpu().numpy())
                scores[k].append(best[k].cpu().numpy())
        result={"rows":rows,"eligible_catalog":np.asarray(SIZE)}
        for k in METHODS:
            ids=np.concatenate(estimates[k]);v=np.concatenate(scores[k])
            if (np.any(ids<0) or np.any(ids>=SIZE) or np.any(np.diff(np.sort(ids,axis=1),axis=1)==0)
                    or not np.isfinite(v).all() or np.any((ids[:,:,None]==seeds[:,None,:]).any(2))):
                raise ValueError("Ineligible gallery retrieval")
            result[k+"_ids"],result[k+"_scores"]=ids,v
        np.savez_compressed(out/(label+".npz"),**result)
        print("Exact catalog complete",label,len(rows),"seconds",round(monotonic()-start,1),"GiB",round(torch.cuda.max_memory_reserved()/1024**3,2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--parent",type=Path,default=Path("/dev/shm/deezer_native_sl001_round13_heads"))
    p.add_argument("--reserve",type=Path,default=Path("/dev/shm/deezer_native_aligned_reserve_r13/reserve_65000_70000.npz"))
    p.add_argument("--fit",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--proposals",type=Path,required=True)
    p.add_argument("--test-only",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(20*1024**3/torch.cuda.get_device_properties(0).total_memory)
    class Fit:
        root=args.root
        out=args.fit
    gallery=Gallery(Fit())
    models={}
    for arm in ARMS:
        z=torch.load(args.fit/(arm+".pt"),weights_only=True,map_location="cpu")
        m=Model(arm);m.load_state_dict(z["state"]);models[arm]=m.cuda().eval()
    q,qtest=[cpu_load(args.root/"nn/out_v2"/f"q_{split}.npy") for split in ("holdout","test")]
    if not args.test_only:
        args.out.mkdir(parents=True,exist_ok=False)
        check(args,models,gallery,q,qtest)
    render(args,models,gallery,q,qtest)
