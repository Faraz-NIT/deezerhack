"""Train three matched extensions of a frozen standalone ranker on fresh identities."""
import argparse
import ctypes
import gc
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import xgboost as xgb

from train_remasked_recall_union import Donors, FEATURES, top
from remask_recall_benchmark import COUNTS
from cohort import digest, ORDINARY


ARMS=("refit","single","pair")
GRID=(0.,.25,.5,.75,1.)


def offers(d,vis,native,cpp,out):
    so=out/"pairs.so"
    subprocess.run(["g++","-shared","-std=c++17","-O3","-fopenmp","-fPIC",str(cpp),"-o",str(so)],check=True)
    lib=ctypes.CDLL(str(so.resolve()))
    ip,ix=d.train.indptr,d.train.indices
    sp,sx=d.inverted.indptr,d.inverted.indices
    arrays=[np.ascontiguousarray(v,np.int32) for v in (sp,sx,ip,ix,vis["seeds"],native[:,:120],vis["rows"])]
    n=len(native);ids=np.full((n,2,64),-1,np.int32); votes=np.zeros((n,2,64,2),np.float32)
    addr=lambda v:ctypes.c_void_p(v.ctypes.data)
    lib.retrieve(n,25,120,64,len(sp)-1,d.train.shape[0],*[addr(a) for a in arrays],3,addr(ids),addr(votes))
    depth=np.min((ids>=0).sum(2),axis=1)
    for i,k in enumerate(depth):
        ids[i,:,k:]=-1; votes[i,:,k:,:]=0
    return ids,votes,depth


def prepare(args,vis):
    root,out=args.root,args.out
    with np.load(out/"native.npz") as z: native,scores=z["ids"],z["scores"]
    qry=np.load(out/"queries.npy",mmap_mode="r")
    d=Donors(root)
    with np.load(root/"proc/holdout.npz") as z: all_hold=z["pl"]
    if np.intersect1d(d.rows,all_hold).size or len(d.rows)+len(all_hold)!=len(d.names):
        raise ValueError("Masked identities entered donor gallery")
    assert len(native)==len(vis["rows"])==len(qry)
    cpp=args.cpp
    ids,vote,depth=offers(d,vis,native,cpp,out)
    print("Prepared matched lists",np.count_nonzero(depth),flush=True)
    ptr=[0];items=[];chunks=[];evidence=[]
    for i,sc in enumerate(vis["scenario"]):
        k=depth[i]
        ext=ids[i,:,:k].reshape(-1)
        tracks,x=d.row(sc,vis["aliases"][i],vis["seeds"][i],native[i],scores[i],qry[i],extra_ids=ext)
        cols=np.zeros((len(tracks),6),np.float32)
        for side in range(2):
            here=np.searchsorted(tracks,ids[i,side,:k])
            v=vote[i,side,:k,side]
            if k:
                cols[here,side*3]=1/np.sqrt(1+np.arange(k))
                cols[here,side*3+1]=v / max(1e-8,v[0])
                cols[here,side*3+2]=np.log1p(v*100)
        chunks.append(x.astype(np.float16))
        evidence.append(cols.astype(np.float16))
        items.append(tracks);ptr.append(ptr[-1]+len(tracks))
        if (i+1)%1500==0:print("Features",i+1,ptr[-1],flush=True)
    verify=dict(heldout_exclusions=len(all_hold),donors=len(d.rows),
        heldout_digest=hashlib.sha256(np.sort(all_hold).astype("<i8").tobytes()).hexdigest(),
        donors_digest=hashlib.sha256(d.rows.astype("<i8").tobytes()).hexdigest(),gallery_edges=int(d.train.nnz),
        eligible_by_role={r:int(np.count_nonzero(depth[vis["role"]==r])) for r in np.unique(vis["role"])},
        total_candidates=int(ptr[-1]),cpp_sha256=digest(cpp),triplets_sha256=digest(cpp.with_name("triplets.cpp")))
    (out/"features_provenance.json").write_text(json.dumps(verify,indent=2))
    np.savez_compressed(out/"candidate_lists.npz",rows=vis["rows"],two_seed=ids[:,0],one_seed=ids[:,1],depth=depth)
    return np.asarray(ptr),np.concatenate(items),np.concatenate(chunks),np.concatenate(evidence),depth


def assemble(x,ev,old,arm):
    return np.column_stack((old,x,ev[:,:3] if arm=="pair" else ev[:,3:] if arm=="single" else np.zeros((len(x),3),np.float16)))


def main(args):
    out=args.out
    verify=json.loads((out/"roster.json").read_text())
    assert digest(args.ordinary)==ORDINARY and digest(out/"visible.npz")==verify["visible_sha256"]
    with np.load(out/"visible.npz") as z: v=dict(z)
    assert digest(out/"tuning.npz")==verify["tuning_sha256"]
    with np.load(out/"tuning.npz") as z: y=dict(z)
    # No sealed labels are opened by any feature, training, selection or rendering step.
    ptr,songs,x,ev,depth=prepare(args,v)
    original=xgb.Booster(model_file=str(args.ordinary),params={"nthread":3,"device":"cpu"})
    old=np.zeros(len(songs),np.float32)
    for start in range(0,len(old),100000):
        sl=slice(start,start+100000)
        old[sl]=original.predict(xgb.DMatrix(x[sl],feature_names=list(FEATURES),nthread=3))
    has_base=(x[:,2]>0)|(x[:,4]>0)|(x[:,6]>0)
    margins=np.log(old.clip(1e-6,1-1e-6)/(1-old).clip(1e-6))
    train=v["role"]=="fit"; select=v["role"]=="select"
    assert np.array_equal(y["rows"],v["rows"][train | select])
    truth=[y["hid_idx"][a:b] for a,b in zip(y["hid_ptr"][:-1],y["hid_ptr"][1:])]
    base=np.stack([top(songs[a:b][has_base[a:b]],old[a:b][has_base[a:b]],50)[0] for a,b in zip(ptr[:-1],ptr[1:])])
    fitlen=ptr[train.sum()]
    yy=np.concatenate([np.isin(songs[ptr[i]:ptr[i+1]],truth[i]) for i in np.flatnonzero(train)])
    active_fit=np.repeat(depth[train]>0,np.diff(ptr)[:train.sum()])
    candidates={};predictions={};metrics={};locked={}
    row_numbers=np.flatnonzero(select); selection_truth=[truth[i] for i in row_numbers]
    for arm in ARMS:
        eligible=has_base.copy()
        if arm in ("pair","single"): eligible |= ev[:,0 if arm=="pair" else 3]>0
        candidates[arm]=eligible
        fitmask=eligible[:fitlen]&active_fit
        f=assemble(x[:fitlen][fitmask],ev[:fitlen][fitmask],old[:fitlen][fitmask],arm)
        dm=xgb.QuantileDMatrix(f,label=yy[fitmask],base_margin=margins[:fitlen][fitmask],max_bin=96,nthread=3)
        model=xgb.train(dict(objective="binary:logistic",max_depth=5,eta=.07,subsample=.9,colsample_bytree=.9,
            max_bin=96,tree_method="hist",device=args.device,nthread=3,seed=7711,reg_lambda=6),dm,num_boost_round=100)
        model.save_model(out/(arm+".ubj")); del dm,f;gc.collect()
        new=np.empty(len(songs),np.float32)
        for st in range(0,len(new),120000):
            sl=slice(st,st+120000)
            batch=assemble(x[sl],ev[sl],old[sl],arm)
            new[sl]=model.predict(xgb.DMatrix(batch,base_margin=margins[sl],nthread=3))
        def render(indices,w):
            result=base[indices].copy()
            for pos,i in enumerate(indices):
                if not w or not depth[i]:continue
                a,b=ptr[i:i+2]; legal=eligible[a:b]
                score=old[a:b].copy()
                native=score[has_base[a:b]]
                score[~has_base[a:b]]=.5*np.partition(native,-50)[-50]
                combined=(1-w)*score+w*new[a:b]
                result[pos]=top(songs[a:b][legal],combined[legal],50)[0]
            return result
        grid={}
        for w in GRID:
            rs=render(row_numbers,w)
            grid[w]=quality(rs,selection_truth,v["scenario"][select])
        weight=max(GRID,key=lambda w:(grid[w],-w))
        locked[arm]=weight; metrics[arm]=grid
        predictions[arm]=render(np.arange(len(base)),weight)
        predictions[arm+"_half"]=render(np.arange(len(base)),.5)
        print("Selected",arm,weight,grid,flush=True)
    save=np.isin(v["role"],["blind","replication"])
    rankfile=out/"blind_ranks.npz"
    np.savez_compressed(rankfile,rows=v["rows"][save],aliases=v["aliases"][save],ordinary=base[save],
                        **{k:a[save] for k,a in predictions.items()})
    (out/"lock.json").write_text(json.dumps(dict(grid=GRID,selected=locked,selection=metrics,ranks_sha256=digest(rankfile),
            models={k:digest(out/(k+".ubj")) for k in ARMS},ordinary_sha256=ORDINARY,
            fit_active=int(active_fit.sum()),diagnostic_shared_weight=.5,
            scope="Only the external evaluation process may open sealed.npz."),indent=2))


def quality(rs,truth,scene):
    disc=1/np.log2(np.arange(2,52))
    ideal=np.r_[0,disc.cumsum()]
    vals=[]
    for x,y in zip(rs,truth):
        hits=np.isin(x,y)
        vals.append([hits@disc/ideal[min(50,len(y))],hits.sum()/len(y)])
    vals=np.array(vals)
    n,r=sum(w*vals[scene==s].mean(0) for s,w in enumerate(COUNTS/7000))
    return float(2*n*r/(n+r))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True);p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--ordinary",type=Path,required=True);p.add_argument("--cpp",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    main(p.parse_args())
