"""Estimate within-album precedence from training playlists and test it on prefix queries."""

import argparse
import ctypes as ct
import json
from pathlib import Path
import numpy as np
from scipy.special import expit

from bag_wider_interest import select_rows
from directional_sequence_control import export, read_panel, score, validate_lists
from item_effect_rerank import rerank
from paired_playlist_score import evaluate


ARMS = ("order", "unordered", "shuffled_order")
GRID = (0., .006, .02, .06, .14)


def eligible(frame, album):
    groups=[]
    for i,code in enumerate(frame["scenario"]):
        a,b=frame["seed_ptr"][i:i+2]
        tracks=frame["seed_idx"][a:b]
        result={}
        if code in (2,3,4):
            keys,counts=np.unique(album[np.unique(tracks)],return_counts=True)
            for k in keys[(keys>=0)&(counts>=max(2, int(np.ceil(.3*len(tracks)))))]:
                view=tracks[album[tracks]==k]
                result[int(k)]=view[np.sort(np.unique(view,return_index=True)[1])]
        groups.append(result)
    return groups


class Orders:
    def __init__(self, root, library, frames, limit):
        def load(name):
            return np.load(root/"proc"/(name+".npy"),mmap_mode="r")
        self.album=load("track_album")
        self.queries={k:eligible(f,self.album) for k,f in frames.items()}
        wanted=sorted({g for rows in self.queries.values() for query in rows for g in query})
        n_album=int(self.album.max())+1
        counts=np.bincount(self.album[:limit][self.album[:limit]>=0],minlength=n_album)
        included=np.array([a for a in wanted if 3<=counts[a]<=80],dtype=np.int32)
        if not len(included):
            raise ValueError("No supported album in visible prefixes")
        self.group={int(k):i for i,k in enumerate(included)}
        size=counts[included].astype(np.int32)
        self.edges=np.r_[0,(size.astype(np.int64)**2).cumsum()]
        map_album=np.full(n_album+1,-1,dtype=np.int32)
        map_album[included]=np.arange(len(included))
        track_album=map_album[self.album]
        track_album[limit:]=-1
        supported=np.flatnonzero(track_album>=0)
        ordered=supported[np.argsort(track_album[supported],kind="stable")]
        g=track_album[ordered]
        self.slot=np.full(len(self.album),-1,dtype=np.int16)
        self.slot[ordered]=(np.arange(len(g))-np.repeat(np.r_[0,size.cumsum()[:-1]],size)).astype(np.int16)
        ptr,tracks=load("train_indptr"),load("train_indices")
        keep=np.ones(len(ptr)-1,dtype=np.uint8)
        with np.load(root/"proc/holdout.npz") as h:
            keep[h["pl"]]=0
        win=np.zeros(self.edges[-1],np.uint32)
        null=np.zeros_like(win)
        fn=ct.CDLL(str(library.resolve())).count_album_order
        vec=lambda dt:np.ctypeslib.ndpointer(dtype=dt,ndim=1,flags="C_CONTIGUOUS")
        fn.argtypes=[ct.c_int,vec(np.int64),vec(np.int32),vec(np.uint8),vec(np.int32),
                     vec(np.int16),vec(np.int32),vec(np.int64),vec(np.uint32),vec(np.uint32)]
        fn.restype=None
        fn(len(keep),ptr,tracks,keep,track_album,self.slot,size,self.edges,win,null)
        self.stats={}
        for j,k in enumerate(included):
            n=size[j]
            mat=win[self.edges[j]:self.edges[j+1]].reshape(n,n).astype(np.float64)
            shuffle=null[self.edges[j]:self.edges[j+1]].reshape(n,n).astype(np.float64)
            total=mat+mat.T
            if not np.array_equal(total,shuffle+shuffle.T):
                raise ValueError("The permutation control changed co-occurrence counts")
            values=[]
            for time in (mat,shuffle):
                weight=np.minimum(16.,np.sqrt(total))
                log_odds=np.log((time+2.)/(time.T+2.))
                system=np.diag(weight.sum(1)+2.)-weight
                theta=np.linalg.solve(system,-(weight*log_odds).sum(1))
                prior=expit(theta[None,:]-theta[:,None])
                values.append((time+8*prior)/(total+8))
            self.stats[int(k)]=(total,*values)
        self.audit=dict(training_playlists=int(keep.sum()),eligible_albums=len(included),
            eligible_tracks=len(ordered),ordered_observations=int(win.sum()),distinct_album_track_pairs=int(np.count_nonzero(win)))
        print(json.dumps(self.audit),flush=True)

    def evidence(self,frame,queries):
        result={a:np.zeros(frame["ids"].shape,np.float32) for a in ARMS}
        supported=0
        active_candidates=0
        for i,(groups,n) in enumerate(zip(queries,frame["lengths"])):
            cand=frame["ids"][i,:n]
            fired=False
            for album,seeds in groups.items():
                if album not in self.stats:
                    continue
                seed=self.slot[seeds]
                seed=seed[seed>=0]
                ok=self.album[cand]==album
                if len(seed)<2 or not ok.any():
                    continue
                local=self.slot[cand[ok]]
                total,real,shuffled=self.stats[album]
                mass=total[seed[:,None],local].sum(0)
                active=mass>0
                if not active.any():
                    continue
                fired=True
                pos=np.flatnonzero(ok)[active]
                local=local[active]; mass=mass[active]
                support=np.log1p(mass)/max(np.log1p(mass.max()),1.)
                result["unordered"][i,pos]=support
                active_candidates+=len(pos)
                for arm,p in (("order",real),("shuffled_order",shuffled)):
                    left,right=np.triu_indices(len(seed),k=1)
                    orientation=float(np.clip((p[seed[left],seed[right]].mean()-.5)*2.,0.,1.))
                    forward=p[seed[-4:,None],local].mean(0)
                    result[arm][i,pos]=support*(1+1.6*orientation*(2*forward-1))
            supported+=fired
        return result,dict(queries=supported,affected_candidates=active_candidates)


def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((args.panels/"manifest.json").read_text())
    if not manifest["complete"]:
        raise ValueError("Incomplete parent")
    frames={k:read_panel(args.panels/(name+".npz")) for k,name in (("dev","development_60000_65000"),
        ("fixed","validation"),("reserve","reserve_65000_70000"),("test","test"))}
    frames["dev"]=select_rows(frames["dev"],62000,65000)
    model=Orders(args.root,args.library,frames,manifest["metadata_count"])
    dev=frames["dev"]
    corrections,dev_coverage=model.evidence(dev,model.queries["dev"])
    grid={a:{} for a in ARMS}
    for a in ARMS:
        for w in GRID:
            ranked=rerank(dev,corrections[a],w)
            grid[a][w]={name:score(dev,ranked,keep)["overall"]["score"] for name,keep in
                (("selection",dev["rows"]<63500),("confirmation",dev["rows"]>=63500))}
    selected=max(((a,w) for a in ARMS for w in GRID),key=lambda z:(grid[z[0]][z[1]]["selection"],-z[1]))
    arm,w=selected
    confirmed=w>0 and grid[arm][w]["confirmation"]>grid[arm][0.]["confirmation"]
    fixed=frames["fixed"]
    corrections,coverage=model.evidence(fixed,model.queries["fixed"])
    top={a:rerank(fixed,corrections[a],w or .02) for a in ARMS}
    checks={a:score(fixed,t) for a,t in top.items()}
    baseline=score(fixed,fixed["final_ids"])
    if abs(baseline["overall"]["score"]-manifest["validation_score"])>1e-12:
        raise ValueError("Wrong parent")
    for pred in top.values():
        validate_lists(fixed,pred)
    result=dict(training=model.audit,coverage={"development":dev_coverage,"fixed":coverage},development=grid,
                selected=selected,confirmed=confirmed,diagnostic_weight=w or .02,parent=baseline,validation=checks)
    result["promoted"]=confirmed and checks[arm]["overall"]["score"]>baseline["overall"]["score"]
    if result["promoted"]:
        result["paired"]=evaluate(fixed,top[arm],600,3998)
        np.savez_compressed(args.out/"validation_top50.npz",rows=fixed["rows"],top50=top[arm])
        for name in ("reserve","test"):
            f=frames[name]
            evidence,result["coverage"][name]=model.evidence(f,model.queries[name])
            ranks=rerank(f,evidence[arm],w)
            validate_lists(f,ranks)
            if np.any(ranks>=manifest["metadata_count"]):
                raise ValueError("Ineligible prediction")
            if name=="test":
                result["submission_sha256"]=export(args.root,args.out/"submission.csv",f,ranks)
            else:
                result["reserve"]=dict(parent=score(f,f["final_ids"]),selected=score(f,ranks))
    (args.out/"metrics.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(selected=selected,promoted=result["promoted"],fixed={a:s["overall"]["score"] for a,s in checks.items()})),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--library",type=Path,required=True)
    p.add_argument("--panels",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
