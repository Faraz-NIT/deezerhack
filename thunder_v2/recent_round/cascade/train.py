"""Learn multi-slot list corrections for songs proposed by the trained seed retrievers."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
import xgboost as xgb


BLOCKS = ("X", "cooc", "ver", "seqsc", "nn2", "xenc2", "prf", "nn2s", "dnn", "dhy")
SOURCES = ("pair","marginal","learned","uniform")
ARMS = ("basic","enriched")
STRENGTH = (0, .1, .25, .5, .75, 1)
MIX = np.array([702,682,710,722,3500,684])/7000
DISC = 1/np.log2(2+np.arange(50))
IDEAL = np.r_[0,DISC.cumsum()]


def load_panel(args, name, h):
    head = {"fit":"cascade_train","replication":"cascade_train","select":"development",
            "confirmation":"development","fixed":"fixed","reserve":"reserve"}[name]
    head_path = args.sources.parent/(head+".npz") if head=="cascade_train" else args.heads/(head+".npz")
    with np.load(args.sources/(name+".npz")) as z:
        sources=dict(z)
    rows=sources.pop("rows")
    with np.load(head_path) as z:
        bins = {r:i for i,r in enumerate(z["rows"])}
        ix=[bins[r] for r in rows]
        base=z["broad_ids"][ix]
        strength=z["broad_scores"][ix]
        assert np.array_equal(base[:,:50],z["final_ids"][ix])
    if len(np.unique(rows))!=len(rows):
        raise ValueError("duplicate playlist")
    return rows,h["scenario"][rows],sources,base,strength


def fit_prior(panel,h):
    rows,scene,_,head,_=panel
    counts=np.zeros((6,120),np.float64)
    for i,r in enumerate(rows):
        truth=h["hid_idx"][slice(*h["hid_ptr"][r:r+2])]
        counts[scene[i]]+=np.isin(head[i],truth)
    result=[]
    for s in range(6):
        rates=(counts[s]+30*(counts.sum(0)+1)/(len(rows)+2))/(np.count_nonzero(scene==s)+30)
        a=IsotonicRegression(increasing=False).fit_transform(np.arange(120),rates).clip(.002,.95)
        result.append(np.log(a/(1-a))-np.arange(120)*.0005)
    return np.asarray(result,dtype=np.float32)


class Features:
    def __init__(self,root):
        self.blocks=[np.load(root/"feat"/f"v3_holdout_{k}.npy",mmap_mode="r") for k in BLOCKS]
        self.original=np.load(root/"feat/v3_holdout_cand.npy",mmap_mode="r")
        self.q,self.e,self.bias=(np.load(root/"nn/out_v2"/k,mmap_mode="r")
                                 for k in ("q_holdout.npy","item_emb.npy","item_bias.npy"))
        self.artist,self.album,self.pop=(np.load(root/"proc"/(k+".npy"),mmap_mode="r")
                                    for k in ("track_artist","track_album","track_poprank"))

    def build(self,panel,h,prior):
        rows,sc,sources,base,strength=panel
        output=[[] for _ in range(8)]
        core_width=0
        for j,r in enumerate(rows):
            gold=h["hid_idx"][slice(*h["hid_ptr"][r:r+2])]
            seeds=h["seed_idx"][slice(*h["seed_ptr"][r:r+2])]
            ext=[sources[k][j] for k in SOURCES]
            extra=np.setdiff1d(np.concatenate(ext),np.r_[-1,base[j],seeds])
            ids=np.r_[base[j],extra]
            if len(ids)!=len(np.unique(ids)) or np.isin(ids,seeds).any():
                raise ValueError("duplicate track or visible seed")
            n=len(ids); native=np.arange(n)<120
            rr=np.minimum(np.arange(n),120)
            margin=prior[sc[j],np.minimum(rr,119)] - (~native)*.25
            br=np.full(n,np.nan,np.float32);br[:120]=strength[j]
            ranks=[]
            for offer in ext:
                rankmap={int(v):i+1 for i,v in enumerate(offer) if v>=0}
                ranks.append(np.array([rankmap.get(int(i),0) for i in ids]))
            dots=np.einsum("ij,j->i",self.e[ids].astype(np.float32),self.q[r].astype(np.float32))
            dots+=self.bias[ids].reshape(-1)
            raw=self.original[r]; mapping={int(v):i for i,v in enumerate(raw) if v>=0}
            original=np.array([mapping.get(int(v),-1) for v in ids])
            valid=original>=0
            common=[np.full(n,sc[j]),rr,margin,br, np.isfinite(br), dots, dots-dots[49],
                    np.log1p(np.maximum(self.pop[ids],0)),valid]
            for field in (self.artist,self.album):
                obs=field[seeds]; obs=obs[obs>=0]
                common.append((field[ids,None]==obs[None,:]).sum(1))
            common.extend(ranks)
            core=np.column_stack(common).astype(np.float32);core_width=core.shape[1]
            archived=np.full((n,sum(b.shape[2] for b in self.blocks)),np.nan,np.float32)
            if valid.any():
                archived[valid]=np.concatenate([b[r,original[valid]] for b in self.blocks],axis=1)
            x=np.concatenate([core,archived],axis=1)
            x[~np.isfinite(x)]=np.nan
            boosted_len=.6/len(gold)+.4/IDEAL[min(50,len(gold))]
            # These training weights only use the labels in the fitting panel.
            parts=(x,ids,np.isin(ids,gold),margin,np.full(n,boosted_len,np.float32),
                   np.array([n]),(~native)&valid,~native)
            for store,part in zip(output,parts):
                store.append(part)
        x,ids,y,m,weights,lengths,scored_new,is_new=map(np.concatenate,output)
        return dict(x=x,ids=ids,y=y,margin=m.astype(np.float32),w=weights,length=lengths,
                    mapped=scored_new,extra=is_new,core=core_width)


def matrix(data,arm,labels=False):
    x=data["x"]
    if arm=="basic":
        x=x.copy()
        x[data["extra"],data["core"]:]=np.nan
    kw=dict(base_margin=data["margin"])
    if labels:
        kw.update(label=data["y"],weight=np.clip(data["w"]/np.mean(data["w"]),.2,8))
    return xgb.DMatrix(x,nthread=3,**kw)


def eval_rank(panel,data,logits,w,h):
    rows,scene,_,base,_=panel
    rank=base[:,:50].copy()
    offsets=np.r_[0,data["length"].cumsum()]
    metrics=np.empty((len(rows),2))
    added=lost=ext_hits=ext_in=0
    for i,r in enumerate(rows):
        sl=slice(offsets[i],offsets[i+1])
        ids=data["ids"][sl]
        if w and len(ids)>120:
            score=data["margin"][sl]+w*(logits[sl]-data["margin"][sl])
            order=np.argsort(-score,kind="stable")[:50]
            rank[i]=ids[order]
            outs=ids[order[order>=120]]
        else:
            outs=np.empty(0,int)
        gold=h["hid_idx"][slice(*h["hid_ptr"][r:r+2])]
        hits=np.isin(rank[i],gold)
        metrics[i]=[hits@DISC/IDEAL[min(50,len(gold))],hits.sum()/len(gold)]
        added+=np.isin(np.setdiff1d(rank[i],base[i,:50]),gold).sum()
        lost+=np.isin(np.setdiff1d(base[i,:50],rank[i]),gold).sum()
        ext_in+=len(outs);ext_hits+=np.isin(outs,gold).sum()
    d,r=MIX@np.stack([metrics[scene==s].mean(0) for s in range(6)])
    return rank,dict(harmonic=2*d*r/(d+r),ndcg=d,recall=r,gained=int(added),displaced=int(lost),
                     outsider_entries=ext_in,correct_outsiders=int(ext_hits))


def run(args):
    args.out.mkdir(parents=True,exist_ok=True)
    with np.load(args.root/"proc/holdout.npz") as f:
        h=dict(f)
    store=Features(args.root)
    fit=load_panel(args,"fit",h)
    prior=fit_prior(fit,h)
    np.save(args.out/"prior.npy",prior)
    data=store.build(fit,h,prior)
    models={}
    for arm in ARMS:
        models[arm]=xgb.train(dict(objective="binary:logistic",tree_method="hist",device="cuda",
            max_depth=5,eta=.05,subsample=.85,colsample_bytree=.9,min_child_weight=32,
            reg_lambda=12,seed=187141,nthread=3),matrix(data,arm,True),num_boost_round=140)
        models[arm].save_model(args.out/(arm+".ubj"))
    report=dict(fit_playlists=len(fit[0]),fit_examples=len(data["ids"]),features=data["x"].shape[1],
                mapped_fit_outsiders=int(data["mapped"].sum()),total_fit_outsiders=int(data["extra"].sum()))
    del data
    for name in ("select","confirmation","fixed","reserve","replication"):
        panel=load_panel(args,name,h)
        if np.intersect1d(fit[0],panel[0]).size:
            raise ValueError("training overlaps reporting")
        data=store.build(panel,h,prior)
        pred={a:m.predict(matrix(data,a),output_margin=True) for a,m in models.items()}
        if name=="select":
            grids={a:{w:eval_rank(panel,data,v,w,h)[1]["harmonic"] for w in STRENGTH} for a,v in pred.items()}
            lock={a:max(g,key=lambda w:(g[w],-w)) for a,g in grids.items()}
            (args.out/"lock.json").write_text(json.dumps(dict(weight=lock,grid=grids),indent=2))
        ranks={}; node={}
        for k,(a,w) in dict(parent=("enriched",0),locked=("enriched",lock["enriched"]),
                control=("basic",lock["basic"]),matched=("basic",lock["enriched"]),active=("enriched",.5)).items():
            ranks[k],node[k]=eval_rank(panel,data,pred[a],w,h)
        node["candidate_coverage"]=dict(mapped=int(data["mapped"].sum()),outsiders=int(data["extra"].sum()))
        report[name]=node
        np.savez_compressed(args.out/(name+"_ranks.npz"),rows=panel[0],**ranks)
        (args.out/"metrics.json").write_text(json.dumps(report,indent=2))
        print(name,node["locked"],node["candidate_coverage"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--heads",type=Path,default=Path("/dev/shm/deezer_nonparam_gc/heads"))
    p.add_argument("--sources",type=Path,default=Path("/dev/shm/deezer_recent_round/cf/source_run"))
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
