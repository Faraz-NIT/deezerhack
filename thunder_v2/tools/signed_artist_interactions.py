"""Measure signed three-artist interactions beyond pairwise playlist associations."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse
import xgboost as xgb

from artist_mass_ranker import logit, rank_priors
from bag_wider_interest import select_rows
from directional_sequence_control import export, read_panel, score, validate_lists
from item_effect_rerank import rerank, truth
from metadata_catalog_heads import metadata_size


ARMS = ("pairwise", "positive", "signed")
WEIGHTS = (0., .025, .075, .15, .30)
CUTS = np.array([1,2,4,7,12,20,32,45,55,70,90,120,160,240])
PANELS = ("development_70000_80000", "development_60000_65000", "validation", "reserve_65000_70000", "test")


class ArtistCounts:
    def __init__(self, root, size):
        def read(name):
            return np.load(root/"proc"/(name+".npy"),mmap_mode="r")
        artist = read("track_artist")
        tracks,ptr = read("train_indices"),read("train_indptr")
        keep = np.ones(len(ptr)-1,dtype=bool)
        with np.load(root/"proc/holdout.npz") as masks:
            keep[masks["pl"]] = False
        # scipy sparse operations use integer counts to avoid overflow from byte multiplication.
        n_artist = int(artist.max())+1
        data = artist[tracks].copy()
        data[data<0] = n_artist
        observed = sparse.csr_matrix((np.ones(len(data),dtype=np.uint8),data,ptr),shape=(len(keep),n_artist+1))[keep]
        observed.sum_duplicates()
        observed.data.fill(1)
        freq = np.asarray(observed.sum(axis=0)).ravel()[:-1]
        vocab = np.argsort(-freq.astype(np.int64),kind="stable")[:size]
        self.index = np.full(n_artist+1,-1,dtype=np.int32)
        self.index[vocab] = np.arange(size)
        self.catalog = self.index[np.where(artist>=0,artist,n_artist)]
        self.matrix = observed[:,vocab].astype(np.float32).tocsr()
        self.matrix.sort_indices()
        self.posting = self.matrix.tocsc()
        self.gram = (self.matrix.T @ self.matrix).toarray()
        self.degree = self.gram.diagonal().copy()
        self.p0 = (self.degree+1)/(self.matrix.shape[0]+2)
        self.size = size
        self.memberships = self.matrix.nnz
        if not np.allclose(self.degree,freq[vocab]) or self.matrix.shape[0]!=int(keep.sum()):
            raise ValueError("Training-only artist incidence audit failed")
        print(f"Built {size} artist supports over {self.matrix.shape[0]:,} playlists, {self.memberships:,} memberships",flush=True)

    def choose(self, panel):
        selected = []
        for i in range(len(panel["rows"])):
            a,b = panel["seed_ptr"][i:i+2]
            seed = self.catalog[panel["seed_idx"][a:b]]
            artist = np.unique(seed[seed>=0])
            u,v = np.triu_indices(len(artist),1)
            u,v = artist[u],artist[v]
            pair_support = self.gram[u,v]
            mask = pair_support>=16
            u,v,pair_support = u[mask],v[mask],pair_support[mask]
            lift = pair_support*self.matrix.shape[0]/(self.degree[u]*self.degree[v])
            confidence = np.log1p(pair_support)*np.log1p(lift)
            ix = np.argsort(-confidence,kind="stable")[:4]
            selected.append((u[ix]*self.size+v[ix]).astype(np.int32))
        return selected

    def fit_triples(self, collections):
        keys = np.unique(np.concatenate([row for group in collections for row in group if len(row)]))
        self.lookup = {int(k):i for i,k in enumerate(keys)}
        rowptr, rows = [0], []
        for packed in keys:
            a,b = divmod(int(packed),self.size)
            ap,bp = self.posting.indptr[[a,a+1]],self.posting.indptr[[b,b+1]]
            da = self.posting.indices[ap[0]:ap[1]]
            db = self.posting.indices[bp[0]:bp[1]]
            # Query at most the smaller posting list against the sorted larger list.
            small,big = (da,db) if len(da)<=len(db) else (db,da)
            where = np.searchsorted(big,small).clip(max=len(big)-1)
            both = small[small==big[where]]
            if len(both)!=int(self.gram[a,b]):
                raise ValueError("Pair postings disagree with training Gram matrix")
            rows.append(both)
            rowptr.append(rowptr[-1]+len(both))
        docs = np.concatenate(rows)
        pair_csr = sparse.csr_matrix((np.ones(len(docs),np.float32),docs,np.asarray(rowptr)),shape=(len(keys),self.matrix.shape[0]))
        self.third = (pair_csr @ self.matrix).tocsr()
        self.third.sort_indices()
        print(f"Counted signed interactions for {len(keys):,} seed-artist pairs ({self.third.nnz:,} observed triples)",flush=True)

    def feature_rows(self,panel,chosen):
        parts,valid,offset = [],[],[0]
        for i,(n,pairs) in enumerate(zip(panel["lengths"],chosen,strict=True)):
            ids=panel["ids"][i,:n]
            local=self.catalog[ids]
            cand=local.clip(min=0)
            rank=np.arange(n)
            scores=panel["scores"][i,:n]
            cols=np.full((n,12),np.nan,dtype=np.float32)
            cols[:,:4]=np.column_stack((np.log1p(rank),(scores-scores[0])/max(scores[0]-scores[49],1e-6),
                                        np.full(n,panel["scenario"][i]),np.log1p(self.degree[cand])))
            columns=[]
            for packed in pairs:
                a,b=divmod(int(packed),self.size)
                eligible=(local>=0)&(cand!=a)&(cand!=b)
                cnt=self.gram[a,b]
                pa=(self.gram[a,cand]+32*self.p0[cand])/(self.degree[a]+32)
                pb=(self.gram[b,cand]+32*self.p0[cand])/(self.degree[b]+32)
                log_base=logit(pa)+logit(pb)-logit(self.p0[cand])
                expected=1/(1+np.exp(-log_base.clip(-14,9)))
                index=self.lookup[int(packed)]
                a0,a1=self.third.indptr[index:index+2]
                lookup=self.third.indices[a0:a1]
                slots=np.searchsorted(lookup,cand).clip(max=len(lookup)-1)
                count=np.where(lookup[slots]==cand,self.third.data[a0:a1][slots],0.)
                p=(count+48.*expected)/(cnt+48.)
                residual=np.clip(logit(p)-logit(expected),-3,3)
                columns.append((eligible,log_base,np.log1p(cnt),residual))
            ok=np.zeros(n,dtype=bool)
            if columns:
                support=np.stack([v[0] for v in columns])
                number=support.sum(0)
                ok=number>0
                den=np.maximum(number,1)
                base=np.stack([v[1] for v in columns])
                res=np.stack([v[3] for v in columns])
                cols[ok,4]=(base*support).sum(0)[ok]/den[ok]
                cols[ok,5]=np.where(support,base,-100).max(0)[ok]
                cols[ok,6]=np.where(support,np.array([v[2] for v in columns])[:,None],0).max(0)[ok]
                cols[ok,7]=number[ok]
                cols[ok,8]=np.where(support,np.maximum(res,0),0).max(0)[ok]
                cols[ok,9]=(np.maximum(0,res)*support).sum(0)[ok]/den[ok]
                cols[ok,10]=np.where(support,np.minimum(res,0),0).min(0)[ok]
                cols[ok,11]=(np.minimum(0,res)*support).sum(0)[ok]/den[ok]
            parts.append(cols)
            valid.append(ok)
            offset.append(offset[-1]+n)
        return np.concatenate(parts),np.concatenate(valid),np.asarray(offset)


def offsets(frame,prior):
    return np.concatenate([logit(prior[frame["scenario"][i],np.searchsorted(CUTS,np.arange(n),side="right")])
                           for i,n in enumerate(frame["lengths"])]).astype(np.float32)


def deltas(frame, features, prior, models):
    x,active,off = features
    base = offsets(frame,prior)
    corrections = {}
    for arm,width in zip(ARMS,(8,10,12),strict=True):
        raw = np.zeros(len(x),np.float32)
        matrix = xgb.DMatrix(x[active,:width],base_margin=base[active],nthread=2)
        raw[active]=(models[arm].predict(matrix,output_margin=True)-base[active]).clip(-1.5,1.5)
        dense=np.zeros(frame["ids"].shape,np.float32)
        for i,n in enumerate(frame["lengths"]):
            dense[i,:n]=raw[off[i]:off[i+1]]
        corrections[arm]=dense
    return corrections


def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    limit,_ = metadata_size(args.root)
    parent=json.loads((args.panels/"manifest.json").read_text())
    if not parent["complete"] or parent.get("metadata_count")!=limit:
        raise ValueError("A metadata-qualified parent is required")
    db=ArtistCounts(args.root,args.vocab)
    frames={name:read_panel(args.panels/(name+".npz")) for name in PANELS}
    train=frames.pop("development_70000_80000")
    priors=rank_priors(select_rows(train,70000,75000))
    frames["fit"]=select_rows(train,75000,80000)
    frames["dev"]=select_rows(frames.pop("development_60000_65000"),62000,65000)
    if any(np.any(f["ids"]>=limit) for f in frames.values()):
        raise ValueError("Candidate outside official metadata")
    pair={name:db.choose(f) for name,f in frames.items()}
    db.fit_triples(pair.values())
    train=frames["fit"]
    x,keep,_=db.feature_rows(train,pair["fit"])
    margin=offsets(train,priors)[keep]
    y=np.concatenate([np.isin(train["ids"][i,:n],truth(train,i)) for i,n in enumerate(train["lengths"])])[keep]
    weights=np.repeat(np.clip((35/np.diff(train["hid_ptr"]))**.35,.35,2.7),train["lengths"])[keep]
    models={}
    cfg=dict(tree_method="hist",objective="binary:logistic",eta=.055,max_depth=4,max_bin=64,
             nthread=2,reg_lambda=12.,min_child_weight=32,subsample=.9,colsample_bytree=.9,seed=51782)
    for arm,width in zip(ARMS,(8,10,12),strict=True):
        mat=xgb.QuantileDMatrix(x[keep,:width],label=y,base_margin=margin,weight=weights,max_bin=64,nthread=2)
        models[arm]=xgb.train(cfg,mat,num_boost_round=100)
        models[arm].save_model(args.out/f"{arm}.ubj")
    np.save(args.out/"rank_priors.npy",priors)
    dev=frames["dev"]
    delta=deltas(dev,db.feature_rows(dev,pair["dev"]),priors,models)
    metrics={}
    for arm in ARMS:
        metrics[arm]={}
        for w in WEIGHTS:
            top=rerank(dev,delta[arm],w)
            metrics[arm][w]={label:score(dev,top,idx)["overall"]["score"] for label,idx in
                             (("selection",dev["rows"]<63500),("confirmation",dev["rows"]>=63500))}
    chosen=max(((a,w) for a in ARMS for w in WEIGHTS),key=lambda k:(metrics[k[0]][k[1]]["selection"],-k[1]))
    arm,w=chosen
    confirmed=w>0 and metrics[arm][w]["confirmation"]>metrics[arm][0.]["confirmation"]
    fixed=frames["validation"]
    delta=deltas(fixed,db.feature_rows(fixed,pair["validation"]),priors,models)
    tops={a:rerank(fixed,delta[a],w) for a in ARMS}
    for top in tops.values():
        validate_lists(fixed,top)
    scores={a:score(fixed,v) for a,v in {"parent":fixed["final_ids"],**tops}.items()}
    if abs(scores["parent"]["overall"]["score"]-parent["validation_score"])>1e-12:
        raise ValueError("Fixed metadata parent did not replay")
    promote=confirmed and scores[arm]["overall"]["score"]>parent["validation_score"]
    result=dict(catalog_artists=args.vocab,memberships=db.memberships,queried_seed_pairs=len(db.lookup),triple_nnz=db.third.nnz,
                eligible_training_candidates=int(keep.sum()),coverage={k:int(sum(len(v)>0 for v in val)) for k,val in pair.items()},
                selected=chosen,confirmed=confirmed,promoted=promote,development=metrics,validation=scores)
    np.savez_compressed(args.out/"validation_top50.npz",rows=fixed["rows"],top50=tops[arm])
    if promote:
        for name in ("reserve_65000_70000","test"):
            f=frames[name]
            pred=rerank(f,deltas(f,db.feature_rows(f,pair[name]),priors,models)[arm],w)
            validate_lists(f,pred)
            if np.any(pred>=limit):
                raise ValueError("Ineligible prediction")
            if name=="test":
                result["submission_sha256"]=export(args.root,args.out/"submission.csv",f,pred)
            else:
                result["reserve"]={"parent":score(f,f["final_ids"]),"selected":score(f,pred)}
    (args.out/"metrics.json").write_text(json.dumps(result,indent=2))
    print(json.dumps({"chosen":chosen,"confirmed":confirmed,"promoted":promote,
                      "scores":{name:sc["overall"]["score"] for name,sc in scores.items()}}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--panels",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--vocab",type=int,default=4096)
    run(p.parse_args())
