"""Feature-selected multivariate SLIM on exact-ID train-only playlist incidence."""

import argparse
import ctypes
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse

from entity_collaboration_ranker import FIT as DEV, VAL, Catalog, Panel
from export_interest_union import load_near
from spectral_playlist_benchmark import benchmark, native_projection
from spectral_playlist_graph import interactions
from tail_ceiling import summarize


ARMS=("elastic_net","same_support_marginal","permuted_coefficients","deep_native")
BLENDS=(0.,.01,.025,.05,.10)
SOURCE_TOP=256
NOVEL=100
L1=.015
L2=.05
ALIGNED_PARTS=(("selection",slice(2000,3500)),("confirmation",slice(3500,5000)))


def library(path):
    dll=ctypes.CDLL(str(path.resolve()))
    to=lambda kind: np.ctypeslib.ndpointer(dtype=kind,flags="C_CONTIGUOUS")
    i32,f32,u64=to(np.int32),to(np.float32),to(np.uint64)
    dll.slim_support.argtypes=[ctypes.c_int]*4+[i32,i32,i32,i32,f32,i32,f32]
    dll.slim_intersections.argtypes=[ctypes.c_int]*2+[u64,i32,i32,i32]
    dll.slim_elastic.argtypes=[ctypes.c_int]*4+[ctypes.c_float]*2+[f32,f32,f32,f32,f32]
    for name in ("slim_support","slim_intersections","slim_elastic"):
        getattr(dll,name).restype=None
    return dll


def gram_for_support(dll,support,degree,transposed,threads):
    width=support.shape[1]
    a,b=np.triu_indices(width,k=1)
    left,right=support[:,a],support[:,b]
    valid=(left>=0)&(right>=0)
    lo=np.minimum(left[valid],right[valid]).astype(np.uint64)
    hi=np.maximum(left[valid],right[valid]).astype(np.uint64)
    pairs,back=np.unique((lo<<32)|hi,return_inverse=True)
    count=np.empty(len(pairs),dtype=np.int32)
    dll.slim_intersections(len(pairs),threads,pairs,transposed.indptr,transposed.indices,count)
    cosine=np.zeros(left.shape,dtype=np.float32)
    cosine[valid]=count[back]/(degree[left[valid]]*degree[right[valid]])
    result=np.zeros((len(support),width,width),dtype=np.float32)
    result[:,a,b]=cosine
    result[:,b,a]=cosine
    result[:,np.arange(width),np.arange(width)]=1.
    return result,len(pairs)


def fit_graph(args,catalog,limit):
    clock=monotonic()
    csr,vocabulary,mapping,degree,audit=interactions(catalog,limit,args.registry)
    donor=csr.T.tocsr()
    dll=library(args.library)
    support=np.full((args.targets,args.width),-1,dtype=np.int32)
    marginal=np.zeros(support.shape,dtype=np.float32)
    dll.slim_support(args.registry,args.targets,args.width,args.threads,csr.indptr,csr.indices,donor.indptr,donor.indices,degree,support,marginal)
    if np.any(support==np.arange(args.targets)[:,None]) or np.any((marginal<0)|(marginal>1.0001)):
        raise ValueError("A support includes the target itself or an invalid binary cosine.")
    print(f"Selected train-only predictors for {len(support):,} targets in {monotonic()-clock:.1f}s",flush=True)
    grams,unique=gram_for_support(dll,support,degree,donor,args.threads)
    print(f"Counted {unique:,} distinct support covariances in {monotonic()-clock:.1f}s",flush=True)
    fitted=np.zeros_like(marginal)
    solo=np.zeros_like(marginal)
    diag=np.zeros((len(support),3),dtype=np.float32)
    dll.slim_elastic(args.targets,args.width,320,args.threads,L1,L2,grams,marginal,fitted,solo,diag)
    if (np.any(fitted<0.) or np.any(fitted[support<0]) or np.any(diag[:,0]>diag[:,1]+1e-5)
            or not np.isfinite(diag).all() or float(diag[:,2].max())>1e-4):
        raise ValueError("The native nonnegative coordinate descent failed its reconstruction or optimality checks.")
    shuffled=fitted.copy()
    rng=np.random.default_rng(17717)
    for i,n in enumerate(np.sum(support>=0,axis=1)):
        shuffled[i,:n]=fitted[i,rng.permutation(n)]
    if not np.array_equal(np.sort(shuffled,axis=1),np.sort(fitted,axis=1)):
        raise ValueError("The placebo must preserve per-target support and coefficient magnitudes.")
    arcs=support>=0
    targets=np.broadcast_to(np.arange(len(support))[:,None],support.shape)[arcs]
    predictors=support[arcs]
    models=[]
    for data in (fitted,solo,shuffled):
        exact=data[arcs]*degree[targets]/degree[predictors]
        model=sparse.csr_matrix((exact,(predictors,targets)),shape=(args.registry,args.targets))
        model.eliminate_zeros()
        models.append(model)
    audit.update({"targets":args.targets,"predictor_registry":args.registry,"selected_features":args.width,
                  "unique_requested_covariances":unique,"mean_true_training_objective":float(diag[:,0].mean()),
                  "mean_marginal_training_objective":float(diag[:,1].mean()),"largest_kkt_violation":float(diag[:,2].max()),
                  "fitted_nonzero_coefficients":[int(m.nnz) for m in models],"l1":L1,"l2":L2})
    np.savez_compressed(args.output/"slim_model.npz",tracks=vocabulary,support=support,fitted=fitted,matched=solo,
                        permuted=shuffled,sqrt_degree=degree)
    return vocabulary,mapping,models,audit


def render(panel,vocabulary,mapping,models,batch):
    n=len(panel.frozen)
    size=models[0].shape[1]
    columns=np.zeros((len(models),*panel.frozen.shape),dtype=np.float32)
    ids=np.full((len(models),n,SOURCE_TOP),-1,dtype=np.int32)
    support=np.zeros(n,dtype=np.int32)
    stats=np.empty((len(models),n,3),dtype=np.float64)
    known=[np.unique(mapping[x][mapping[x]>=0]) for x in panel.seeds]
    exposures=[mapping[x][(mapping[x]>=0)&(mapping[x]<size)] for x in panel.hidden]
    for start in range(0,n,batch):
        stop=min(start+batch,n)
        here=known[start:stop]
        length=np.array([len(z) for z in here],dtype=np.int32)
        support[start:stop]=length
        col=np.concatenate(here)
        q=sparse.csr_matrix((np.ones(len(col),dtype=np.float32),col,np.r_[0,length.cumsum()]),
                            shape=(stop-start,len(vocabulary)))
        selected=panel.frozen[start:stop]
        lookup=mapping[selected.clip(min=0)]
        on_target=(selected>=0)&(lookup>=0)&(lookup<size)
        for arm,model in enumerate(models):
            pred=(q@model).toarray()
            np.clip(pred,0.,1.,out=pred)
            for j,(visible,hidden) in enumerate(zip(here,exposures[start:stop],strict=True)):
                pred[j,visible[visible<size]]=0.
                raw=pred[j]
                label_score=float(raw[hidden].sum())
                stats[arm,start+j]=((float(raw@raw)-2*label_score+len(hidden))/size,label_score,len(hidden))
            evidence=np.take_along_axis(pred,lookup.clip(min=0,max=size-1),axis=1)
            columns[arm,start:stop]=np.where(on_target,evidence,0.)
            top=np.argpartition(-pred,SOURCE_TOP-1,axis=1)[:,:SOURCE_TOP]
            scores=np.take_along_axis(pred,top,axis=1)
            order=np.argsort(-scores,axis=1,kind="stable")
            best=np.take_along_axis(top,order,axis=1)
            ids[arm,start:stop]=np.where(np.take_along_axis(scores,order,axis=1)>0,vocabulary[best],-1)
    magnitude=columns.max(axis=2,keepdims=True)
    return {"projection":columns/np.where(magnitude>0,magnitude,1.),"ids":ids,"support":support,"reconstruction":stats}


def measured(panel,data,native,panel_mask,limit):
    matches=np.zeros(len(ARMS),dtype=np.int64)
    full=np.zeros_like(matches)
    available=np.zeros_like(matches)
    slots=0
    matching=0
    for i in np.flatnonzero(panel_mask):
        old,_=panel.head(i)
        near,_,_=panel.sparse(i)
        blocked=np.r_[old,near,panel.seeds[i]]
        truth=panel.hidden[i]
        material=(*data["ids"][:,i],native[i])
        candidates=[x[(x>=0)&(x<limit)&~np.isin(x,blocked)][:NOVEL] for x in material]
        full+=[int(np.isin(x,truth).sum()) for x in candidates]
        available+=[len(x) for x in candidates]
        controlled=min(len(x) for x in candidates)
        if controlled:
            slots+=controlled
            matching+=1
            matches+=[int(np.isin(x[:controlled],truth).sum()) for x in candidates]
    selected=data["support"]>0
    reconstructed=data["reconstruction"][:,selected&panel_mask]
    return {"queries":int(panel_mask.sum()),"with_known_predictors":int(np.count_nonzero(selected&panel_mask)),
            "matched_novel_slots":slots,"matched_novel_queries":matching,"matched_hits":dict(zip(ARMS,matches.tolist(),strict=True)),
            "unmatched_hits":dict(zip(ARMS,full.tolist(),strict=True)),"available_novel":dict(zip(ARMS,available.tolist(),strict=True)),
            "heldout_reconstruction":{name:{"binary_mse":float(block[:,0].mean()),"hidden_prediction_sum":float(block[:,1].sum()),
                                         "hidden_targets":int(block[:,2].sum())} for name,block in zip(ARMS[:-1],reconstructed,strict=True)}}


def key(case):
    return case if case=="parent" else f"{ARMS[case[0]]}_{case[1]:.3f}"


def run(args):
    start=monotonic()
    args.output.mkdir(parents=True,exist_ok=True)
    limit=pq.ParquetFile(args.root/"proc/track_text.parquet").metadata.num_rows
    catalog=Catalog(args.root)
    vocabulary,mapping,models,audit=fit_graph(args,catalog,limit)
    if args.fit_only:
        return
    definitions=(("development_60000_65000.npz",DEV),("validation.npz",VAL))
    panels=[Panel(args.heads/name,rows) for name,rows in definitions]
    material=[render(panel,vocabulary,mapping,models,args.batch) for panel in panels]
    native_scores=[native_projection(args.root,panel) for panel in panels]
    frozen_native={}
    for path in args.native:
        with np.load(path,allow_pickle=False) as cached:
            frozen_native.update(zip(cached["rows"].tolist(),cached["ids"],strict=True))
    retrieved=[np.stack([frozen_native[int(r)] for r in rows]) for _,rows in definitions]
    del frozen_native
    near=load_near(args.root)
    settings=tuple((a,w) for a in range(len(ARMS)) for w in BLENDS)
    obs,changes=benchmark(panels[0],material[0],native_scores[0],near,("parent",*settings))
    scenario=panels[0].raw["scenario"]
    dev={key(c):{p:{"metrics":summarize(v[s],scenario[s])["overall"],"changed":int(changes[c][s].sum())}
                 for p,s in ALIGNED_PARTS} for c,v in obs.items()}
    def choose(c):
        return dev[key(c)]["selection"]["metrics"]["score"],c=="parent",-(c[1] if c!="parent" else 0.)
    elected=tuple(max((c for c in settings if c[0]==a),key=choose) for a in range(len(ARMS)))
    nonzero=tuple(max((c for c in settings if c[0]==a and c[1]>0),key=choose) for a in range(len(ARMS)))
    selected=max(("parent",*elected),key=choose)
    matched=tuple((a,elected[0][1]) for a in range(1,len(ARMS)))
    queries=tuple(dict.fromkeys(("parent",*elected,*nonzero,*matched)))
    capture={c:np.empty((len(VAL),50),dtype=np.int32) for c in queries}
    scored,changes=benchmark(panels[1],material[1],native_scores[1],near,queries,capture=capture)
    scenario=panels[1].raw["scenario"]
    fixed={key(c):{"metrics":summarize(obs,scenario),"changed":int(changes[c].sum())} for c,obs in scored.items()}
    if abs(fixed["parent"]["metrics"]["overall"]["score"]-args.reference)>1e-10:
        raise ValueError("The feature-selected regression did not reproduce the declared parent.")
    for rank in capture.values():
        if (np.any((rank<0)|(rank>=limit)) or np.any(np.diff(np.sort(rank,axis=1),axis=1)==0)
                or any(np.isin(tracks,seen).any() for tracks,seen in zip(rank,panels[1].seeds,strict=True))):
            raise ValueError("A ranking contains an excluded or multiple recording.")
    winner=key(selected)
    promote=(selected!="parent" and dev[winner]["confirmation"]["metrics"]["score"]>dev["parent"]["confirmation"]["metrics"]["score"]
             and fixed[winner]["metrics"]["overall"]["score"]>args.reference)
    test={}
    for name,segment in ALIGNED_PARTS:
        mask=np.zeros(len(DEV),dtype=bool)
        mask[segment]=True
        test[name]=measured(panels[0],material[0],retrieved[0],mask,limit)
    test["validation"]=measured(panels[1],material[1],retrieved[1],np.ones(len(VAL),dtype=bool),limit)
    result={"train_graph":audit,"selection":winner,"promoted":bool(promote),"arm_choices":[key(c) for c in elected],
            "matched_controls":[key(c) for c in matched],"diagnostic_nonzero":[key(c) for c in nonzero],
            "selection_rows":[62_000,63_500],"confirmation_rows":[63_500,65_000],"validation_rows":[0,10_000],
            "development":dev,"validation":fixed,"diagnosis":test,"seconds":monotonic()-start}
    (args.output/"metrics.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    np.savez_compressed(args.output/"validation_top50.npz",rows=VAL,parent=capture["parent"],
                        names=np.asarray([key(c) for c in queries[1:]]),predictions=np.stack([capture[c] for c in queries[1:]]))
    print(json.dumps({"winner":winner,"promoted":bool(promote),"fixed":{c:v["metrics"]["overall"] for c,v in fixed.items()},
                      "coverage":test,"training":audit}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.home()/"dz")
    parser.add_argument("--heads",type=Path)
    parser.add_argument("--native",type=Path,nargs="+")
    parser.add_argument("--library",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--reference",type=float,required=True)
    parser.add_argument("--targets",type=int,default=32_768)
    parser.add_argument("--registry",type=int,default=65_536)
    parser.add_argument("--width",type=int,default=32)
    parser.add_argument("--batch",type=int,default=96)
    parser.add_argument("--threads",type=int,choices=(1,2),default=2)
    parser.add_argument("--fit-only",action="store_true")
    args=parser.parse_args()
    if not 256<=args.targets<=args.registry or not 24<=args.width<=64:
        parser.error("The registry must support the target vocabulary and selected predict-of-item width.")
    if not args.fit_only and (args.heads is None or args.native is None):
        parser.error("The parent and cached deep native proposals are required for held-out scoring.")
    run(args)


if __name__=="__main__":
    main()
