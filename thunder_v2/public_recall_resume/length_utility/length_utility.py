"""Estimate candidate-conditional metric denominators on actual released R16 slates."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from time import monotonic

import numpy as np
import xgboost as xgb

from bag_wider_interest import select_rows
from directional_sequence_control import export, read_panel, validate_lists
from evaluate_retrained_towers import parent, seed_matrix
from item_effect_rerank import rerank,truth
from retrain_residual_towers import SIZE,cpu_load,save_json,sha


DEPTH=120
GRID=(0.,.005,.0125,.025,.05)
WEIGHTS=np.array([702,682,710,722,3500,684])/7000
DISC=1/np.log2(np.arange(2,52))
IDCG=np.r_[0.,np.cumsum(DISC)]
ARMS=("conditional","shuffled")
WINDOWS={"separate":"development_70000_80000","development":"development_60000_65000",
         "fixed":"validation","reserve":"reserve_65000_70000","test":"test"}
Q_FEATURES=("scenario","seed_count","avg_seed_log_count","avg_seed_log_pop","seed_known_artists",
            "seed_known_albums","near_weight","log_dense_1_to_50_span","relative_50_to_100_span",
            "head_unique_artists","head_unique_albums","mean_seed_donor_length","mean_head_log_count")
ITEM_FEATURES=("rank","score_50","previous_gap","r16_minus_r13","final_rank","near_recip_rank",
               "log_count","log_pop","donor_mean_length","donor_position","donor_first_share",
               "log_artist_count","log_album_count","seed_artist_match_share","seed_album_match_share",
               "head_artist_match_share","head_album_match_share","seed_log_count_difference",
               "seed_donor_length_difference","seed_last_artist_match","seed_last_album_match")


def read(args,key):
    f=read_panel(parent(args,WINDOWS[key]))
    if key=="test" and not (args.heads/"test_head.npz").is_file():
        import torch
        from native_cutoff_r16 import deltas
        from paired_taste_late_retrieval import Taste,catalog_matrices
        from retrain_residual_towers import Gallery,cuda
        g=Gallery(SimpleNamespace(root=args.root,out=args.root/"experiment_parallel/research_next/arch_towers/fit"))
        del g.items,g.bias
        net=Taste("late").cuda().eval()
        net.load_state_dict(torch.load(args.r16/"late.pt",map_location="cpu",weights_only=True)["state"])
        matrix=catalog_matrices({"late":net},g)["late"]
        with np.load(args.root/"feat/item_stats.npz") as z:cnt=cuda(z["cnt"][:SIZE]).log1p()
        change=deltas(f,net,g,matrix,cnt)
        official=rerank(f,change,.005)
        ids=f["ids"].copy();scores=f["scores"].copy()
        for i,n in enumerate(f["lengths"]):
            old=f["scores"][i,:n];new=old+.005*max(1e-5,old[0]-old[49])*change[i,:n]
            order=np.argsort(-new,kind="stable");ids[i,:n]=f["ids"][i,:n][order];scores[i,:n]=new[order]
        heads=dict(ids=ids,scores=scores,final_ids=official,rows=f["rows"])
    else:
        with np.load(args.heads/(key+"_head.npz")) as z:heads={k:z[k] for k in z.files}
    assert np.array_equal(f["rows"],heads["rows"])
    if key not in ("separate",):
        with np.load(args.r16/(key+"_ranks.npz")) as z:
            if not np.array_equal(heads["final_ids"],z["late"]):raise ValueError("R16 head differs from archived ranks")
    evidence=np.zeros((len(f["rows"]),DEPTH),np.float32)
    for i,n in enumerate(f["lengths"]):
        old=f["ids"][i,:n];new=heads["ids"][i,:DEPTH]
        if n<DEPTH:raise ValueError("Short R16 head")
        p=np.argsort(old);j=p[np.searchsorted(old[p],new)]
        if not np.array_equal(old[j],new):raise ValueError("R13 and R16 candidate sets differ")
        evidence[i]=(heads["scores"][i,:DEPTH]-f["scores"][i,j])/max(f["scores"][i,0]-f["scores"][i,49],1e-5)
    f.update(heads,r16_evidence=evidence)
    return f


class Catalog:
    def __init__(self,root):
        self.artist,self.album,self.pop=(cpu_load(root/f"proc/track_{k}.npy") for k in ("artist","album","poprank"))
        with np.load(root/"feat/item_stats.npz") as z:
            self.count,self.length,self.position,self.first,self.artist_count,self.album_count=(z[k] for k in ("cnt","mlen","mpos","first","art_cnt","alb_cnt"))

    def build(self,f):
        seeds=seed_matrix(f)
        x=np.empty((len(seeds),DEPTH,len(ITEM_FEATURES)),np.float32)
        q=np.empty((len(seeds),len(Q_FEATURES)),np.float32)
        for i,(row,allseed) in enumerate(zip(f["ids"],seeds,strict=True)):
            ids=row[:DEPTH];obs=allseed[(allseed>=0)&(allseed<SIZE)]
            def avg(v):
                return float(np.mean(v)) if len(v) else 0.
            lc=np.log1p(self.count[ids]);sc=avg(np.log1p(self.count[obs]));sl=avg(np.log1p(self.length[obs]))
            vals=f["scores"][i,:DEPTH];span=max(vals[0]-vals[49],1e-5)
            ar,alb=self.artist[ids],self.album[ids]
            q[i]=[f["scenario"][i],len(obs),sc,avg(np.log1p(self.pop[obs].clip(min=0))),
                  len(np.unique(self.artist[obs][self.artist[obs]>=0])),len(np.unique(self.album[obs][self.album[obs]>=0])),
                  f["near_weights"][i],np.log(span),(vals[49]-vals[99])/span,
                  len(np.unique(ar[:50][ar[:50]>=0])),len(np.unique(alb[:50][alb[:50]>=0])),sl,lc[:50].mean()]
            fin={int(k):rank for rank,k in enumerate(f["final_ids"][i])}
            near={int(k):1/np.sqrt(rank+1) for rank,k in enumerate(f["near_ids"][i]) if k>=0}
            def entity(field,groups):
                known=field[obs]
                ss=((groups[:,None]==known[None,:])&(groups[:,None]>=0)).sum(1)/max(len(obs),1)
                hs=((groups[:,None]==groups[None,:50])&(groups[:,None]>=0)).sum(1)/50
                last=(groups==known[-1])&(groups>=0) if len(known) else np.zeros(DEPTH,bool)
                return ss,hs,last
            sa,ha,la=entity(self.artist,ar);sb,hb,lb=entity(self.album,alb)
            # Original feature arrays store per-item artist and album counts.
            x[i]=np.stack((np.log1p(np.arange(DEPTH)),(vals-vals[49])/span,np.maximum(np.diff(-vals,prepend=-vals[0]),0)/span,
                           f["r16_evidence"][i],np.log1p([fin.get(int(k),60) for k in ids]),[near.get(int(k),0.) for k in ids],
                           lc,np.log1p(self.pop[ids].clip(min=0)),np.log1p(self.length[ids]),np.nan_to_num(self.position[ids],nan=-1.),
                           np.nan_to_num(self.first[ids],nan=-1.),np.log1p(self.artist_count[ids]),np.log1p(self.album_count[ids]),
                           sa,sb,ha,hb,lc-sc,np.log1p(self.length[ids])-sl,la,lb),axis=1)
        if not np.isfinite(x).all() or not np.isfinite(q).all():raise ValueError("Invalid feature values")
        return q,x


def booster(x,y,rounds,depth):
    return xgb.train(dict(objective="reg:squarederror",tree_method="hist",eta=.045,max_depth=depth,
                          reg_lambda=20,min_child_weight=45,max_bin=63,seed=61173,nthread=3),
                     xgb.DMatrix(x,label=y,nthread=3),num_boost_round=rounds)


def fit(args,f,catalog):
    q,x=catalog.build(f)
    positives=np.stack([np.isin(f["ids"][i,:DEPTH],truth(f,i)) for i in range(len(q))])
    groups,cols=np.nonzero(positives)
    lengths=np.array([len(truth(f,i)) for i in range(len(q))])
    target=np.column_stack((35./lengths,10./IDCG[np.minimum(lengths,50)]))
    folds=np.random.default_rng(227331).permutation(len(q))%3
    for_fold=folds[groups]
    joint=np.c_[q[groups],x[groups,cols]]
    # Permute complete query targets within visible scenario and dense-span bins.
    perm=np.arange(len(q));rng=np.random.default_rng(661257)
    for scene in range(6):
        select=np.flatnonzero(q[:,0]==scene)
        bins=np.searchsorted(np.quantile(q[select,7],[.25,.5,.75]),q[select,7])
        for b in np.unique(bins):
            bucket=select[bins==b];perm[bucket]=rng.permutation(bucket)
    models={}
    for arm in ARMS:
        z=(target if arm=="conditional" else target[perm])[groups]
        many=[]
        for k in range(2):
            offset=np.empty(len(groups))
            for h in range(3):
                tr=for_fold!=h;te=~tr
                qm=booster(q[groups[tr]],z[tr,k],65,2)
                offset[te]=qm.inplace_predict(q[groups[te]])
            ratio=z[:,k]/np.maximum(offset,.025)
            model=booster(joint,ratio.clip(.05,12),90,3)
            model.save_model(args.out/f"{arm}_{k}.ubj")
            many.append(model)
        models[arm]=many
    return models,{"fit_groups":len(q),"positive_candidate_exposures":len(groups),"fit_range":[70000,75000],
                   "query_offsets":"3-fold cross-fit by playlist, using only relevant candidates. Positive exposure weighting. Inverse denominators divided by predicted query expectation, then ratio capped at 12.",
                   "features":list(Q_FEATURES+ITEM_FEATURES),"denominators":["hidden track count","ideal DCG at 50"],
                   "within_playlist_reference":"Subtract mean of predicted log utility across the first 120 dense R16 candidates. No true length at inference.",
                   "placebo":"Whole target pair permuted among queries with the same visible scenario and R16 score-span quartile.",
                   "model_sha256":{a:[sha(args.out/f"{a}_{k}.ubj") for k in range(2)] for a in ARMS}}


def deltas(catalog,f,models):
    q,x=catalog.build(f);result={arm:np.zeros(f["ids"].shape,np.float32) for arm in ARMS}
    for lo in range(0,len(q),128):
        s=slice(lo,min(lo+128,len(q)))
        joint=np.concatenate((np.broadcast_to(q[s,None,:],(*x[s].shape[:2],q.shape[1])),x[s]),axis=2)
        for arm,nets in models.items():
            pred=[net.inplace_predict(joint.reshape(-1,joint.shape[-1])).reshape(joint.shape[:2]) for net in nets]
            log=.65*np.log(np.maximum(pred[0],.05))+.35*np.log(np.maximum(pred[1],.05))
            result[arm][s,:DEPTH]=np.clip(log-log.mean(1,keepdims=True),-1.,1.)
    return result


def audit(f,ranks):
    base=f["final_ids"]
    values=[];before=[];moves=[];sizes=[]
    for i,row in enumerate(ranks):
        y=set(truth(f,i));old=base[i]
        gains=set(row)-set(old);drop=set(old)-set(row)
        sizes.append(len(y));moves.append((len(gains),len(gains&y),len(drop&y)))
        for ranked,out in ((row,values),(old,before)):
            hit=np.fromiter((k in y for k in ranked),bool,50)
            out.append((hit@DISC/IDCG[min(50,len(y))],hit.sum()/len(y)))
    val=np.array(values);ref=np.array(before);moves=np.asarray(moves);sizes=np.asarray(sizes)
    def measures(x):
        nd,rec=WEIGHTS@np.stack([x[f["scenario"]==i].mean(0) for i in range(6)])
        return {"challenge_h":2*nd*rec/(nd+rec),"challenge_ndcg":nd,"challenge_recall":rec,"plain_recall":float(x[:,1].mean())}
    def moved(use):
        a,b,c=moves[use].sum(0)
        return {"rows":int(use.sum()),"changed_memberships":int(np.sum(moves[use,0]>0)),"new_slots":int(a),
                "correct_added":int(b),"correct_displaced":int(c),"net_hits":int(b-c),
                "plain_recall_delta":float(np.mean((val-ref)[use,1]))}
    return {"parent":measures(ref),"candidate":measures(val),"all":moved(sizes>0),"long_over_50":moved(sizes>50),
            "short_at_most_10":moved(sizes<=10)},val,ref


def ci(f,v,b):
    boot=np.zeros((600,2,2));raw=np.zeros((600,2,2));both=np.stack((v,b),axis=1)
    rng=np.random.default_rng(420441)
    for scene in range(6):
        z=both[f["scenario"]==scene]
        for lo in range(0,600,30):
            avg=z[rng.integers(len(z),size=(30,len(z)))].mean(1)
            boot[lo:lo+30]+=WEIGHTS[scene]*avg
            raw[lo:lo+30]+=len(z)/len(v)*avg
    h=2*boot.prod(2)/boot.sum(2)
    return {"challenge_h":np.quantile(h[:,0]-h[:,1],[.025,.975]).tolist(),
            "plain_recall":np.quantile(raw[:,0,1]-raw[:,1,1],[.025,.975]).tolist()}


def run(args):
    start=monotonic();args.out.mkdir(parents=True,exist_ok=False)
    cat=Catalog(args.root)
    separate=read(args,"separate")
    models,record=fit(args,select_rows(separate,70000,75000),cat)
    print("fit",record["positive_candidate_exposures"],"positive exposures",round(monotonic()-start,1),flush=True)
    record.update({"selection":[75000,76000],"independent":[76000,80000],"development_checks":[[62000,63500],[63500,65000]],
                   "criterion":"Highest unweighted mean Recall@50, then challenge harmonic, then smaller correction. Zero includes parent.",
                   "log_ratio_weights":[.65,.35],"candidate_depth":DEPTH,"development_provenance":"Some frozen ancestral features were developed on the broader 70–80k interval; splits are disjoint for the new challenger only."})
    report={}
    for key in ("selection","independent","early_development","confirmation","fixed","reserve","test"):
        if key=="test" and not record["qualified"]:break
        if key=="selection":f=select_rows(separate,75000,76000)
        elif key=="independent":f=select_rows(separate,76000,80000)
        elif key in ("early_development","confirmation"):
            a,b=(62000,63500) if key=="early_development" else (63500,65000)
            f=select_rows(read(args,"development"),a,b)
        else:f=read(args,key)
        delta=deltas(cat,f,models)
        if key=="selection":
            grid={}
            for weight in GRID:
                res,_,_=audit(f,rerank(f,delta["conditional"],weight))
                grid[weight]=res
            chosen=max(GRID,key=lambda w:(grid[w]["candidate"]["plain_recall"],grid[w]["candidate"]["challenge_h"],-w))
            amount=chosen or .025
            record.update(selection_curve=grid,selected=chosen,diagnostic=amount)
            save_json(args.out/"locked.json",record)
            print("locked",chosen,{k:(v["candidate"]["plain_recall"],v["candidate"]["challenge_h"]) for k,v in grid.items()},flush=True)
        ranks={arm:rerank(f,v,amount) for arm,v in delta.items()}
        for v in ranks.values():validate_lists(f,v)
        dest=args.out/f"{key}_ranks.npz"
        np.savez_compressed(dest,rows=f["rows"],parent=f["final_ids"],**ranks)
        if key=="test":record["submission_sha256"]=export(args.root,args.out/"submission.csv",f,ranks["conditional"])
        else:
            res={};perf={}
            for arm,v in ranks.items():
                diag,values,old=audit(f,v)
                diag["paired_to_parent_95"]=ci(f,values,old);perf[arm]=values;res[arm]=diag
            res["paired_vs_placebo_95"]=ci(f,perf["conditional"],perf["shuffled"])
            res["ranks_sha256"]=sha(dest)
            report[key]=res
            print(key,res["conditional"]["candidate"],res["conditional"]["all"],flush=True)
            if key=="fixed" and abs(res["conditional"]["parent"]["challenge_h"]-.227868153103115)>1e-12:raise ValueError("Wrong fixed R16 baseline")
            if key=="reserve":
                record["qualified"]=bool(chosen>0 and all(
                    report[n]["conditional"]["candidate"]["plain_recall"]>report[n]["conditional"]["parent"]["plain_recall"]
                    and report[n]["conditional"]["candidate"]["challenge_h"]>report[n]["conditional"]["parent"]["challenge_h"]
                    for n in ("independent","confirmation","fixed","reserve")) and res["conditional"]["all"]["changed_memberships"]>0)
        save_json(args.out/"metrics.json",dict(record,panels=report,seconds=monotonic()-start))
    print("complete",record["qualified"],round(monotonic()-start,1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--heads",type=Path,default=Path("/dev/shm/deezer_native_cutoff_pairs/r16"))
    p.add_argument("--r16",type=Path,default=Path("/dev/shm/dz-paired-taste-r16/results"))
    p.add_argument("--parent",type=Path,default=Path("/dev/shm/deezer_native_sl001_round13_heads"))
    p.add_argument("--reserve",type=Path,default=Path("/dev/shm/deezer_native_aligned_reserve_r13/reserve_65000_70000.npz"))
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
