"""Lock retrieval replacement and candidate-admission budgets on original development only."""

import argparse
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression

from directional_sequence_control import export,read_panel,score,validate_lists
from evaluate_retrained_towers import parent,seed_matrix
from item_effect_rerank import truth
from paired_playlist_score import evaluate
from retrain_residual_towers import SIZE,cpu_load,save_json,sha
from retrieve_miss_aware_taste import ARMS
from tail_ceiling import WEIGHTS


BUDGETS=(0,10,25,50,100)
AMOUNTS=(0.,.5,1.,1.5,2.5)
NNEW=20


def bundle(args,key):
    if key=="fresh":
        with np.load(args.fresh/"fresh.npz") as z:
            f={k:z[k] for k in ("rows","hid_ptr","hid_idx","scenario")}
            seed=z["seed"]
        hold=None
    else:
        name={"development":"development_60000_65000","fixed":"validation","reserve":"reserve_65000_70000","test":"test"}[key]
        f=read_panel(parent(args,name));seed=seed_matrix(f)
        with np.load(args.r16/(key+"_ranks.npz")) as z:
            if not np.array_equal(z["rows"],f["rows"]):raise ValueError("R16 rows differ")
            hold=z["late"]
    with np.load(args.retrieval/(key+".npz")) as z:
        data={k:z[k] for k in z.files}
    if not np.array_equal(f["rows"],data["rows"]):raise ValueError("Retrieval rows differ")
    for name in ("native",*ARMS):
        ids=data[name]
        if ids.shape!=(len(seed),500) or np.any((ids<0)|(ids>=SIZE)) or np.any(np.diff(np.sort(ids),axis=1)==0):
            raise ValueError("Invalid top-500")
        for i,row in enumerate(ids):
            if np.isin(row,seed[i]).any():raise ValueError("Visible seed in retrieval")
    return f,seed,hold,data


def compare500(f,data):
    n=len(f["rows"])
    y=[truth(f,i) for i in range(n)]
    sizes=np.array(list(map(len,y)))
    native=data["native"]
    hit=np.stack([np.isin(v,g) for v,g in zip(native,y,strict=True)])
    base=hit.sum(1)
    additions={};comparison={}
    for arm in ARMS:
        candidates=np.full((n,100),-1,np.int32)
        positions=np.full((n,100),-1,np.int16)
        for i,row in enumerate(data[arm]):
            outside=np.flatnonzero(~np.isin(row,native[i]))[:100]
            candidates[i,:len(outside)]=row[outside];positions[i,:len(outside)]=outside
        additions[arm]=(candidates,positions)
        nhit=np.stack([np.isin(row,g) for row,g in zip(candidates,y,strict=True)])
        standalone=np.array([np.isin(row,g).sum() for row,g in zip(data[arm],y,strict=True)])
        count=(candidates>=0).sum(1)
        before=np.column_stack((np.zeros(n,int),np.cumsum(hit[:,::-1],1)))
        after=np.column_stack((np.zeros(n,int),np.cumsum(nhit,1)))
        ix=np.arange(n)
        comparison[arm]={"native":base,"single":standalone,"sizes":sizes,"by_k":{}}
        for k in BUDGETS:
            use=np.minimum(count,k)
            comparison[arm]["by_k"][k]=[after[ix,use],before[ix,use],use]
    return additions,comparison


def result500(comp,k,mask,scene,challenge):
    gain,lost,admit=[v[mask] for v in comp["by_k"][k]]
    size=comp["sizes"][mask];base=comp["native"][mask];single=comp["single"][mask]
    rec=(base+gain-lost)/size
    summary={"rows":len(size),"native_recall":float(np.mean(base/size)),"single_recall":float(np.mean(single/size)),
             "union_recall":float(rec.mean()),"native_hits":int(base.sum()),"new_hits":int(gain.sum()),
             "lost_hits":int(lost.sum()),"selected_new_slots":int(admit.sum()),"hidden_total":int(size.sum())}
    if challenge:
        summary["competition_mix_recall"]=float(WEIGHTS@np.array([np.mean(rec[scene[mask]==i]) for i in range(6)]))
    summary["sizes"]={}
    for lo,hi in ((1,10),(11,25),(26,50),(51,10**9)):
        sub=(size>=lo)&(size<=hi)
        if sub.any():
            summary["sizes"][str(lo)]={"rows":int(sub.sum()),"hits_gained":int(gain[sub].sum()),"hits_lost":int(lost[sub].sum()),
                                        "native_recall":float(np.mean(base[sub]/size[sub])),"union_recall":float(rec[sub].mean())}
    return summary


def pack_union(native,new,k):
    out=native.copy()
    for i,row in enumerate(new):
        count=min(k,np.count_nonzero(row>=0))
        if count:out[i,-count:]=row[:count]
    return out


class Metadata:
    def __init__(self,root):
        self.items=cpu_load(root/"nn/out_v2/item_emb.npy")
        self.bias=cpu_load(root/"nn/out_v2/item_bias.npy")
        self.queries=cpu_load(root/"nn/out_v2/q_holdout.npy")
        self.qtest=cpu_load(root/"nn/out_v2/q_test.npy")
        with np.load(root/"feat/item_stats.npz") as z:self.count=z["cnt"]
        self.artist=cpu_load(root/"proc/track_artist.npy")
        self.album=cpu_load(root/"proc/track_album.npy")


def candidate_features(meta,f,seed,base,proposals,positions,data,arm,k,test=False):
    n=len(seed);ids=np.full((n,NNEW),-1,np.int32);pos=np.full_like(ids,-1)
    for i,(row,p) in enumerate(zip(proposals[:,:k],positions[:,:k],strict=True)):
        keep=np.flatnonzero((row>=0)&~np.isin(row,base[i]))[:NNEW]
        ids[i,:len(keep)]=row[keep];pos[i,:len(keep)]=p[keep]
    scores=np.take_along_axis(data[arm+"_scores"],pos.clip(min=0),1).astype(np.float32)
    source=data[arm+"_scores"].astype(np.float32)
    q=meta.qtest if test else meta.queries
    chunks=[]
    for begin in range(0,n,128):
        s=slice(begin,min(begin+128,n))
        keys=ids[s].clip(min=0)
        anchors=data["native"][s][:,[0,49,499]]
        targets=np.c_[keys,anchors]
        native=np.einsum("bik,bk->bi",meta.items[targets].astype(np.float32),q[f["rows"][s]].astype(np.float32),optimize=False)+meta.bias[targets]
        raw=native[:,:NNEW]
        span=np.maximum(native[:,[-3]]-native[:,[-1]],.1)
        seed_ok=(seed[s]>=0)&(seed[s]<SIZE);sk=np.where(seed_ok,seed[s],0)
        entity=[]
        for field in (meta.artist,meta.album):
            v=field[keys]
            entity.append(((v[:,:,None]==field[sk][:,None,:])&seed_ok[:,None,:]&(v[:,:,None]>=0)).any(2))
        cols=(np.log1p(pos[s].clip(min=0)),scores[s],(scores[s]-source[s,[-1]])/np.maximum(source[s,[0]]-source[s,[-1]],.1),
              raw,(raw-native[:,[-1]])/span,np.log1p(meta.count[keys]),*entity,
              f["scenario"][s,None],np.log1p(np.arange(NNEW)),native[:,[-1]],native[:,[-2]])
        chunks.append(np.stack(np.broadcast_arrays(*cols),axis=-1).astype(np.float32))
    return ids,np.concatenate(chunks)


def calibrate(args,f,base,features):
    fit=(f["rows"]>=60000)&(f["rows"]<62000)
    targets=[truth(f,i) for i in np.flatnonzero(fit)]
    x=[];y=[]
    for arm,(ids,value) in features.items():
        take=ids[fit]>=0
        gains=np.stack([np.isin(row,t) for row,t in zip(ids[fit],targets,strict=True)])
        x.append(value[fit][take]);y.append(gains[take])
    model=xgb.train(dict(objective="binary:logistic",tree_method="hist",eta=.075,max_depth=3,min_child_weight=30,
                         reg_lambda=10,nthread=2,max_bin=63,seed=7981),xgb.DMatrix(np.concatenate(x),label=np.concatenate(y),nthread=2),num_boost_round=58)
    model.save_model(args.out/"admission.ubj")
    labels=np.stack([np.isin(row,t) for row,t in zip(base[fit],targets,strict=True)])
    prior=np.empty((6,50))
    for scene in range(6):
        m=f["scenario"][fit]==scene
        prior[scene]=IsotonicRegression(increasing=False).fit_transform(np.arange(50),(labels[m].sum(0)+35*labels.mean(0)+1)/(m.sum()+37))
    np.save(args.out/"base_prior.npy",prior)
    return model,prior,int(np.concatenate(y).sum())


def blend(base,scene,ids,model,features,prior,weight):
    if not weight:return base
    p=model.inplace_predict(features.reshape(-1,features.shape[-1])).reshape(ids.shape)
    p=np.where(ids>=0,p,-np.inf)
    sel=np.argsort(-p,axis=1,kind="stable")[:,:3]
    tracks=np.c_[base,np.take_along_axis(ids,sel,1)]
    odds=np.c_[prior[scene],weight*np.take_along_axis(p,sel,1)]
    return np.take_along_axis(tracks,np.argsort(-odds,axis=1,kind="stable")[:,:50],1)


def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    meta=Metadata(args.root)
    rec={"top500_source":"Full-metadata exhaustive retrieval with original visible seeds excluded.",
         "training_scope":"All candidate adaptation tags sourced from 8192 disjoint fit groups. Candidate admission calibrated on 60000–62000 only; older R16 parent components historically fit on these rows.",
         "selection":[62000,63500],"confirmation":[63500,65000],"fixed":[0,10000],"reserve":[65000,70000],
         "fallback_diagnostic_slots":25,"fallback_diagnostic_admission_strength":1.,"top500":{},"top50":{}}
    for key in ("development","fresh","fixed","reserve"):
        f,seed,base,data=bundle(args,key)
        adds,comp=compare500(f,data)
        rows=f["rows"];all_rows=np.ones(len(rows),bool)
        if key=="development":
            select=(rows>=62000)&(rows<63500);confirm=rows>=63500
            grid={k:[result500(comp["focused"],k,m,f["scenario"],True)["competition_mix_recall"] for m in (select,confirm)] for k in BUDGETS}
            chosen=max(BUDGETS,key=lambda k:(grid[k][0],-k));diagnostic=chosen or 25
            rec.update(selected_slots=chosen,diagnostic_slots=diagnostic,retrieval_grid=grid)
            print("Locked retrieval slots",chosen,grid,flush=True)
        windows={"select":select,"confirm":confirm} if key=="development" else {key:all_rows}
        for label,mask in windows.items():
            rec["top500"][label]={arm:result500(v,diagnostic,mask,f["scenario"],key!="fresh") for arm,v in comp.items()}
        if key=="fresh":
            arr={arm:pack_union(data["native"],adds[arm][0],diagnostic) for arm in ARMS}
            np.savez_compressed(args.out/"fresh_candidates.npz",rows=rows,donors=np.load(args.fresh/"fresh.npz")["donors"],native=data["native"],**arr)
            print("Fresh same-budget", {a:(b["union_recall"],b["new_hits"],b["lost_hits"]) for a,b in rec["top500"]["fresh"].items()},flush=True)
            save_json(args.out/"metrics.json",rec);continue
        features={a:candidate_features(meta,f,seed,base,*adds[a],data,a,diagnostic) for a in ARMS}
        if key=="development":
            model,prior,positives=calibrate(args,f,base,features)
            curve={a:{} for a in ARMS}
            for arm,(ids,x) in features.items():
                for w in AMOUNTS:
                    rank=blend(base,f["scenario"],ids,model,x,prior,w)
                    curve[arm][w]=[score(f,rank,m)["overall"]["score"] for m in (select,confirm)]
            weight=max(AMOUNTS,key=lambda w:(curve["focused"][w][0],-w))
            amount=weight or 1.
            confirmed=bool(chosen and weight and curve["focused"][weight][1]>max(curve["focused"][0.][1],*[curve[a][weight][1] for a in ARMS if a!="focused"]))
            rec.update(selected_admission_weight=weight,reported_admission_weight=amount,confirmed=confirmed,
                       fit_candidate_hits=positives,admission_grid=curve)
            print("Locked admission",weight,"confirmation",confirmed,flush=True)
        ranked={arm:blend(base,f["scenario"],ids,model,x,prior,amount) for arm,(ids,x) in features.items()}
        for v in ranked.values():validate_lists(f,v)
        out={"r16":base,"r13":f["final_ids"],**ranked}
        np.savez_compressed(args.out/(key+"_ranks.npz"),rows=rows,**out)
        if key!="development":
            metrics={arm:score(f,v)["overall"] for arm,v in out.items()}
            agg={}
            for arm,v in ranked.items():
                admit=hit=drop=0
                for i,row in enumerate(v):
                    gold=truth(f,i);new=row[~np.isin(row,base[i])];old=base[i][~np.isin(base[i],row)]
                    admit+=len(new);hit+=np.isin(new,gold).sum();drop+=np.isin(old,gold).sum()
                agg[arm]={"admitted":admit,"gained_hits":int(hit),"lost_hits":int(drop)}
            rec["top50"][key]={"scores":metrics,"outside":agg,"paired_r16":evaluate(dict(f,final_ids=base),ranked["focused"],500,13817)}
            print(key,{arm:v["score"] for arm,v in metrics.items()},agg["focused"],flush=True)
        save_json(args.out/"metrics.json",rec)
    rec["qualified"]=bool(confirmed and all(rec["top50"][key]["scores"]["focused"]["score"]>max(v["score"] for arm,v in rec["top50"][key]["scores"].items() if arm!="focused") for key in ("fixed","reserve")))
    save_json(args.out/"metrics.json",rec)
    print("Finished",rec["qualified"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--parent",type=Path,default=Path("/dev/shm/deezer_native_sl001_round13_heads"))
    p.add_argument("--reserve",type=Path,default=Path("/dev/shm/deezer_native_aligned_reserve_r13/reserve_65000_70000.npz"))
    p.add_argument("--r16",type=Path,default=Path("/dev/shm/dz-paired-taste-r16/results"))
    p.add_argument("--fresh",type=Path,required=True)
    p.add_argument("--retrieval",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
