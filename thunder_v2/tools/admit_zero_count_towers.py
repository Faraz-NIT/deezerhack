"""Admit unseen donor-frequency tracks from real and matched control catalog searches."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression

from directional_sequence_control import export, read_panel, score, validate_lists
from evaluate_retrained_towers import parent, seed_matrix
from export_tower_family_ranks import LocalFeatures, build
from item_effect_rerank import truth
from paired_playlist_score import evaluate
from retrain_residual_towers import COLLAB, SIZE, WIDTH, Model, cpu_load, cuda, save_json, sha


DEPTH, BUDGET, MAX_ADMIT = 64, 16, 3
METHODS = ("joint", "native", "shuffled")
MULTIPLIERS = (0., .25, .5, 1., 2., 4.)
WINDOWS = {"fit":"development_70000_80000", "development":"development_60000_65000",
           "fixed":"validation", "reserve":"reserve_65000_70000", "test":"test"}


class ZeroCatalog:
    def __init__(self, args):
        with np.load(args.root/"feat/item_stats.npz") as z:
            zero = np.flatnonzero(z["cnt"][:SIZE]==0).astype(np.int32)
        keys = [zero, np.array([0])]
        for name in WINDOWS.values():
            with np.load(parent(args,name)) as z:
                seeds = z["seed_idx"]
                keys.extend((np.unique(z["final_ids"]),np.unique(seeds[(seeds>=0)&(seeds<SIZE)])))
        keys = np.unique(np.concatenate(keys))
        self.zero = zero
        self.slot = np.full(SIZE,-1,np.int32)
        self.slot[zero] = np.arange(len(zero))
        self.compact = build(args,keys)
        raw = cpu_load(args.root/"nn/out_v2/item_emb.npy")
        self.native = LocalFeatures(keys,cuda(raw[keys],torch.float16))
        self.bias = cuda(cpu_load(args.root/"nn/out_v2/item_bias.npy")[:SIZE],torch.float16)
        self.zero_items = self.native[cuda(zero).long()]
        self.zero_bias = self.bias[cuda(zero).long()]
        state = torch.load(args.fit/"joint.pt",map_location="cpu",weights_only=True)
        self.net = Model("joint")
        self.net.load_state_dict(state["state"])
        self.net = self.net.cuda().eval()
        features = self.compact.feat[cuda(zero).long()]
        self.zero_base = features[:,:WIDTH].to(torch.bfloat16).contiguous()
        with torch.inference_mode(), torch.autocast("cuda",dtype=torch.bfloat16):
            self.zero_change = torch.cat([self.net.item_change(f).to(torch.bfloat16) for f in features.split(16384)])
        proc = args.root/"proc"
        self.artist, self.album, self.pop = (cpu_load(proc/f"track_{k}.npy") for k in ("artist","album","poprank"))
        self.anchor = cpu_load(args.root/"feat/v3_holdout_cand.npy")
        self.optional = [cpu_load(args.root/f"nn/{k}.npy") for k in ("out_v2/holdout_ix","out_mm/holdout_ix","out_mm/tail_holdout_ix")]


def excluded(f):
    return np.concatenate((f["ids"],f["final_ids"],f["near_ids"],seed_matrix(f)),axis=1)


@torch.inference_mode()
def candidates(f, catalog, query):
    blocked = excluded(f)
    valid = (blocked>=0)&(blocked<SIZE)
    blocked = np.where(valid,catalog.slot[np.clip(blocked,0,SIZE-1)],-1)
    output = {k:np.empty((len(f["rows"]),DEPTH),np.int32) for k in ("joint","native")}
    for begin in range(0,len(blocked),192):
        s = slice(begin,min(len(blocked),begin+192))
        q = cuda(query[f["rows"][s]])
        scene = cuda(f["scenario"][s])
        with torch.autocast("cuda",dtype=torch.bfloat16):
            q0, dq = catalog.net.query(q,scene,catalog.compact.proj)
        best = {k:torch.full((len(q),DEPTH),-torch.inf,device="cuda") for k in output}
        index = {k:torch.full((len(q),DEPTH),-1,device="cuda",dtype=torch.long) for k in output}
        for lo in range(0,len(catalog.zero),65536):
            hi = min(len(catalog.zero),lo+65536)
            t = slice(lo,hi)
            native = (q.half()@catalog.zero_items[t].T + catalog.zero_bias[t]).float()
            rr, cc = np.nonzero((blocked[s]>=lo)&(blocked[s]<hi))
            native[cuda(rr).long(),cuda(blocked[s][rr,cc]-lo).long()] = -torch.inf
            change = ((dq.bfloat16()@catalog.zero_base[t].T).float() +
                      ((q0+dq).bfloat16()@catalog.zero_change[t].T).float())/WIDTH**.5
            for k,raw in (("native",native),("joint",native+change)):
                value, pos = raw.topk(DEPTH,dim=1)
                pool = torch.cat((best[k],value),1)
                items = torch.cat((index[k],pos+lo),1)
                best[k], which = pool.topk(DEPTH,dim=1)
                index[k] = torch.gather(items,1,which)
        for arm, places in index.items():
            output[arm][s] = catalog.zero[places.cpu().numpy()]
    return output


def arms(f, pool):
    real = {k:pool[k][:,:BUDGET].copy() for k in ("joint","native")}
    control = np.empty_like(real["joint"])
    forbidden = excluded(f)
    for scene in range(6):
        rows = np.flatnonzero(f["scenario"]==scene)
        ordered = np.random.default_rng(19417+scene).permutation(rows)
        peers = np.roll(ordered,1)
        for i,peer in zip(ordered,peers,strict=True):
            picks = pool["joint"][peer]
            eligible = picks[~np.isin(picks,forbidden[i])]
            if len(eligible)<BUDGET:
                raise ValueError("Insufficient matched shuffled proposals")
            control[i] = eligible[:BUDGET]
    real["shuffled"] = control
    for name,ids in real.items():
        if np.any(np.diff(np.sort(ids),axis=1)==0):
            raise ValueError(f"Duplicate {name} proposals")
        for i,row in enumerate(ids):
            if np.isin(row,forbidden[i]).any():
                raise ValueError(f"Parent or visible {name} proposal")
    return real


@torch.inference_mode()
def features(f, catalog, query, proposed):
    result = {k:[] for k in METHODS}
    seeds = seed_matrix(f)
    for begin in range(0,len(seeds),96):
        s = slice(begin,min(len(seeds),begin+96))
        q = cuda(query[f["rows"][s]])
        scene = cuda(f["scenario"][s])
        known = (seeds[s]>=0)&(seeds[s]<SIZE)
        sk = np.where(known,seeds[s],0)
        sv = catalog.compact.feat[cuda(sk).long()][:,:,WIDTH:WIDTH+COLLAB].float()
        seed_ok = cuda(known) & sv.abs().sum(-1).gt(0)
        keys = np.concatenate((f["final_ids"][s],*[proposed[k][s] for k in METHODS]),axis=1)
        ids = cuda(keys).long()
        item = catalog.compact.feat[ids]
        native = ((catalog.native[ids]@q.half().unsqueeze(-1)).squeeze(-1)+catalog.bias[ids]).float().cpu().numpy()
        joint = native+catalog.net.delta(q,scene,item,catalog.compact.proj).cpu().numpy()
        def anchor(x):
            lo,mid,hi=np.percentile(x[:,:50],(10,50,90),axis=1,keepdims=True)
            return np.clip((x-mid)/np.maximum(hi-lo,.1),-12.,12.)
        nz,jz=anchor(native),anchor(joint)
        sim = torch.bmm(item[:,:,WIDTH:WIDTH+COLLAB].float(),sv.transpose(1,2))/COLLAB
        mx = sim.masked_fill(~seed_ok[:,None],-1.).amax(-1)
        mx[~seed_ok.any(1)]=0.
        mx=mx.cpu().numpy()
        for a,k in enumerate(METHODS):
            pos=slice(50+BUDGET*a,50+BUDGET*(a+1))
            tracks=keys[:,pos]
            cat=[]
            for field in (catalog.artist,catalog.album):
                value=field[tracks]
                cat.append(((value[:,:,None]==field[sk][:,None,:])&(value[:,:,None]>=0)&known[:,None,:]).any(2))
            cols=(nz[:,pos],jz[:,pos],(joint-native)[:,pos],native[:,pos],joint[:,pos],
                  np.log1p(np.arange(BUDGET)), mx[:,pos], *cat,
                  np.log1p(np.maximum(catalog.pop[tracks],0)),f["scenario"][s,None],
                  np.median(native[:,:50],axis=1,keepdims=True), np.median(joint[:,:50],axis=1,keepdims=True),
                  f["near_weights"][s,None],np.log(np.maximum(f["scores"][s,[0]]-f["scores"][s,[49]],1e-5)))
            result[k].append(np.stack(np.broadcast_arrays(*cols),axis=-1).astype(np.float32))
    return {k:np.concatenate(v) for k,v in result.items()}


def hidden_labels(f, ids):
    return np.stack([np.isin(row,truth(f,i)) for i,row in enumerate(ids)])


def fit(args, f, proposed, values):
    x=np.concatenate([values[k].reshape(-1,values[k].shape[-1]) for k in ("joint","native")])
    y=np.concatenate([hidden_labels(f,proposed[k]).ravel() for k in ("joint","native")])
    model=xgb.train(dict(objective="binary:logistic",tree_method="hist",max_depth=3,eta=.07,
                         reg_lambda=15,min_child_weight=18,nthread=3,seed=46701,max_bin=63),
                    xgb.DMatrix(x,label=y,nthread=3),num_boost_round=64)
    model.save_model(args.out/"admission.ubj")
    baseline=hidden_labels(f,f["final_ids"])
    prior=np.empty((6,50))
    for scene in range(6):
        rows=f["scenario"]==scene
        rates=(baseline[rows].sum(0)+1+35*baseline.mean(0))/(rows.sum()+37)
        prior[scene]=IsotonicRegression(increasing=False).fit_transform(np.arange(50),rates)
    np.save(args.out/"incumbent_rank_priors.npy",prior,allow_pickle=False)
    return model,prior,int(y.sum())


def merge(f, ids, utility, prior, weight):
    if not weight:
        return f["final_ids"].copy()
    best=np.argsort(-utility,axis=1,kind="stable")[:,:MAX_ADMIT]
    candidates=np.concatenate((f["final_ids"],np.take_along_axis(ids,best,1)),1)
    values=np.concatenate((prior[f["scenario"]],weight*np.take_along_axis(utility,best,1)),1)
    order=np.argsort(-values,axis=1,kind="stable")[:,:50]
    return np.take_along_axis(candidates,order,axis=1)


def audit(f, catalog, proposals, winners):
    result=dict(proposed_hidden=0,outside_admitted=0,outside_hits=0,displaced_parent_hits=0,
                admitted_beyond_full_ancestral_pool=0,hits_beyond_full_ancestral_pool=0,changed_playlists=0)
    for i,row in enumerate(winners):
        hidden=truth(f,i)
        old=f["final_ids"][i]
        fresh=row[~np.isin(row,old)]
        if not len(fresh):
            result["proposed_hidden"]+=np.isin(proposals[i],hidden).sum()
            continue
        original=int(f["rows"][i])
        broad=np.concatenate([catalog.anchor[original],f["ids"][i],f["near_ids"][i],*[o[original] for o in catalog.optional]])
        outside=fresh[~np.isin(fresh,broad)]
        result["proposed_hidden"]+=np.isin(proposals[i],hidden).sum()
        result["outside_admitted"]+=len(fresh)
        result["outside_hits"]+=np.isin(fresh,hidden).sum()
        result["displaced_parent_hits"]+=np.isin(old[~np.isin(old,row)],hidden).sum()
        result["admitted_beyond_full_ancestral_pool"]+=len(outside)
        result["hits_beyond_full_ancestral_pool"]+=np.isin(outside,hidden).sum()
        result["changed_playlists"]+=1
    return {k:int(v) for k,v in result.items()}


def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory)
    catalog=ZeroCatalog(args)
    record={"origin":"Zero-count restriction chosen from prior fixed-panel band diagnostics, so fixed is exploratory.",
            "fit_rows":[70000,80000],"selection_rows":[62000,63500],"confirmation_rows":[63500,65000],
            "zero_catalog":len(catalog.zero),"candidate_source":"Exact search of all eligible zero-count tracks outside parent head, near pool and visible seeds.",
            "proposal_budget":BUDGET,"max_admit":MAX_ADMIT,"multipliers":MULTIPLIERS,"joint_sha256":sha(args.fit/"joint.pt")}
    q=cpu_load(args.root/"nn/out_v2/q_holdout.npy")
    with np.load(args.root/"proc/holdout.npz") as z:
        donors=z["pl"]
    if np.intersect1d(donors[70000:80000],donors[np.r_[0:10000,62000:70000]]).size:
        raise ValueError("Admission fit donor leakage")
    for panel,name in WINDOWS.items():
        if panel=="test" and not record["qualified"]:
            continue
        f=read_panel(parent(args,name))
        query=cpu_load(args.root/"nn/out_v2/q_test.npy") if panel=="test" else q
        proposals=arms(f,candidates(f,catalog,query))
        if any(np.any(catalog.slot[v]<0) for v in proposals.values()):
            raise ValueError("Found a nonzero-frequency outside candidate")
        values=features(f,catalog,query,proposals)
        if panel=="fit":
            model,prior,positives=fit(args,f,proposals,values)
            record.update(fit_positive_examples=positives,admission_model_sha256=sha(args.out/"admission.ubj"))
            print("Trained",len(f["rows"]),"groups,",positives,"positive candidate exposures",flush=True)
            continue
        utility={k:model.inplace_predict(v.reshape(-1,v.shape[-1])).reshape(v.shape[:2]) for k,v in values.items()}
        if panel=="development":
            select=(f["rows"]>=62000)&(f["rows"]<63500)
            confirm=f["rows"]>=63500
            curve={k:{} for k in METHODS}
            for arm in METHODS:
                for w in MULTIPLIERS:
                    ranks=merge(f,proposals[arm],utility[arm],prior,w)
                    curve[arm][w]=[score(f,ranks,mask)["overall"]["score"] for mask in (select,confirm)]
            weight=max(MULTIPLIERS,key=lambda w:(curve["joint"][w][0],-w))
            diagnostic=weight or 1.
            confirmed=bool(weight and curve["joint"][weight][1]>max(curve["joint"][0.][1],curve["native"][weight][1],curve["shuffled"][weight][1]))
            record.update(development=curve,locked_weight=weight,reported_weight=diagnostic,confirmed=confirmed)
            save_json(args.out/"metrics.json",record)
            print("Locked",weight,"confirmation",confirmed,flush=True)
        ranks={k:merge(f,proposals[k],utility[k],prior,diagnostic) for k in METHODS}
        for v in ranks.values():
            validate_lists(f,v)
        out=args.out/(panel+"_ranks.npz")
        np.savez_compressed(out,rows=f["rows"],parent=f["final_ids"],**ranks,
                            **{k+"_candidates":v for k,v in proposals.items()})
        if panel in ("fixed","reserve"):
            result={"parent":score(f,f["final_ids"])["overall"],**{k:score(f,v)["overall"] for k,v in ranks.items()}}
            expected=.2278138917706327 if panel=="fixed" else .22501685257671422
            if abs(result["parent"]["score"]-expected)>1e-12:
                raise ValueError(f"Wrong {panel} ancestor")
            record[panel]={"scores":result,"outside":{k:audit(f,catalog,proposals[k],v) for k,v in ranks.items()},
                           "paired":evaluate(f,ranks["joint"],600,230909),"rank_sha256":sha(out)}
            print(panel,{k:v["score"] for k,v in result.items()},record[panel]["outside"],flush=True)
            if panel=="reserve":
                record["qualified"]=bool(confirmed and all(record[p]["scores"]["joint"]["score"]>
                    max(record[p]["scores"][a]["score"] for a in ("native","shuffled","parent")) for p in ("fixed","reserve")))
        if panel=="test":
            record["submission_sha256"]=export(args.root,args.out/"submission.csv",f,ranks["joint"])
        save_json(args.out/"metrics.json",record)
    print("Finished",record["qualified"],torch.cuda.max_memory_reserved()/1024**3,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--parent",type=Path,default=Path("/dev/shm/deezer_native_sl001_round13_heads"))
    p.add_argument("--reserve",type=Path,default=Path("/dev/shm/deezer_native_aligned_reserve_r13/reserve_65000_70000.npz"))
    p.add_argument("--fit",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
