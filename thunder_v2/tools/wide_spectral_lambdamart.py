"""Test supervised graph features across the full wider-interest candidate union."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import xgboost as xgb

from entity_collaboration_ranker import DEV, VAL
from export_interest_union import load_near
from graph_union_benchmark import FrozenHead, score_top
from scenario_union import dense_blend
from tail_ceiling import load, summarize
from train_neural_union import canonical
from train_union_scale import WIDE_WIDTHS, WideInterestStore


FIT = np.r_[20_000:31_000,60_000:65_000]
BANDS = ((0,64),(64,192),(192,384))
BASE = 52
EXTRA = 13
ARMS = ("wide52","permuted_graph","spectral_graph")
TREES = (72,144)
BLENDS = (.05,.15,.35,.60)
LEARNED_HEAD = 160


def permuted_rows(degree):
    buckets=np.floor(4*np.log2(degree)).astype(np.int32)
    shuffled=np.arange(len(degree),dtype=np.int32)
    rng=np.random.default_rng(29711)
    for k in np.unique(buckets):
        match=np.flatnonzero(buckets==k)
        shuffled[match]=rng.permutation(match)
    if not np.array_equal(buckets,buckets[shuffled]) or len(np.unique(shuffled))!=len(degree):
        raise ValueError("The matched graph permutation failed to preserve item popularity bands.")
    return shuffled


class SpectralFeatures:
    def __init__(self,expanded,pinned,catalog_size):
        with np.load(expanded,allow_pickle=False) as f:
            vocab,factors,degree=(f[k] for k in ("vocabulary","basis","degree"))
        with np.load(pinned,allow_pickle=False) as f:
            if (not np.array_equal(vocab,f["track_ids"]) or not np.array_equal(degree,f["sqrt_degree"])
                    or not np.array_equal(factors[:,:192],f["basis"])):
                raise ValueError("The extended graph features must keep the real pinned basis exactly.")
        if (factors.shape!=(len(vocab),384) or len(degree)!=len(vocab) or np.any(degree<=0)
                or not np.isfinite(factors).all() or np.any((vocab<0)|(vocab>=catalog_size))):
            raise ValueError("The spectral model disagrees with the eligible catalog.")
        self.factors=factors
        self.degree=degree
        self.mapping=np.full(catalog_size,-1,dtype=np.int32)
        self.mapping[vocab]=np.arange(len(vocab),dtype=np.int32)
        self.placebo=permuted_rows(degree)
        self.norms=np.column_stack([np.linalg.norm(factors[:,lo:hi],axis=1) for lo,hi in BANDS])

    def apply(self,items,visible):
        active=self.mapping[items]
        visible=self.mapping[np.unique(visible)]
        known=np.unique(visible[visible>=0])
        has=active>=0
        eligible=active[has]
        frames=[]
        for identity in (self.placebo,None):
            feature=np.full((len(items),EXTRA),np.nan,dtype=np.float32)
            feature[:,11]=len(known)/max(len(visible),1)
            feature[:,12]=has
            if len(known) and len(eligible):
                donors=known if identity is None else identity[known]
                targets=eligible if identity is None else identity[eligible]
                q=(self.factors[donors]/self.degree[known,None]).sum(axis=0)
                item_basis=self.factors[targets]
                exact=[]
                for band,(lo,hi) in enumerate(BANDS):
                    corr=item_basis[:,lo:hi]@q[lo:hi]
                    score=corr*self.degree[eligible]
                    cosine=corr/np.maximum(self.norms[targets,band]*np.linalg.norm(q[lo:hi]),1e-8)
                    by_rank=np.argsort(np.argsort(-score,kind="stable"),kind="stable")
                    feature[has,3*band:3*band+3]=np.column_stack((score,cosine,np.log1p(by_rank)))
                    exact.append(score)
                feature[has,9]=exact[0]+exact[1]
                feature[has,10]=feature[has,9]+exact[2]
            frames.append(feature)
        return tuple(frames)


class GraphStore(WideInterestStore):
    def __init__(self,args):
        super().__init__(args.root)
        self.limit=pq.ParquetFile(args.root/"proc/track_text.parquet").metadata.num_rows
        self.spectral=SpectralFeatures(args.expanded,args.pinned,len(self.count))

    def query(self,row):
        visible=self.seeds(row)
        choices=[(item[item<self.limit],score[item<self.limit]) for item,score in self.ranked(row,visible)]
        ids,ordinary=self.features(choices,visible,row)
        if ordinary.shape!=(len(ids),BASE) or len(ids)<50 or np.any(ids>=self.limit) or np.any(ids<0):
            raise ValueError("The whole wider-interest candidate union has an unexpected input schema.")
        fake,real=self.spectral.apply(ids,visible)
        return ids,ordinary,fake,real,visible

    def audit_oof(self,root,rows):
        _,oof=self.sources[0]
        for fold in range(5):
            start=10_000+20_000*fold
            match=rows[(rows>=start)&(rows<start+20_000)]
            if not len(match):
                continue
            sample=np.unique(np.r_[match[::333],match[-1]])
            raw=load(root,f"xenc/v3_x3a_f{fold}of5_s0_oof.npy")
            if not np.allclose(oof[sample],raw[sample-start],rtol=1e-5,atol=1e-6,equal_nan=True):
                raise ValueError(f"The original cross-encoder source is not the archived OOF estimate on fold {fold}.")


def pack(store,args):
    before=monotonic()
    out=args.output
    capacity=len(FIT)*sum(WIDE_WIDTHS)
    bytes_expected=capacity*(4*(BASE+2*EXTRA)+1)
    if shutil.disk_usage(out).free<bytes_expected:
        raise RuntimeError("The matched wider-interest matrices need more temporary shared memory.")
    files=("wide52","permuted","spectral")
    matrices=[np.lib.format.open_memmap(out/f"{key}.npy",mode="w+",dtype=np.float32,shape=(capacity,width))
              for key,width in zip(files,(BASE,EXTRA,EXTRA),strict=True)]
    labels=np.lib.format.open_memmap(out/"labels.npy",mode="w+",dtype=np.bool_,shape=(capacity,))
    counts=np.empty(len(FIT),dtype=np.int32)
    end=0
    for i,row in enumerate(FIT):
        ids,*data,_=store.query(row)
        stop=end+len(ids)
        for target,source in zip(matrices,data,strict=True):
            target[end:stop]=source
        labels[end:stop]=np.isin(ids,store.truth(row))
        counts[i]=len(ids)
        end=stop
        if (i+1)%2000==0:
            print(f"Prepared {i+1:,}/{len(FIT):,} full-slate groups and {end:,} rows in {monotonic()-before:.0f}s",flush=True)
    for dest in (*matrices,labels):
        dest.flush()
    np.savez(out/"packed.npz",groups=FIT,sizes=counts,total=end,capacity=capacity)


def train(store,args):
    output=args.output
    with np.load(output/"packed.npz",allow_pickle=False) as cached:
        sizes,total,rows=cached["sizes"],int(cached["total"]),cached["groups"]
    if not np.array_equal(rows,FIT) or int(sizes.sum())!=total:
        raise ValueError("The matched feature pack contains different ranking groups.")
    ordinary=np.load(output/"wide52.npy",mmap_mode="r")[:total]
    labels=np.load(output/"labels.npy",mmap_mode="r")[:total]
    groups=np.repeat(np.arange(len(FIT),dtype=np.int32),sizes)
    counts=np.diff(store.masks["hid_ptr"])[FIT]
    weights=np.clip((35/counts)**.38,.35,2.7)
    settings=dict(tree_method="hist",objective="rank:ndcg",device=args.device,eta=.065,max_depth=6,min_child_weight=40,
                  reg_lambda=7.,subsample=.88,colsample_bytree=1.,lambdarank_pair_method="topk",
                  lambdarank_num_pair_per_sample=30,max_bin=64,nthread=args.threads,seed=3117)
    for arm,name in enumerate(ARMS):
        start=monotonic()
        path=output/f"{name}.ubj"
        if args.reuse and path.is_file():
            continue
        features=ordinary
        if arm:
            extra=np.load(output/("permuted.npy" if arm==1 else "spectral.npy"),mmap_mode="r")[:total]
            features=np.column_stack((ordinary,extra))
        if args.device=="cuda":
            memory=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True)
            if int(memory.strip())<55*1024:
                raise RuntimeError(f"Wait for at least 55 GiB free before training {name}.")
        matrix=xgb.QuantileDMatrix(features,label=labels,qid=groups,weight=weights,max_bin=64,nthread=args.threads)
        del features
        print(f"Packed matched rank data for {name} in {monotonic()-start:.0f}s",flush=True)
        model=xgb.train(settings,matrix,num_boost_round=max(TREES))
        del matrix
        model.set_param({"device":"cpu","nthread":args.threads})
        model.save_model(path)
        print(f"Fitted {name} on {total:,} candidates from {len(FIT):,} groups in {monotonic()-start:.0f}s",flush=True)


def key(choice):
    if choice=="parent":
        return choice
    arm,trees,amount=choice
    return f"{ARMS[arm]}_{trees}_{amount:.2f}"


def evaluate(store,models,parent,near,rows,choices,capture=None):
    score={c:np.empty((len(rows),2),dtype=np.float64) for c in choices}
    hits={c:np.zeros((len(rows),4),dtype=np.int32) for c in choices}
    lengths=np.empty(len(rows),dtype=np.int32)
    eligible=np.empty(len(rows),dtype=np.int32)
    details={(a,t) for a,t,_ in (c for c in choices if c!="parent")}
    start=monotonic()
    for off in range(0,len(rows),128):
        chunk=rows[off:off+128]
        material=[store.query(int(r)) for r in chunk]
        base=np.concatenate([x[1] for x in material])
        features=(base,*[np.column_stack((base,np.concatenate([x[j] for x in material]))) for j in (2,3)])
        logits={(a,t):models[a].inplace_predict(features[a],iteration_range=(0,t)) for a,t in details}
        ptr=np.r_[0,np.cumsum([len(x[0]) for x in material])]
        for j,(row,(ids,_,_,real,visible)) in enumerate(zip(chunk,material,strict=True)):
            i=off+j
            dense,sparse,votes,near_weight,old=parent.get(row)
            original=near.rank_candidates(*dense,sparse,votes,[near_weight])[0] if near_weight else dense[0][:50]
            if not np.array_equal(original,old):
                raise ValueError("Frozen parent ensemble and sparse replay differ.")
            truth=store.truth(row)
            lengths[i]=len(ids)
            eligible[i]=np.isfinite(real[:,9]).sum()
            learned={(a,t):canonical(ids,logits[a,t][ptr[j]:ptr[j+1]],visible,LEARNED_HEAD) for a,t in details}
            outside=np.r_[dense[0],sparse]
            past=np.isin(old,truth)
            for case in choices:
                result=old
                if case!="parent":
                    arm,trees,amount=case
                    proposal,confidence=dense_blend(dense,learned[arm,trees],amount)
                    result=near.rank_candidates(proposal,confidence,sparse,votes,[near_weight])[0] if near_weight else proposal[:50]
                inside=np.isin(result,truth)
                fresh=~np.isin(result,outside)
                hits[case][i]=[np.count_nonzero(fresh),np.count_nonzero(inside&fresh),
                               np.count_nonzero(past&~np.isin(old,result)),int(not np.array_equal(old,result))]
                score[case][i]=score_top(truth,result)[0]
                if capture is not None:
                    capture[case][i]=result
        if off and off%2048==0:
            print(f"Scored {off:,}/{len(rows):,} complete held-out slates in {monotonic()-start:.0f}s",flush=True)
    return score,hits,lengths,eligible


def evidence(data):
    names=("outside_head_admits","outside_head_hits","hidden_hits_removed","changed_lists")
    return dict(zip(names,data.sum(axis=0).tolist(),strict=True))


def run(args):
    start=monotonic()
    args.output.mkdir(parents=True,exist_ok=True)
    store=GraphStore(args)
    store.audit_oof(args.root,np.r_[FIT,DEV])
    if not args.eval_only:
        if not args.reuse or not (args.output/"packed.npz").is_file():
            pack(store,args)
        if args.pack_only:
            return
        train(store,args)
        if args.fit_only:
            return
    model=[xgb.Booster(model_file=str(args.output/f"{name}.ubj"),params={"device":"cpu","nthread":args.threads}) for name in ARMS]
    parent=FrozenHead([args.heads/"development_70000_80000.npz",args.heads/"validation.npz"])
    near=load_near(args.root)
    cases=tuple((a,t,w) for a in range(len(ARMS)) for t in TREES for w in BLENDS)
    values,activity,_,_=evaluate(store,model,parent,near,DEV,("parent",*cases))
    half=len(DEV)//2
    scenario=store.masks["scenario"][DEV]
    dev={key(c):{part:{"metrics":summarize(data[s],scenario[s])["overall"],"admissions":evidence(activity[c][s])}
                for part,s in (("selection",slice(None,half)),("confirmation",slice(half,None)))} for c,data in values.items()}
    def tune(case):
        return dev[key(case)]["selection"]["metrics"]["score"],case=="parent",-(case[2] if case!="parent" else 0.),-(case[1] if case!="parent" else 0)
    optimum=tuple(max((c for c in cases if c[0]==a),key=tune) for a in range(len(ARMS)))
    selected=max(("parent",*optimum),key=tune)
    graph=optimum[-1]
    matched=tuple((a,*graph[1:]) for a in range(len(ARMS)-1))
    fixed_choices=tuple(dict.fromkeys(("parent",*optimum,*matched)))
    capture={c:np.empty((len(VAL),50),dtype=np.int32) for c in fixed_choices}
    values,activity,lengths,support=evaluate(store,model,parent,near,VAL,fixed_choices,capture=capture)
    validation={key(c):{"metrics":summarize(data,store.masks["scenario"][VAL]),"admissions":evidence(activity[c])} for c,data in values.items()}
    if abs(validation["parent"]["metrics"]["overall"]["score"]-args.reference)>1e-10:
        raise ValueError("The equal-bank frozen parent score failed replay.")
    for result in capture.values():
        if (np.any((result<0)|(result>=store.limit)) or np.any(np.diff(np.sort(result,axis=1),axis=1)==0)
                or any(np.isin(ranked,store.seeds(row)).any() for ranked,row in zip(result,VAL,strict=True))):
            raise ValueError("An evaluated ranking repeats a track or includes an unavailable or visible ID.")
    winner=key(selected)
    did_promote=(selected!="parent" and dev[winner]["confirmation"]["metrics"]["score"]>dev["parent"]["confirmation"]["metrics"]["score"]
                 and validation[winner]["metrics"]["overall"]["score"]>args.reference)
    graph_value=key(graph)
    direct_graph=all(dev[graph_value][part]["metrics"]["score"]>max(dev[key(control)][part]["metrics"]["score"] for control in ("parent",*matched))
                     for part in ("selection","confirmation"))
    direct_graph=bool(direct_graph and validation[graph_value]["metrics"]["overall"]["score"]>max(
        validation[key(control)]["metrics"]["overall"]["score"] for control in ("parent",*matched)))
    link={"fit_rows":[[20_000,31_000],[60_000,65_000]],"fit_groups":len(FIT),"selection":[70_000,75_000],
          "confirmation":[75_000,80_000],"validation_rows":[0,10_000],"vocabulary":int(len(store.spectral.factors)),
          "features":[BASE,BASE+EXTRA,BASE+EXTRA],"wide_widths":WIDE_WIDTHS,"mean_fixed_candidates":float(lengths.mean()),
          "mean_fixed_graph_supported_candidates":float(support.mean()),"joint_selected":winner,"graph_selected":graph_value,
          "independent_choices":[key(c) for c in optimum],"matched_graph_controls":[key(c) for c in matched],"promoted":bool(did_promote),
          "graph_advantage_vs_controls":direct_graph,"development":dev,"validation":validation,"seconds":monotonic()-start}
    (args.output/"metrics.json").write_text(json.dumps(link,indent=2)+"\n",encoding="utf-8")
    np.savez_compressed(args.output/"validation_top50.npz",rows=VAL,parent=capture["parent"],
                        names=np.asarray([key(c) for c in fixed_choices[1:]]),predictions=np.stack([capture[c] for c in fixed_choices[1:]]))
    print(json.dumps({"selected":winner,"promoted":bool(did_promote),"validation":{k:v["metrics"]["overall"] for k,v in validation.items()}}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.home()/"dz")
    parser.add_argument("--heads",type=Path)
    parser.add_argument("--expanded",type=Path,required=True)
    parser.add_argument("--pinned",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--reference",type=float,default=.22780176570554186)
    parser.add_argument("--threads",type=int,choices=(1,2),default=2)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--reuse",action="store_true")
    stages=parser.add_mutually_exclusive_group()
    stages.add_argument("--pack-only",action="store_true")
    stages.add_argument("--fit-only",action="store_true")
    stages.add_argument("--eval-only",action="store_true")
    args=parser.parse_args()
    if not args.heads and not (args.fit_only or args.pack_only):
        parser.error("The verified equal-bank parent heads are required for actual evaluation.")
    run(args)


if __name__=="__main__":
    main()
