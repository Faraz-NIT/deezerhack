"""Learn a bounded playlist-specific weight for the frozen native retrieval scorer."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np

from cache_interest_width_heads import digest, write_panel
from directional_sequence_control import export, read_panel, validate_lists
from export_interest_union import load_near
from paired_playlist_score import evaluate
from spectral_playlist_benchmark import shifted_head
from spectral_playlist_graph import PANELS
from tail_ceiling import DISCOUNT, IDEAL, WEIGHTS, summarize


AMOUNTS=np.array([0.,.005,.010,.020,.040,.080])
REFERENCE=2
NAMES=("seed_count","mean_log_seed_frequency","fraction_repeated_artist","native_top50_overlap",
       "native_score_gap_at_50","parent_score_gap_at_50","near_weight","native_dispersion_at_boundary")


def write(path,values):
    temp=path.with_suffix(".part.json")
    temp.write_text(json.dumps(values,indent=2)+"\n",encoding="utf-8")
    temp.replace(path)


class Frame:
    def __init__(self,args,name,near,frequency,artist):
        self.name=name
        self.near=near
        self.raw=f=read_panel(args.parent/(name+".npz"))
        idx=f["ids"]
        with np.load(args.native/(name+"_native_evidence.npz")) as z:
            if (not np.array_equal(z["rows"],f["rows"]) or not np.array_equal(z["ids"],idx)
                or not np.array_equal(z["parent_scores"],f["scores"])):
                raise ValueError("Native scorer cache differs from the equal-library parent")
            self.evidence=z["native_score"]
        if not np.array_equal(PANELS[name],f["rows"]):
            raise ValueError("Unexpected playlist order")
        self.rows=np.arange(len(f["rows"]))
        self.sc=f["scenario"]
        self.features=np.zeros((len(self.rows),len(NAMES)),float)
        self.hidden=[]
        for i,n in enumerate(f["lengths"]):
            seeds=f["seed_idx"][f["seed_ptr"][i]:f["seed_ptr"][i+1]]
            artists=artist[seeds]
            artists=artists[artists>=0]
            v=self.evidence[i,:n]
            base=f["scores"][i,:n]
            lo,hi=min(40,n-1),min(60,n-1)
            original_order=np.argsort(-v,kind="stable")[:50]
            self.features[i]=[len(seeds),np.log1p(frequency[seeds]).mean() if len(seeds) else 0.,
                1-len(np.unique(artists))/len(artists) if len(artists) else 0.,np.mean(original_order<50),
                np.mean(v[lo:50])-np.mean(v[50:hi]) if hi>50 else 0.,
                (base[lo]-base[hi])/max(base[0]-base[49],1e-8),f["near_weights"][i],np.std(v[lo:hi])]
            if name!="test":
                truths=f["hid_idx"][f["hid_ptr"][i]:f["hid_ptr"][i+1]]
                self.hidden.append(np.r_[np.unique(truths),np.iinfo(np.int32).max])
        if not np.isfinite(self.features).all():
            raise ValueError("Nonfinite query features")

    def rank(self,indices,*,capture=False):
        f=self.raw
        ranks=f["final_ids"].copy()
        output={k:v.copy() for k,v in f.items()} if capture else None
        for i,(w,n) in enumerate(zip(AMOUNTS[indices],f["lengths"],strict=True)):
            if not w or not self.evidence[i,:n].any():
                continue
            ids,values=shifted_head(f["ids"][i,:n],f["scores"][i,:n],self.evidence[i,:n],float(w))
            if capture:
                output["ids"][i,:n],output["scores"][i,:n]=ids,values
            strength=f["near_weights"][i]
            if strength:
                mask=f["near_ids"][i]>=0
                ids=self.near.rank_candidates(ids,values,f["near_ids"][i,mask],f["near_scores"][i,mask],[strength])[0]
            ranks[i]=ids[:50]
        if capture:
            output["final_ids"]=ranks
        return ranks,output

    def fit_curves(self):
        self.metrics=np.empty((len(self.rows),len(AMOUNTS),2),float)
        self.tops=np.empty((len(self.rows),len(AMOUNTS),50),np.int32)
        for k in range(len(AMOUNTS)):
            r,_=self.rank(np.full(len(self.rows),k,dtype=np.int8))
            self.tops[:,k]=r
            for i,h in enumerate(self.hidden):
                g=r[i]==h[np.searchsorted(h,r[i])]
                self.metrics[i,k]=(g@DISCOUNT/IDEAL[min(len(h)-1,50)],g.sum()/(len(h)-1))
        return self

    def current(self,choice,slice_=slice(None)):
        return summarize(self.metrics[self.rows,choice][slice_],self.sc[slice_])["overall"]


def design(row):
    n=len(row)
    sums=np.bincount(row,minlength=6)
    return WEIGHTS[row]*n/sums[row]


def prior(mu,n,shrink,anchor):
    return (n*mu+shrink*anchor)/(n+shrink)


def strongest(curve):
    # Prefer the existing setting when a subgroup has no measured response to the weights.
    best=curve.max()
    return int(REFERENCE if np.isclose(curve[REFERENCE],best,rtol=0,atol=1e-12) else np.argmax(curve))


def params(features,scenario,outcome,rows,tau,kind,gate=None):
    freq=design(scenario[rows])
    mean=np.average(outcome[rows],axis=0,weights=freq)
    cat=(scenario if kind=="scenario" else (features[:,gate["col"]]>gate["value"]).astype(int) if kind=="stump"
         else scenario*2+(features[:,gate["col"]]>gate["value"]).astype(int) if kind=="scenario_stump"
         else np.zeros(len(scenario),np.int8))
    total={"global":1,"scenario":6,"stump":2,"scenario_stump":12}[kind]
    choice=[]
    for k in range(total):
        sub=rows[cat[rows]==k]
        if len(sub):
            weighted=design(scenario[rows])[cat[rows]==k]
            mu=np.average(outcome[sub],axis=0,weights=weighted)
        else:
            mu=mean
        baseline=mean
        if kind=="scenario_stump":
            group=rows[scenario[rows]==k//2]
            baseline=prior(outcome[group].mean(0),len(group),tau,mean) if len(group) else mean
        choice.append(strongest(prior(mu,len(sub),tau,baseline)))
    return {"kind":kind,"gate":gate,"strength_indices":choice,"shrink_equivalent_queries":tau}


def apply(policy,features,scenario):
    kind=policy["kind"]
    gate=policy["gate"]
    nodes=np.zeros(len(features),np.int32)
    if kind in ("scenario","scenario_stump"): nodes=scenario.astype(np.int32)
    if gate is not None:
        branch=(features[:,gate["col"]]>gate["value"]).astype(int)
        nodes=2*nodes+branch if kind=="scenario_stump" else branch
    return np.asarray(policy["strength_indices"],np.int32)[nodes]


def policies(frame):
    n=frame.rows
    train,screen=n[::2],n[1::2]
    sc=frame.sc
    x=frame.features
    base=frame.current(np.full(len(n),REFERENCE))
    # Derivatives of the challenge harmonic mean at the incumbent, then exact metric on screening.
    denom=(base["ndcg"]+base["recall"])**2
    utility=(frame.metrics-frame.metrics[:,REFERENCE:REFERENCE+1])@np.array([2*base["recall"]**2/denom,2*base["ndcg"]**2/denom])
    rng=np.random.default_rng(764913)
    random=x.copy()
    for s in range(6):
        idx=n[sc==s]
        random[idx]=x[rng.permutation(idx)]
    store={"native_fixed":{"kind":"global","gate":None,"strength_indices":[REFERENCE]}}
    store["global_trained"]=params(x,sc,utility,n,0.,"global")
    for tau in (750,3000):
        store[f"scenario_{tau}"]=params(x,sc,utility,n,tau,"scenario")
    for kind,tau in (("stump",750),("scenario_stump",1500)):
        for variant,input_ in (("observed",x),("permuted",random)):
            candidates=[]
            for col,name in enumerate(NAMES):
                for value in np.unique(np.quantile(input_[train,col],[.25,.5,.75])):
                    mask=input_[train,col]>value
                    if min(mask.sum(),len(mask)-mask.sum())<500: continue
                    gate={"col":col,"feature":name,"value":float(value)}
                    candidate=params(input_,sc,utility,train,tau,kind,gate)
                    pred=apply(candidate,input_,sc)
                    quality=frame.current(pred,screen)["score"]
                    candidates.append((quality,gate))
            gate=max(candidates,key=lambda v:v[0])[1]
            store[kind+"_"+variant]=params(input_,sc,utility,n,tau,kind,gate)
    return store


def run(args):
    start=monotonic()
    args.out.mkdir(parents=True,exist_ok=False)
    near=load_near(args.root)
    artist=np.load(args.root/"proc/track_artist.npy",mmap_mode="r")
    with np.load(args.root/"feat/item_stats.npz") as z: freq=z["cnt"]
    def frame(name):
        f=Frame(args,name,near,freq,artist)
        if name!="test": f.fit_curves()
        print("Ready",name,round(monotonic()-start,2),flush=True)
        return f
    def compare(f,weights,rows):
        return {k:f.current(idx,rows) for k,idx in weights.items()}
    fit=frame("development_70000_80000")
    candidates=policies(fit)
    del fit
    dev=frame("development_60000_65000")
    options={k:apply(v,dev.features,dev.sc) for k,v in candidates.items()}
    first=(dev.raw["rows"]>=62000)&(dev.raw["rows"]<63500)
    second=dev.raw["rows"]>=63500
    sel=compare(dev,options,first)
    key=max((k for k in options if "permuted" not in k),key=lambda k:sel[k]["score"])
    check=compare(dev,options,second)
    fixed_name="native_fixed"
    related=key.replace("observed","permuted") if "observed" in key else None
    confirms=(key!=fixed_name and sel[key]["score"]>sel[fixed_name]["score"] and
              check[key]["score"]>check[fixed_name]["score"] and
              (related is None or (sel[key]["score"]>=sel[related]["score"] and check[key]["score"]>=check[related]["score"])))
    record={"name":"AutoML native score strength","parent_native_score":.2278138917706327,"amounts":AMOUNTS.tolist(),
            "features":NAMES,"fit_rows":[70000,80000],"selection_rows":[62000,63500],"confirmation_rows":[63500,65000],
            "training_note":"Fitting rows differ from both selection slices. Historical upstream models were tuned on some of these same playlists.",
            "policies":candidates,"locked":key,"selected_recipe":candidates[key],"selection":sel,"confirmation":check,"confirmed":bool(confirms),
            "dev_application_counts":np.bincount(options[key],minlength=len(AMOUNTS)).tolist()}
    write(args.out/"selection.json",record)
    print("Selected",key,"confirmed",bool(confirms),sel[key]["score"],check[key]["score"],flush=True)
    del dev
    for label,name in (("fixed","validation"),("reserve","reserve_65000_70000")):
        f=frame(name)
        test={k:apply(candidates[k],f.features,f.sc) for k in dict.fromkeys((fixed_name,key))}
        result=compare(f,test,slice(None))
        record[label]=result
        if label=="fixed":
            if abs(result[fixed_name]["score"]-record["parent_native_score"])>1.e-12:
                raise ValueError("Native control did not replay")
            r=f.tops[f.rows,test[key]]
            base=f.tops[f.rows,test[fixed_name]]
            validate_lists(f.raw,r)
            record["paired"]=evaluate(dict(f.raw,final_ids=base),r,600,98492)
            record["fixed_policy_counts"]=np.bincount(test[key],minlength=len(AMOUNTS)).tolist()
            np.savez_compressed(args.out/"validation_top50.npz",rows=f.raw["rows"],native=base,selected=r)
        del f
    record["promoted"]=bool(confirms and record["fixed"][key]["score"]>record["parent_native_score"])
    if record["promoted"]:
        directory=args.out/"panels"
        directory.mkdir()
        manifest=json.loads((args.parent/"manifest.json").read_text())
        for name in PANELS:
            f=Frame(args,name,near,freq,artist)
            r,output=f.rank(apply(candidates[key],f.features,f.sc),capture=True)
            validate_lists(f.raw,r)
            if np.any(r>=8249131): raise ValueError("Out-of-catalog prediction")
            file=directory/(name+".npz")
            meta=manifest["files"][file.name]
            if name=="test":
                record["submission_sha256"]=export(args.root,args.out/"submission.csv",f.raw,r)
                output["submission_sha256"]=np.asarray(record["submission_sha256"])
                meta["submission_sha256"]=record["submission_sha256"]
            else:
                metrics=[]
                for i,h in enumerate(f.hidden):
                    g=r[i]==h[np.searchsorted(h,r[i])]
                    metrics.append([g@DISCOUNT/IDEAL[min(len(h)-1,50)],g.sum()/(len(h)-1)])
                meta["score"]=summarize(np.asarray(metrics),f.sc)["overall"]
            write_panel(file,output,near)
            meta["sha256"]=digest(file)
            del f
        manifest.update(validation_score=record["fixed"][key]["score"],native_strength_policy=candidates[key],
                        submission_sha256=record["submission_sha256"])
        write(directory/"manifest.json",manifest)
    record["seconds"]=monotonic()-start
    record["reserve_panel"]=str((args.parent/"reserve_65000_70000.npz").resolve())
    write(args.out/"metrics.json",record)
    print("Finished",key,record["fixed"],record["reserve"],record["promoted"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--parent",type=Path,default=Path("/dev/shm/deezer_equal_aligned_heads"))
    p.add_argument("--native",type=Path,default=Path("/dev/shm/deezer_native_sl001_round13_heads"))
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
