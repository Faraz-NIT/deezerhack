"""Compare verified archived rankings and simulate rounded public scoreboards."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SCENARIO_COUNTS = np.array([702, 682, 710, 722, 3500, 684])
MIX = SCENARIO_COUNTS / SCENARIO_COUNTS.sum()
PUBLIC = np.array([.252, .179, .209])
NAMES = ("xenc", "cross", "equal", "joint")
SIZES = np.array([100, 350, 700, 1400, 3500, 7000])
DISCOUNT = 1 / np.log2(np.arange(2, 52))
IDEAL = np.r_[0, DISCOUNT.cumsum()]
PUBLIC_FILES = (
    "submission_val0.22492409_xenc3stack.csv",
    "submission_val0.22707998_cross_attention_wider.csv",
    "submission_val0.22780177_equal.csv",
    "submission_experimental_val0.22792757_joint_tower.csv",
)
FIXED_EXPECT = dict(xenc=.22492408842021955,cross=.22707997863043833,equal=.22780177,joint=.22792757)


def digest(path):
    with path.open("rb") as st:
        return hashlib.file_digest(st, "sha256").hexdigest()


def three(x):
    n, r = x[...,0], x[...,1]
    return np.concatenate((x,(2*n*r/np.maximum(n+r,1e-30))[...,None]),axis=-1)


def measurements(rows, ranks, h):
    ans=np.zeros((len(rows),ranks.shape[1],2))
    lengths=np.empty(len(rows),int)
    for i,r in enumerate(rows):
        truth=np.unique(h["hid_idx"][h["hid_ptr"][r]:h["hid_ptr"][r+1]])
        seeds=h["seed_idx"][h["seed_ptr"][r]:h["seed_ptr"][r+1]]
        lengths[i]=len(truth)
        if any(len(np.unique(v))!=50 or v.min()<0 for v in ranks[i]) or np.isin(ranks[i],seeds).any():
            raise ValueError(f"Invalid output for {r}")
        hits=np.isin(ranks[i],truth)
        ans[i,:,0]=hits@DISCOUNT/IDEAL[min(len(truth),50)]
        ans[i,:,1]=hits.sum(1)/len(truth)
    return ans,lengths


def read_panels(panel):
    row_ids={}
    ranks={}
    sources={}
    for name in NAMES:
        key="top50"
        if panel=="fixed" and name=="equal":
            path=ROOT/"RESEARCH_SCENARIO_EQUAL_TOP50.npz"
        elif panel=="fixed" and name=="joint":
            path=ROOT/"RESEARCH_RETRAINED_TOWERS_SLATE_TOP50.npz"
            key="joint"
        elif name=="joint" and panel in ("development","reserve"):
            path=HERE/("joint_release_"+panel+".npz")
        else:
            path=HERE/(name+"_"+panel+".npz")
        if path.exists():
            if name=="cross" and panel=="reserve":
                provenance_file=HERE/"cross_reserve_provenance.json"
                if not provenance_file.exists():
                    continue
                provenance=json.loads(provenance_file.read_text())
                if (provenance["output_sha256"]!=digest(path) or provenance["correction_candidate_rows_verified"]!=5000
                        or provenance["submission_sha256"]!="29733697faf7e5f8bfb3d3bec30a2e03d1f7ab54b52c9c2e765e1c8a7a702ed2"):
                    raise ValueError("Cross-attention reserve reproduction failed authentication")
            if name=="joint" and panel in ("development","reserve"):
                recipe=json.loads((ROOT/"checkpoints/retrained-towers-experiment/family-recipe.json").read_text())
                expected_file=recipe["files"][panel]["sha256"]
                if digest(path)!=expected_file:
                    print(f"Skipping unverified joint {panel}. Expected the original archive digest.",flush=True)
                    continue
            with np.load(path) as z:
                ids=z["rows"]
                arr=z[key]
            if len(np.unique(ids))!=len(ids):
                raise ValueError(f"Repeated row ids {panel}/{name}")
            row_ids[name]=ids
            ranks[name]=arr
            sources[name]=dict(path=str(path.relative_to(ROOT)),sha256=digest(path),
                ranking_array_sha256=hashlib.sha256(arr.astype("<i4").tobytes()).hexdigest(),
                source_rows=len(ids))
    if len(ranks)<2:
        return None
    rows=next(iter(row_ids.values()))
    for ids in row_ids.values():
        rows=np.intersect1d(rows,ids)
    for name,ids in row_ids.items():
        ordered=np.argsort(ids)
        pos=ordered[np.searchsorted(ids[ordered],rows)]
        assert np.array_equal(ids[pos],rows)
        ranks[name]=ranks[name][pos]
    return rows,list(ranks),np.stack(list(ranks.values()),axis=1),sources


def weighted_mean(values,scene,row_weight=None):
    if row_weight is None:
        row_weight=np.ones(len(scene))
    return sum(w*np.average(values[scene==s],axis=0,weights=row_weight[scene==s]) for s,w in enumerate(MIX))


def length_tilt(values,scene,lengths):
    # Fit one free scalar to the FIRST model's rounded public recall only.
    ls=np.log1p(lengths)
    def weight(t):
        return np.exp(t*(ls-ls.mean()))
    def outcome(t):
        return weighted_mean(values,scene,weight(t))[0,1]-.179
    if outcome(-4)*outcome(4)>0:
        return {"unreachable":True}
    t=brentq(outcome,-4,4)
    w=weight(t)
    joint_w=np.empty(len(w))
    for s,m in enumerate(MIX):
        ix=scene==s
        joint_w[ix]=m*w[ix]/w[ix].sum()
    return dict(exponent=t,per_model=three(weighted_mean(values,scene,w)).tolist(),
                effective_sample=float(1/(joint_w@joint_w)),mean_hidden_tracks=float(joint_w@lengths),
                original_mean_hidden_tracks=float(weighted_mean(lengths,scene)),
                note="One-parameter illustrative log hidden-length reweighting preserves scenario mix and fits only first-model public recall midpoint.")


def counts(n):
    raw=MIX*n
    c=np.floor(raw).astype(int)
    c[np.argsort(-(raw-c),kind="stable")[:n-c.sum()]]+=1
    return c


def simulate(values,scene,draws,mode):
    # Common random numbers ensure that each model sees exactly the same playlists.
    # Prefix samples at different sizes can be dependent; each marginal experiment is valid.
    rng=np.random.default_rng(30119 if mode=="stratified" else 30120)
    groups=[values[scene==s] for s in range(6)] if mode=="stratified" else [values]
    cuts=np.stack([counts(n) for n in SIZES],axis=1) if mode=="stratified" else SIZES[None,:]
    if mode=="random_mix":
        row_probability=MIX[scene]/np.bincount(scene,minlength=6)[scene]
    all_scores=[]
    for start in range(0,draws,32):
        b=min(32,draws-start)
        accum=np.zeros((b,len(SIZES),*values.shape[1:]))
        for i,group in enumerate(groups):
            if mode=="stratified":
                ix=rng.integers(len(group),size=(b,cuts[i,-1]))
            else:
                ix=rng.choice(len(group),size=(b,cuts[i,-1]),replace=True,p=row_probability)
            running=np.zeros((b,*values.shape[1:]))
            lo=0
            for j,hi in enumerate(cuts[i]):
                running += group[ix[:,lo:hi]].sum(1)
                accum[:,j]+=running
                lo=hi
        all_scores.append(accum/SIZES[None,:,None,None])
    return three(np.concatenate(all_scores))


def baselines(draws):
    # Rebase differences to a common unknown public difficulty. Uniform phase inside
    # the displayed first-model N/R bins is a sensitivity assumption, not a posterior.
    rng=np.random.default_rng(82351)
    y=[]
    while sum(map(len,y))<draws:
        values=PUBLIC[:2]+rng.uniform(-.0005,.0005,size=(draws,2))
        y.append(values[np.abs(three(values)[:,2]-PUBLIC[2])<.0005])
    return np.vstack(y)[:draws]


def summarize(s,first):
    bins=np.floor(s*1000+.5).astype(int)
    centered=three(s[:,:,:2]-s[:,:1,:2]+first[:,None,:])
    cbin=np.floor(centered*1000+.5).astype(int)
    public=(PUBLIC*1000).astype(int)
    same=np.all(bins==bins[:,:1],axis=1)
    diff=s[:,-1,2]-s[:,0,2]
    latest=s[:,-1,2]-s[:,-2,2]
    return dict(same_rounded_harmonic=float(same[:,2].mean()),
                same_rounded_all_three=float(same.all(1).mean()),
                last_two_same_rounded_harmonic=float((bins[:,-1,2]==bins[:,-2,2]).mean()),
                absolute_match_all_public_triplets=float((bins==public).all((1,2)).mean()),
                first_at_or_below_public_recall_upper=float((s[:,0,1]<.1795).mean()),
                first_at_or_below_public_harmonic_upper=float((s[:,0,2]<.2095).mean()),
                shared_offset_all_public_triplets=float((cbin==public).all((1,2)).mean()),
                delta_first_to_last_p025_p50_p975=np.quantile(diff,[.025,.5,.975]).tolist(),
                delta_penultimate_to_last_p025_p50_p975=np.quantile(latest,[.025,.5,.975]).tolist(),
                last_beats_first=float((diff>0).mean()),last_beats_previous=float((latest>0).mean()))


def run(draws,panels=None):
    with np.load(ROOT/"dz/proc/holdout.npz") as z:
        h={k:z[k] for k in ("hid_ptr","hid_idx","seed_ptr","seed_idx","scenario")}
    official=json.loads((ROOT/"recsys25/consensus/historical_csv_overlap.json").read_text())["files"]
    hashes={}
    for f in PUBLIC_FILES:
        hashes[f]=digest(ROOT.parent/"submissions_v2"/f)
        assert hashes[f]==official[f]["sha256"]
    result={"csv_hashes":hashes,"draws":draws,"monte_carlo_95_upper_if_zero":1-.05**(1/draws),
            "max_monte_carlo_standard_error":.5/np.sqrt(draws),"metrics_order":["ndcg","recall","harmonic"],
            "public":[.252,.179,.209],"sizes":SIZES.tolist(),"panels":{}}
    selected=panels or ("fixed","confirmation","development","reserve")
    if panels:
        old=json.loads((HERE/"metrics.json").read_text())
        if old["draws"]!=draws or old["csv_hashes"]!=hashes:
            raise ValueError("Previous simulation used incompatible inputs or draw count")
        result["panels"]=old["panels"]
    for panel in selected:
        loaded=read_panels(panel)
        if loaded is None:
            continue
        rows,names,ranks,sources=loaded
        values,lengths=measurements(rows,ranks,h)
        scene=h["scenario"][rows]
        mean=three(weighted_mean(values,scene))
        if panel=="fixed":
            for name,score in zip(names,mean[:,2]):
                # Released precision varies by model. Reject unidentified arrays.
                if not np.isclose(score,FIXED_EXPECT[name],atol=5.1e-9,rtol=0):
                    raise ValueError(f"{name} weighted harmonic {score} mismatches published {FIXED_EXPECT[name]}")
        if panel=="reserve":
            expected={"equal":.22508029424122372,"joint":.22507745003263813}
            for name,score in zip(names,mean[:,2]):
                if name in expected and abs(score-expected[name])>1e-12:
                    raise ValueError(f"{name} aligned reserve score {score} differs from source run")
        entry=dict(rows=len(rows),range=[int(rows.min()),int(rows.max()+1)],models=names,sources=sources,
                   weighted=mean.tolist(),plain=three(values.mean(0)).tolist(),
                   historical_predictions_outside_current_metadata_limit=(ranks>=8249131).sum(axis=(0,2)).tolist())
        result["panels"][panel]=entry
        if panel=="development":
            entry["by_window"]={}
            for lo,hi in ((60000,62000),(62000,63500),(63500,65000)):
                mask=(rows>=lo)&(rows<hi)
                if len(np.unique(scene[mask]))==6:
                    entry["by_window"][str(lo)+"_"+str(hi)]=three(weighted_mean(values[mask],scene[mask])).tolist()
        if panel in ("fixed","reserve"):
            if panel=="fixed":
                entry["hidden_length_sensitivity"]=length_tilt(values,scene,lengths)
            entry["models_compared_in_order"]=names
            for mode in ("stratified","random_mix"):
                sample=simulate(values,scene,draws,mode)
                entry[mode]={str(n):summarize(sample[:,i],baselines(draws)) for i,n in enumerate(SIZES)}
                print(panel,mode,names,[(k,round(v["same_rounded_harmonic"],4),round(v["shared_offset_all_public_triplets"],4)) for k,v in entry[mode].items()],flush=True)
        (HERE/"metrics.json").write_text(json.dumps(result,indent=2))
    if "fixed" not in result["panels"]:
        raise ValueError("Missing common fixed panel")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--draws",type=int,default=12000)
    p.add_argument("--panels",nargs="+",choices=("fixed","confirmation","development","reserve"))
    args=p.parse_args()
    run(args.draws,args.panels)
