"""Compare canonical and exact-recording graph signals on identical frozen heads."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq

from canonical_playlist_graph import RETRIEVAL, SOURCES
from entity_collaboration_ranker import DEV, VAL, Panel
from export_interest_union import load_near
from spectral_playlist_benchmark import benchmark, native_projection
from tail_ceiling import load, summarize


ARMS=(*SOURCES,"deep_native")
WEIGHTS=(0.,.01,.025,.05,.10)
BUDGET=100


def read(path,panel,limit):
    with np.load(path,allow_pickle=False) as data:
        result={key:data[key] for key in data.files}
    if (not np.array_equal(result["rows"],panel.raw["rows"]) or not np.array_equal(result["heads"],panel.frozen)
            or tuple(result["source_names"])!=SOURCES or np.any(result["ids"]>=limit)
            or not np.isfinite(result["projection"]).all()):
        raise ValueError("Canonical graph evidence must use the same frozen playlists and recording metadata.")
    projection=result["projection"]
    envelope=np.abs(projection).max(axis=2,keepdims=True)
    projection/=np.where(envelope>1e-8,envelope,1.)
    return result


def audit(panel,data,native,limit,versioned,selector):
    names=tuple(SOURCES[i] for i in RETRIEVAL)+("deep_native",)
    n=len(names)
    overlap=0
    matching_slots=0
    full_hits=np.zeros(n,dtype=np.int64)
    matched=np.zeros(n,dtype=np.int64)
    multi=np.zeros(n,dtype=np.int64)
    new_support_hits=np.zeros(n,dtype=np.int64)
    supports=data["support"]>0
    new=supports[:,1]&~supports[:,0]&selector
    multiseed=0
    for i in np.flatnonzero(selector):
        old,_=panel.head(i)
        sparse,_,_=panel.sparse(i)
        seeds=panel.seeds[i]
        multiseed+=bool(versioned[seeds].any())
        excluded=np.r_[old,sparse,seeds]
        sources=(*data["ids"][:,i],native[i])
        groups=[x[(x>=0)&(x<limit)&~np.isin(x,excluded)][:BUDGET] for x in sources]
        hidden=panel.hidden[i]
        recall=[int(np.isin(x,hidden).sum()) for x in groups]
        full_hits+=recall
        if new[i]:
            new_support_hits+=recall
        quantity=min(len(x) for x in groups)
        if quantity:
            overlap+=1
            matching_slots+=quantity
            for j,tracks in enumerate(groups):
                shortlist=tracks[:quantity]
                relevant=np.isin(shortlist,hidden)
                matched[j]+=relevant.sum()
                multi[j]+=(relevant&versioned[shortlist]).sum()
    def tagged(x):
        return dict(zip(names,x.tolist(),strict=True))
    return {"query_support_counts":[int(x) for x in supports[selector].sum(axis=0)],"new_group_supported_queries":int(new.sum()),
            "queries_with_multiversion_seed":multiseed,"native_and_group_matched_queries":overlap,"matched_slots_per_arm":matching_slots,
            "all_hidden_hits":tagged(full_hits),"matched_hidden_hits":tagged(matched),"matched_multiversion_hidden_hits":tagged(multi),
            "newly_supported_query_hits":tagged(new_support_hits)}


def key(case):
    return case if case=="parent" else f"{ARMS[case[0]]}_{case[1]:.3f}"


def run(args):
    began=monotonic()
    folds=(("development_70000_80000.npz",DEV),("validation.npz",VAL))
    panels=[Panel(args.heads/name,rows) for name,rows in folds]
    limit=pq.ParquetFile(args.root/"proc/track_text.parquet").metadata.num_rows
    signal=[read(args.graph/name,panel,limit) for (name,_),panel in zip(folds,panels,strict=True)]
    keys=load(args.root,"feat/track_song2.npy")
    family=np.bincount(keys[:limit],minlength=int(keys.max())+1)
    versioned=family[keys]>1
    with np.load(args.native,allow_pickle=False) as saved:
        index,native=saved["rows"],saved["ids"]
    matching={int(row):i for i,row in enumerate(index)}
    native_proposals=[native[[matching[int(r)] for r in rows]] for _,rows in folds]
    native_features=[native_projection(args.root,panel) for panel in panels]
    near=load_near(args.root)
    all_options=tuple((i,w) for i in range(len(ARMS)) for w in WEIGHTS)
    values,changes=benchmark(panels[0],signal[0],native_features[0],near,("parent",*all_options))
    half=len(DEV)//2
    sc=panels[0].raw["scenario"]
    dev={key(c):{phase:{"metrics":summarize(r[s],sc[s])["overall"],"changed":int(changes[c][s].sum())}
                 for phase,s in (("selection",slice(None,half)),("confirmation",slice(half,None)))} for c,r in values.items()}
    def choice(c):
        return dev[key(c)]["selection"]["metrics"]["score"],c=="parent",-(c[1] if c!="parent" else 0.)
    elected=tuple(max((c for c in all_options if c[0]==i),key=choice) for i in range(len(ARMS)))
    diagnostic=tuple(max((c for c in all_options if c[0]==i and c[1]>0),key=choice) for i in range(len(ARMS)))
    selected=max(("parent",*elected),key=choice)
    controls=() if selected=="parent" else tuple((i,selected[1]) for i in range(len(ARMS)) if i!=selected[0])
    contenders=tuple(dict.fromkeys(("parent",*elected,*diagnostic,*controls)))
    capture={c:np.empty((len(VAL),50),dtype=np.int32) for c in contenders}
    fixed,changes=benchmark(panels[1],signal[1],native_features[1],near,contenders,capture=capture)
    scenario=panels[1].raw["scenario"]
    strat=np.array([bool(versioned[x].any()) for x in panels[1].seeds])
    results={key(c):{"metrics":summarize(r,scenario),"changed":int(changes[c].sum()),
                     "stratum_mean_ndcg_recall":{"has_multiversion_seed":r[strat].mean(axis=0).tolist(),
                                                  "no_multiversion_seed":r[~strat].mean(axis=0).tolist()}} for c,r in fixed.items()}
    if abs(results["parent"]["metrics"]["overall"]["score"]-args.reference)>1e-10:
        raise ValueError("The canonical graph replay requires the declared equal-library parent score.")
    for predictions in capture.values():
        if (np.any((predictions<0)|(predictions>=limit)) or np.any(np.diff(np.sort(predictions,axis=1),axis=1)==0)
                or any(np.isin(rank,visible).any() for rank,visible in zip(predictions,panels[1].seeds,strict=True))):
            raise ValueError("The canonical approach must still submit exact eligible, unseen, distinct recording IDs.")
    tuned=key(selected)
    passes=(selected!="parent" and dev[tuned]["confirmation"]["metrics"]["score"]>dev["parent"]["confirmation"]["metrics"]["score"]
            and results[tuned]["metrics"]["overall"]["score"]>args.reference)
    diagnosis={"selection":audit(panels[0],signal[0],native_proposals[0],limit,versioned,np.arange(len(DEV))<half),
               "confirmation":audit(panels[0],signal[0],native_proposals[0],limit,versioned,np.arange(len(DEV))>=half),
               "validation":audit(panels[1],signal[1],native_proposals[1],limit,versioned,np.ones(len(VAL),dtype=bool))}
    recipe=json.loads((args.graph/"recipe.json").read_text(encoding="utf-8"))
    report={"joint_selected":tuned,"promoted":bool(passes),"independent_choices":[key(c) for c in elected],"diagnostic_nonzero":[key(c) for c in diagnostic],
            "matched_controls":[key(c) for c in controls],"graph":recipe,"novel_coverage":diagnosis,"development":dev,
            "validation":results,"seconds":monotonic()-began}
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"metrics.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    np.savez_compressed(args.output/"validation_top50.npz",rows=VAL,parent=capture["parent"],
                        names=np.asarray([key(c) for c in contenders[1:]]),predictions=np.stack([capture[c] for c in contenders[1:]]))
    print(json.dumps({"selected":tuned,"promoted":bool(passes),"fixed":{key:v["metrics"]["overall"] for key,v in results.items()},
                      "novel_coverage":diagnosis}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.home()/"dz")
    parser.add_argument("--heads",type=Path,required=True)
    parser.add_argument("--graph",type=Path,required=True)
    parser.add_argument("--native",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--reference",type=float,required=True)
    run(parser.parse_args())


if __name__=="__main__":
    main()
