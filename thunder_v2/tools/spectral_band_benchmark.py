"""Compare nested subspaces, broader catalog coverage, and learned spectral weights."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq

from entity_collaboration_ranker import DEV, VAL, Panel
from export_interest_union import load_near
from spectral_band_graph import SOURCES
from spectral_playlist_benchmark import benchmark, native_projection
from tail_ceiling import summarize


ARMS=(*SOURCES,"deep_native")
AMOUNTS=(0.,.01,.025,.05,.10)
BUDGET=100


def key(case):
    return case if case=="parent" else f"{ARMS[case[0]]}_{case[1]:.3f}"


def read(path,panel,limit):
    with np.load(path,allow_pickle=False) as result:
        data={name:result[name] for name in result.files}
    expected=(len(SOURCES),*panel.frozen.shape)
    if (not np.array_equal(data["rows"],panel.raw["rows"]) or not np.array_equal(data["heads"],panel.frozen)
            or tuple(data["source_names"])!=SOURCES or data["projection"].shape!=expected
            or np.any(data["ids"]>=limit) or np.any(data["wide_restricted_262k"]>=limit)
            or not np.isfinite(data["projection"]).all()):
        raise ValueError("A novel spectral candidate panel does not match the frozen ranking and metadata.")
    # The fitted band score is dimensionless, while ordinary projectors retain graph units.
    # Match each arm's maximum per-playlist correction before comparing blend amounts.
    maximum=np.abs(data["projection"]).max(axis=2,keepdims=True)
    data["projection"]/=np.where(maximum>1e-8,maximum,1.)
    return data


def oracle(panel,data,native,selector,limit):
    names=(*SOURCES,"wide_projection_restricted_262k","deep_native")
    dims=len(names)
    slots=np.zeros(dims,dtype=np.int64)
    full=np.zeros(dims,dtype=np.int64)
    matched=np.zeros(dims,dtype=np.int64)
    additional=np.zeros(dims,dtype=np.int64)
    only_wide=(data["support"][:,1]>0)&(data["support"][:,0]==0)&selector
    common=0
    common_budget=0
    for i in np.flatnonzero(selector):
        existing,_=panel.head(i)
        sparse,_,_=panel.sparse(i)
        blocked=np.r_[existing,sparse,panel.seeds[i]]
        targets=panel.hidden[i]
        arms=(*data["ids"][:,i],data["wide_restricted_262k"][i],native[i])
        proposals=[arm[(arm>=0)&(arm<limit)&~np.isin(arm,blocked)][:BUDGET] for arm in arms]
        count=[int(np.isin(item,targets).sum()) for item in proposals]
        slots += [len(p) for p in proposals]
        full += count
        if only_wide[i]:
            additional += count
        width=min(len(p) for p in proposals)
        if width:
            common+=1
            common_budget+=width
            matched += [int(np.isin(item[:width],targets).sum()) for item in proposals]
    def named(value):
        return dict(zip(names,value.tolist(),strict=True))
    return {"queries":int(selector.sum()),"any_narrow_seed":int(np.count_nonzero((data["support"][:,0]>0)&selector)),
            "new_wide_seed_queries":int(only_wide.sum()),"wide_only_hidden_track_matches":named(additional),
            "matched_queries":common,"matched_slots_per_arm":common_budget,"matched_hidden_hits":named(matched),
            "all_slots":named(slots),"all_hidden_hits":named(full)}


def run(args):
    start=monotonic()
    names=("development_70000_80000.npz","validation.npz")
    rows=(DEV,VAL)
    panels=[Panel(args.heads/name,row) for name,row in zip(names,rows,strict=True)]
    limit=pq.ParquetFile(args.root/"proc/track_text.parquet").metadata.num_rows
    graph=[read(args.graph/name,panel,limit) for name,panel in zip(names,panels,strict=True)]
    recipe=json.loads((args.graph/"recipe.json").read_text(encoding="utf-8"))
    with np.load(args.native,allow_pickle=False) as archive:
        all_rows,all_ids=archive["rows"],archive["ids"]
    lookup={int(row):i for i,row in enumerate(all_rows)}
    native_top=[all_ids[[lookup[int(r)] for r in row]] for row in rows]
    native_head=[native_projection(args.root,panel) for panel in panels]
    near=load_near(args.root)
    all_choices=tuple((arm,weight) for arm in range(len(ARMS)) for weight in AMOUNTS)
    results,activity=benchmark(panels[0],graph[0],native_head[0],near,("parent",*all_choices))
    scenario=panels[0].raw["scenario"]
    half=len(DEV)//2
    dev={key(choice):{name:{"metrics":summarize(values[s],scenario[s])["overall"],"changed":int(activity[choice][s].sum())}
                      for name,s in (("selection",slice(None,half)),("confirmation",slice(half,None)))}
         for choice,values in results.items()}
    def preference(case):
        return dev[key(case)]["selection"]["metrics"]["score"],case=="parent",-(case[1] if case!="parent" else 0.)
    independent=tuple(max((case for case in all_choices if case[0]==arm),key=preference) for arm in range(len(ARMS)))
    informed=tuple(max((case for case in all_choices if case[0]==arm and case[1]>0),key=preference) for arm in range(len(ARMS)))
    joint=max(("parent",*independent),key=preference)
    controls=() if joint=="parent" else tuple((arm,joint[1]) for arm in range(len(ARMS)) if arm!=joint[0])
    candidates=tuple(dict.fromkeys(("parent",*independent,*informed,*controls)))
    capture={choice:np.empty((len(VAL),50),dtype=np.int32) for choice in candidates}
    result,activity=benchmark(panels[1],graph[1],native_head[1],near,candidates,capture=capture)
    scenarios=panels[1].raw["scenario"]
    fixed={key(choice):{"metrics":summarize(values,scenarios),"changed":int(activity[choice].sum())} for choice,values in result.items()}
    if abs(fixed["parent"]["metrics"]["overall"]["score"]-args.reference)>1e-10:
        raise ValueError("The original spectral parent does not reproduce on fixed validation.")
    for ranks in capture.values():
        if (np.any((ranks<0)|(ranks>=limit)) or np.any(np.diff(np.sort(ranks,axis=1),axis=1)==0)
                or any(np.isin(predicted,seen).any() for predicted,seen in zip(ranks,panels[1].seeds,strict=True))):
            raise ValueError("A new spectral rank contains a visible, repeated, or ineligible item.")
    selected=key(joint)
    promoted=joint!="parent" and dev[selected]["confirmation"]["metrics"]["score"]>dev["parent"]["confirmation"]["metrics"]["score"] and fixed[selected]["metrics"]["overall"]["score"]>args.reference
    evidence={"selection":oracle(panels[0],graph[0],native_top[0],np.arange(len(DEV))<half,limit),
              "confirmation":oracle(panels[0],graph[0],native_top[0],np.arange(len(DEV))>=half,limit),
              "validation":oracle(panels[1],graph[1],native_top[1],np.ones(len(VAL),dtype=bool),limit)}
    output={"joint_selected":selected,"independent_choices":[key(c) for c in independent],"matched_controls":[key(c) for c in controls],
            "diagnostic_nonzero":[key(c) for c in informed],"development":dev,"validation":fixed,"training":recipe,
            "projection_calibration":"per-arm, per-playlist maximum absolute pre-transform correction",
            "novel_coverage":evidence,"promoted":bool(promoted),"seconds":monotonic()-start}
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"metrics.json").write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
    np.savez_compressed(args.output/"validation_top50.npz",rows=VAL,parent=capture["parent"],
                        names=np.asarray([key(c) for c in candidates[1:]]),predictions=np.stack([capture[c] for c in candidates[1:]]))
    print(json.dumps({"joint_selected":selected,"promoted":bool(promoted),"fixed":{k:v["metrics"]["overall"] for k,v in fixed.items()},
                      "novel_coverage":evidence}),flush=True)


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
