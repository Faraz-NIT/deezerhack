"""Compare Poisson seed posteriors against the fixed native recommender and matched controls."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq

from entity_collaboration_ranker import FIT, VAL, Panel
from export_interest_union import load_near
from paired_playlist_score import evaluate
from poisson_playlist_graph import PANELS, SOURCES
from spectral_playlist_benchmark import benchmark, native_projection
from tail_ceiling import summarize


ARMS=(*SOURCES,"deep_native")
GRID=(0.,.01,.025,.05,.10)
SLICES=(("selection",slice(2000,3500)),("confirmation",slice(3500,5000)))
NOVEL=100


def read(path,panel,limit):
    with np.load(path,allow_pickle=False) as cache:
        out={key:cache[key] for key in cache.files}
    if (not np.array_equal(out["rows"],panel.raw["rows"]) or not np.array_equal(out["heads"],panel.frozen)
            or tuple(out["sources"])!=SOURCES or not np.isfinite(out["projection"]).all() or np.any(out["ids"]>=limit)):
        raise ValueError("A Poisson evidence panel uses another native parent or metadata catalog.")
    projection=out["projection"]
    amplitude=np.abs(projection).max(axis=2,keepdims=True)
    projection/=np.where(amplitude>1e-8,amplitude,1.)
    return out


def case_name(case):
    return case if case=="parent" else f"{ARMS[case[0]]}_{case[1]:.3f}"


def evidence(panel,data,native,mask,limit):
    names=SOURCES if native is None else ARMS
    hit=np.zeros(len(names),dtype=np.int64)
    total=np.zeros_like(hit)
    slots=np.zeros_like(hit)
    count=0
    matches=0
    for i in np.flatnonzero(mask):
        old,_=panel.head(i)
        sparse,_,_=panel.sparse(i)
        forbidden=np.r_[old,sparse,panel.seeds[i]]
        proposals=tuple(data["ids"][:,i])
        if native is not None:
            proposals=(*proposals,native[i])
        available=[row[(row>=0)&(row<limit)&~np.isin(row,forbidden)][:NOVEL] for row in proposals]
        truth=panel.hidden[i]
        total+=[np.isin(row,truth).sum() for row in available]
        slots+=[len(row) for row in available]
        same=min(len(row) for row in available)
        if same:
            count+=same
            matches+=1
            hit+=[np.isin(row[:same],truth).sum() for row in available]
    likelihood=data["log_prob"][:,mask].sum(axis=1)
    def named(value):
        return dict(zip(names,value.tolist(),strict=True))
    return {"observed_vocabulary_coverage":int(np.count_nonzero(data["support"][mask]>0)),"queries":int(mask.sum()),
            "matched_novel_queries":matches,"matched_novel_slots":count,"same_budget_hidden_hits":named(hit),
            "all_novel_hidden_hits":named(total),"all_novel_slots":named(slots),
            "heldout_negative_log_prob_per_hidden_track":{k:float(likelihood[i,0]/max(likelihood[i,1],1))
                       for i,k in enumerate(("poisson_rate","permuted_rate","popularity"))},
            "heldout_likelihood_targets":int(likelihood[0,1])}


def valid(panel,ranks,limit):
    for tracks in ranks.values():
        if (np.any((tracks<0)|(tracks>=limit)) or np.any(np.diff(np.sort(tracks,axis=1),axis=1)==0)
                or any(np.isin(row,seen).any() for row,seen in zip(tracks,panel.seeds,strict=True))):
            raise ValueError("A result includes a repeated, visible or ineligible recording.")


def run(args):
    start=monotonic()
    ids=("development_60000_65000","validation","reserve_65000_70000")
    paths=(args.heads/f"{ids[0]}.npz",args.heads/f"{ids[1]}.npz",args.reserve)
    panels=[Panel(path,PANELS[name]) for path,name in zip(paths,ids,strict=True)]
    limit=pq.ParquetFile(args.root/"proc/track_text.parquet").metadata.num_rows
    arrays=[read(args.graph/f"{name}.npz",panel,limit) for name,panel in zip(ids,panels,strict=True)]
    frozen={}
    for path in args.native:
        with np.load(path,allow_pickle=False) as rows:
            frozen.update(zip(rows["rows"].tolist(),rows["ids"],strict=True))
    native=[np.stack([frozen[int(x)] for x in rows]) for rows in (FIT,VAL)]
    del frozen
    native_score=[native_projection(args.root,panel) for panel in panels]
    near=load_near(args.root)
    options=tuple((i,w) for i in range(len(ARMS)) for w in GRID)
    obs,activity=benchmark(panels[0],arrays[0],native_score[0],near,("parent",*options))
    sc=panels[0].raw["scenario"]
    dev={case_name(c):{label:{"metrics":summarize(scores[region],sc[region])["overall"],"changed":int(activity[c][region].sum())}
                       for label,region in SLICES} for c,scores in obs.items()}
    def lookup(case):
        return dev[case_name(case)]["selection"]["metrics"]["score"],case=="parent",-(case[1] if case!="parent" else 0.)
    chosen=tuple(max((case for case in options if case[0]==arm),key=lookup) for arm in range(len(ARMS)))
    diagnostic=tuple(max((case for case in options if case[0]==arm and case[1]>0),key=lookup) for arm in range(len(ARMS)))
    winner=max(("parent",*chosen),key=lookup)
    poisson=max(chosen[:2],key=lookup)
    controls=tuple((arm,poisson[1]) for arm in range(2,len(ARMS)))
    evaluated=tuple(dict.fromkeys(("parent",*chosen,*diagnostic,*controls)))
    all_fixed={}
    ranks_by_panel=[]
    for label,panel,signals,raw in zip(("validation","corrected_reserve"),panels[1:],arrays[1:],native_score[1:],strict=True):
        ranks={choice:np.empty((len(panel.frozen),50),dtype=np.int32) for choice in evaluated}
        obs,activity=benchmark(panel,signals,raw,near,evaluated,capture=ranks)
        valid(panel,ranks,limit)
        all_fixed[label]={case_name(case):{"metrics":summarize(scores,panel.raw["scenario"]),"changed":int(activity[case].sum())}
                          for case,scores in obs.items()}
        ranks_by_panel.append(ranks)
    fixed=all_fixed["validation"]
    if abs(fixed["parent"]["metrics"]["overall"]["score"]-args.reference)>1e-10:
        raise ValueError("The saved native champion did not reproduce on the exact 10,000 playlists.")
    name=case_name(winner)
    passes=(winner!="parent" and dev[name]["confirmation"]["metrics"]["score"]>dev["parent"]["confirmation"]["metrics"]["score"]
            and fixed[name]["metrics"]["overall"]["score"]>args.reference)
    mask=np.arange(len(FIT))
    section={label:evidence(panels[0],arrays[0],native[0],np.isin(mask,mask[region]),limit) for label,region in SLICES}
    section["validation"]=evidence(panels[1],arrays[1],native[1],np.ones(len(VAL),dtype=bool),limit)
    section["corrected_reserve"]=evidence(panels[2],arrays[2],None,np.ones(len(panels[2].frozen),dtype=bool),limit)
    paired={case_name(c):evaluate(panels[1].raw,ranks_by_panel[0][c]) for c in evaluated[1:] if c[1]>0}
    reserve_check=evaluate(panels[2].raw,ranks_by_panel[1][winner])
    out={"selected":name,"poisson_selected":case_name(poisson),"promoted":bool(passes),"independent_choices":[case_name(c) for c in chosen],
         "matched_controls":[case_name(c) for c in controls],"diagnostic_nonzero":[case_name(c) for c in diagnostic],
         "development":dev,"selection_rows":[62_000,63_500],"confirmation_rows":[63_500,65_000],**all_fixed,
         "fixed_paired":paired,"selected_corrected_reserve_paired":reserve_check,"coverage":section,
         "training":json.loads((args.graph/"recipe.json").read_text(encoding="utf-8")),"seconds":monotonic()-start}
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"metrics.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    for label,panel,ranks in zip(("validation","reserve"),panels[1:],ranks_by_panel,strict=True):
        np.savez_compressed(args.output/f"{label}_top50.npz",rows=panel.raw["rows"],parent=ranks["parent"],
                            names=np.asarray([case_name(c) for c in evaluated[1:]]),predictions=np.stack([ranks[c] for c in evaluated[1:]]))
    print(json.dumps({"selected":name,"promoted":passes,"fixed":{k:v["metrics"]["overall"] for k,v in fixed.items()},
                      "coverage":section}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.home()/"dz")
    for name in ("heads","reserve","graph","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--native",type=Path,nargs="+",required=True)
    parser.add_argument("--reference",type=float,default=.2278138917706327)
    run(parser.parse_args())


if __name__=="__main__":
    main()
