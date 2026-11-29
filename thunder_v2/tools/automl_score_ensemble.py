"""Select a four-source residual ensemble with stratified, nested development scoring."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from cache_interest_width_heads import write_panel
from directional_sequence_control import export, validate_lists
from entity_collaboration_ranker import Panel
from evaluate_playlist_skipgram import evidence
from export_interest_union import load_near
from fold_in_visible_seeds import QueryBank
from paired_playlist_score import evaluate
from spectral_playlist_benchmark import native_projection
from spectral_playlist_graph import PANELS
from tail_ceiling import DISCOUNT, IDEAL, WEIGHTS, summarize


SOURCES=("native","seed_ridge","skipgram_forward","skipgram_unordered")
REFERENCE=np.array([.010,0.,0.,0.])
BALANCED=np.array([.010,.006,.006,.006])
GRID=np.array(list(itertools.product((0.,.010,.025),(0.,.006,.020),(0.,.006,.020),(0.,.006,.020))))
STRATEGIES=("native","balanced","bootstrap","grid")
PROVENANCE={
    "search_rows":[60000,62000],
    "search_note":"The shared incumbent's historical attention gate fitted these playlists. Internal cross-validation compares ensemble selection rules conditional on that fitted incumbent.",
    "confirmation_rows":[[62000,63500],[63500,65000]],
    "reserve_rows":[65000,70000],
    "fixed_rows":[0,10000],
    "constituents":"The native and skip-gram song representations and seed-ridge calibration are fixed during ensemble search. The archived input towers and ensemble ancestors have been assessed previously.",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def save(path,data):
    part=path.with_suffix(".part.json")
    part.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    part.replace(path)


def section_score(values,scenarios,index):
    return summarize(values[index],scenarios[index])["overall"]


def stratified(values,scenario,idx):
    means=np.stack([values[:,idx[scenario[idx]==s]].mean(1) for s in range(6)])
    total=(means*WEIGHTS[:,None,None]).sum(0)
    return 2*total[:,0]*total[:,1]/np.maximum(total.sum(1),1.e-12)


def chooser(values,scenario,idx):
    best=GRID[np.argmax(stratified(values,scenario,idx))]
    rng=np.random.default_rng(55179)
    strata=[idx[scenario[idx]==k] for k in range(6)]
    if min(map(len,strata))<2:
        raise ValueError("Too few selection queries per scenario")
    chosen=[]
    for _ in range(64):
        draw=np.concatenate([rng.choice(s,len(s),replace=True) for s in strata])
        chosen.append(GRID[np.argmax(stratified(values,scenario,draw))])
    return {"native":REFERENCE,"balanced":BALANCED,"bootstrap":.75*np.mean(chosen,axis=0)+.25*REFERENCE,"grid":best}


class RankedPanel:
    def __init__(self,args,name,bank,near,mapping):
        self.name=name
        self.near=near
        official=name=="test"
        path=args.panels/(name+".npz")
        self.panel=Panel(path,PANELS[name],labelled=not official)
        f=self.frame=self.panel.raw
        sidecar=args.native/(name+"_native_evidence.npz")
        source=None
        if sidecar.is_file():
            with np.load(sidecar,allow_pickle=False) as exact:
                if (np.array_equal(exact["rows"],f["rows"]) and np.array_equal(exact["ids"],f["ids"])
                    and np.array_equal(exact["parent_scores"],f["scores"])):
                    source=exact["native_score"]
        if source is None:
            source=native_projection(args.root,self.panel,test=official)
        signals=[source,bank.evidence(f,official=official)["ridge"]]
        for arm in ("forward_window","playlist"):
            corr,_=evidence(f,args.models/(arm+".npz"),mapping,representation="input_cosine")
            signals.append(corr)
        self.signal=np.stack(signals)
        self.scale=np.maximum(f["scores"][:,0]-f["scores"][:,49],1e-8)
        # The native scorer uses a 1e-8 floor; the other sources use a 1e-5 floor.
        self.signal[1:]*=(np.maximum(self.scale,1e-5)/self.scale)[None,:,None].astype(np.float32)
        self.truth=[] if official else [np.append(np.unique(v),np.iinfo(np.int32).max) for v in self.panel.hidden]

    def ranks(self,weights,rows,*,retain=False):
        f=self.frame
        scores=f["scores"]
        ranked=np.empty((len(rows),50),np.int32)
        assigned=[] if retain else None
        active=np.flatnonzero(weights)
        if not len(active) and not retain:
            return f["final_ids"][rows]
        for j,i in enumerate(rows):
            n=f["lengths"][i]
            base=scores[i,:n]
            updated=base.copy()
            for k in active:
                updated+=(float(weights[k])*float(self.scale[i]))*self.signal[k,i,:n]
            order=np.argsort(-updated,kind="stable")
            ids=f["ids"][i,:n][order]
            updated=updated[order]
            if retain:
                assigned.append((ids,updated))
            amount=f["near_weights"][i]
            if amount:
                take=f["near_ids"][i]>=0
                ids=self.near.rank_candidates(ids,updated,f["near_ids"][i,take],f["near_scores"][i,take],[amount])[0]
            ranked[j]=ids[:50]
        return (ranked,assigned) if retain else ranked

    def outcomes(self,ranked,rows):
        values=np.empty((len(rows),2),float)
        for j,i in enumerate(rows):
            h=self.truth[i]
            n=len(h)-1
            hit=h[np.searchsorted(h,ranked[j])]==ranked[j]
            values[j]=[hit@DISCOUNT/IDEAL[min(50,n)],hit.sum()/n]
        return values

    def summary(self,ranks,rows):
        return summarize(self.outcomes(ranks,rows),self.frame["scenario"][rows])["overall"]

    def output(self,weights,path):
        f=self.frame
        rows=np.arange(len(f["rows"]))
        ranked,heads=self.ranks(weights,rows,retain=True)
        validate_lists(f,ranked)
        if np.any(ranked>=8249131):
            raise ValueError("Prediction outside metadata catalog")
        updated={k:v.copy() for k,v in f.items()}
        updated["final_ids"]=ranked
        for i,(ids,scores) in enumerate(heads):
            updated["ids"][i,:len(ids)]=ids
            updated["scores"][i,:len(ids)]=scores
        write_panel(path,updated,self.near)
        return ranked


def select(panel,out):
    rows=np.arange(2000)
    if not np.array_equal(panel.frame["rows"][rows],np.arange(60000,62000)):
        raise ValueError("Wrong selection slice")
    scenario=panel.frame["scenario"][rows]
    cube=np.stack([panel.outcomes(panel.ranks(w,rows),rows) for w in GRID])
    rng=np.random.default_rng(43713)
    folds=np.full(len(rows),-1,dtype=np.int32)
    for s in range(6):
        which=rng.permutation(rows[scenario==s])
        folds[which]=np.arange(len(which))%4
    cv={s:np.empty((len(rows),2)) for s in STRATEGIES}
    for fold in range(4):
        held=rows[folds==fold]
        recipes=chooser(cube,scenario,rows[folds!=fold])
        for k in STRATEGIES:
            cv[k][held]=panel.outcomes(panel.ranks(recipes[k],held),held)
    internal={k:summarize(v,scenario)["overall"] for k,v in cv.items()}
    method=max(STRATEGIES,key=lambda s:internal[s]["score"])
    recipes=chooser(cube,scenario,rows)
    result={"selected_method":method,"weights":recipes[method].tolist(),
            "weights_by_method":{k:v.tolist() for k,v in recipes.items()},"internal_cross_validation":internal,
            "selection_grid":[{"weights":w.tolist(),"in_sample":summarize(z,scenario)["overall"]} for w,z in zip(GRID,cube,strict=True)]}
    save(out/"selected_recipe.json",result)
    print("Locked selection",method,result["weights"],internal,flush=True)
    return recipes[method],result


def run(args):
    torch.set_num_threads(2)
    args.out.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((args.panels/"manifest.json").read_text())
    if abs(manifest["validation_score"]-.22780176570554186)>1.e-12 or not manifest["complete"]:
        raise ValueError("Parent must be the saved equal-library checkpoint")
    start=monotonic()
    bank=QueryBank(args)
    near=load_near(args.root)
    with np.load(args.models/"forward_window.npz") as z:
        vocab=z["vocab"]
    with np.load(args.models/"playlist.npz") as z:
        if not np.array_equal(z["vocab"],vocab):
            raise ValueError("Skip-gram vocabularies are not aligned")
    mapping=np.full(len(bank.item),-1,dtype=np.int32)
    mapping[vocab]=np.arange(len(vocab))
    def load_panel(name):
        frame=RankedPanel(args,name,bank,near,mapping)
        print("Prepared",name,len(frame.frame["rows"]),round(monotonic()-start,1),flush=True)
        return frame
    dev=load_panel("development_60000_65000")
    w,selection=select(dev,args.out)
    choices={"equal":np.zeros(4),"native":REFERENCE,"winner":w}
    report={"source_order":SOURCES,"selection":selection,"parent_score":manifest["validation_score"],
            "parent_manifest_sha256":digest(args.panels/"manifest.json"),"split_provenance":PROVENANCE,
            "within_family_fit":"All four signals are fixed before ensemble selection."}
    for label,rows in (("training",np.arange(2000)),("confirmation_a",np.arange(2000,3500)),("confirmation_b",np.arange(3500,5000))):
        report[label]={k:dev.summary(dev.ranks(v,rows),rows) for k,v in choices.items()}
    confirmed=all(report[h]["winner"]["score"]>max(report[h]["equal"]["score"],report[h]["native"]["score"]) for h in ("confirmation_a","confirmation_b"))
    report["confirmed"]=bool(confirmed)
    save(args.out/"metrics.json",report)
    print("Confirmation",confirmed,report["confirmation_a"],report["confirmation_b"],flush=True)
    del dev
    fixed=load_panel("validation")
    rows=np.arange(len(fixed.frame["rows"]))
    ranked={k:fixed.ranks(v,rows) for k,v in choices.items()}
    for a in ranked.values(): validate_lists(fixed.frame,a)
    report["fixed"]={k:fixed.summary(v,rows) for k,v in ranked.items()}
    if (abs(report["fixed"]["native"]["score"]-.2278138917706327)>1.e-12 or
        abs(report["fixed"]["equal"]["score"]-manifest["validation_score"])>1.e-12):
        raise ValueError(f"Reproduction failed: {report['fixed']}")
    np.savez_compressed(args.out/"validation_top50.npz",rows=fixed.frame["rows"],**ranked)
    baseline=dict(fixed.frame,final_ids=ranked["native"])
    report["paired_to_native"]=evaluate(baseline,ranked["winner"],600,14581)
    del fixed
    report["promoted"]=confirmed and report["fixed"]["winner"]["score"]>report["fixed"]["native"]["score"]
    save(args.out/"metrics.json",report)
    reserve=load_panel("reserve_65000_70000")
    rows=np.arange(len(reserve.frame["rows"]))
    report["reserve"]={k:reserve.summary(reserve.ranks(v,rows),rows) for k,v in choices.items()}
    report["reserve_panel"]=str((args.panels/"reserve_65000_70000.npz").resolve())
    save(args.out/"metrics.json",report)
    del reserve
    if report["promoted"]:
        dst=args.out/"panels"
        dst.mkdir()
        for name in PANELS:
            current=load_panel(name)
            path=dst/(name+".npz")
            result=current.output(w,path)
            meta=manifest["files"][path.name]
            meta["sha256"]=digest(path)
            if name=="test":
                report["submission_sha256"]=export(args.root,args.out/"submission.csv",current.frame,result)
                meta["submission_sha256"]=report["submission_sha256"]
            else:
                meta["score"]=current.summary(result,np.arange(len(result)))
            del current
        manifest.update(validation_score=report["fixed"]["winner"]["score"],submission_sha256=report["submission_sha256"],ensemble_weights=w.tolist())
        save(dst/"manifest.json",manifest)
    report["seconds"]=monotonic()-start
    save(args.out/"metrics.json",report)
    print("Finished",report["fixed"],report["reserve"],report["promoted"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--models",type=Path,default=Path("/dev/shm/deezer_skipgram_r12_cos96m"))
    p.add_argument("--panels",type=Path,default=Path("/dev/shm/deezer_equal_aligned_heads"))
    p.add_argument("--native",type=Path,default=Path("/dev/shm/deezer_native_sl001_round13_heads"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--limit",type=int,default=8249131)
    run(p.parse_args())
