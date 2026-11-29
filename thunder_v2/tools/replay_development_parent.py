"""Replay the deployed ensemble on OOF rows using the residual anchor used at inference."""

import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import xgboost as xgb

from bag_wider_interest import ranks, select_rows
from blend_union_models import Ensemble
from cache_interest_width_heads import RECIPE, collect, write_panel
from directional_sequence_control import read_panel, score
from gate_cross_attention import Evidence
from join_interest_features import Predictor
from materialize_cross_attention import materialize
from metadata_catalog_heads import metadata_size, restrict
from publish_bag_heads import replace_heads
from train_dart_interest import CatalogStore, load_arms
from train_union_scale import WideInterestStore
from transfer_cross_attention import Corrections


class IndexedRows:
    def __init__(self, rows, values):
        self.index={int(row):i for i,row in enumerate(rows)}
        self.values=values

    def __getitem__(self, row):
        return self.values[self.index[int(row)]]


def run(args):
    w=args.root/"experiment_parallel/research_next"
    dst=args.output
    dst.mkdir(parents=True,exist_ok=True)
    evaluate_fixed=args.fixed_probe
    start,end=(0,64) if evaluate_fixed else (65000,70000) if args.reserve else (60000,65000)
    rows=np.arange(start,end)
    panel_name="validation" if evaluate_fixed else "reserve_65000_70000" if args.reserve else "development_60000_65000"
    source=read_panel(w/"interest_width_heads"/(panel_name+".npz"))
    source=select_rows(source,start,end)
    neighbor=tuple(source[k] for k in ("near_ids","near_scores","near_confidence","near_exact"))
    def booster(path):
        return xgb.Booster(model_file=str(path),params={"nthread":2,"device":"cpu"})
    def read(path):
        return json.loads(path.read_text())
    if not evaluate_fixed:
        with np.load(args.anchors) as raw:
            if not np.array_equal(raw["rows"],rows):
                raise ValueError("Residual prior rows differ from the requested OOF rows")
            override=(IndexedRows(rows,raw["ids"]),IndexedRows(rows,raw["scores"]))
    def wire(store):
        if not evaluate_fixed:
            store.winning_ids,store.winning_scores=override
        return store
    recipe=read(args.root/RECIPE)
    ensemble=Ensemble(args.root,recipe["challenger"],2)
    wire(ensemble.base)
    wire(ensemble.alt)
    near=ensemble.near
    f=collect(ensemble,rows,neighbor,recipe["selected_weight"],original=True,labelled=True)
    def check(name):
        if evaluate_fixed:
            e=read_panel(w/name/"validation.npz")
            if not np.array_equal(f["final_ids"], e["final_ids"][rows]):
                raise ValueError(f"Reference reproduction failed for {name}")
        print(f"{name} completed",flush=True)
    check("interest_width_heads")
    cache=w/"cross_transfer/correction_cache"
    corr=Corrections(args.root,cache if evaluate_fixed else dst)
    if evaluate_fixed:
        with np.load(cache/"validation.npz") as values:
            old,changes=values["ids"][rows],values["correction"][rows]
    else:
        old,changes=corr.read(ensemble,rows,original=True,labelled=True,cache_key="residual_development")
    report=read(w/"cross_gate/run/metrics.json")
    materialize(f,old,changes,Evidence(args.root),booster(w/"cross_gate/run/gate.ubj"),report["selected"],near)
    check("attention_gate_heads")
    del ensemble,corr,old,changes
    gc.collect()
    torch.cuda.empty_cache()
    def step(store, models, chosen):
        heads=[]
        final=ranks(store,models,f,near,(chosen,),original=True,pre_near=heads)[0]
        replace_heads(f,heads,final)
    store=wire(WideInterestStore(args.root))
    bag=w/"bag_interest/results"
    choices=("bootstrap_31171","bootstrap_31172")
    step(store,{k:booster(bag/(k+".ubj")) for k in choices},tuple(read(bag/"metrics.json")["selected"]))
    check("bagged_interest_heads")
    plain=w/"joined_interest/batch4"
    selected=tuple(read(plain/"ensemble_metrics.json")["selected"])
    model=booster(plain/(selected[0]+".ubj"))
    step(store,{selected[0]:Predictor(model,model.num_features())},selected)
    limit=metadata_size(args.root)[0]
    restrict(f,limit,near)
    check("metadata_plain_interest_heads")
    del store
    store=wire(CatalogStore(args.root,limit))
    fit=w/"dart_interest/results"
    models,_=load_arms(SimpleNamespace(output=fit,threads=2,catalog_limit=limit))
    step(store,models,tuple(read(fit/"metrics.json")["selected"]))
    check("metadata_mart_interest_heads")
    write_panel(dst/(panel_name+".npz"),f,near)
    if not evaluate_fixed:
        incumbent=read_panel(w/"metadata_mart_interest_heads"/(panel_name+".npz"))
        comparison={}
        splits=(("reserve",np.ones(len(rows),bool)),) if args.reserve else (("selection",(rows>=62000)&(rows<63500)),("confirmation",rows>=63500))
        for name,mask in splits:
            comparison[name]={"historical":score(incumbent,incumbent["final_ids"],mask)["overall"],
                "residual_anchored":score(f,f["final_ids"],mask)["overall"]}
        (dst/"anchor_comparison.json").write_text(json.dumps(comparison,indent=2))
    print("Saved replay",dst,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--anchors",type=Path,default=Path("/dev/shm/deezer_residual_anchor_60000_65000.npz"))
    panel=p.add_mutually_exclusive_group()
    panel.add_argument("--fixed-probe",action="store_true")
    panel.add_argument("--reserve",action="store_true")
    run(p.parse_args())
