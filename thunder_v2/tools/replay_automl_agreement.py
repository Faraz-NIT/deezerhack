"""Reuse a selected retrieval feature model on a frozen parent with no fitting or search."""

import argparse
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from automl_feature_agreement import CAP, Features, correction, infer
from bag_wider_interest import select_rows
from cache_interest_width_heads import digest, update_manifest, write_panel
from directional_sequence_control import read_panel, score, export, validate_lists
from export_interest_union import load_near
from paired_playlist_score import evaluate
from publish_bag_heads import replace_heads


def rebase(panel,delta,weight,ranked):
    heads=[]
    for i,length in enumerate(panel["lengths"]):
        ids=panel["ids"][i,:length]
        values=panel["scores"][i,:length].copy()
        values[:CAP]+=weight*max(1e-5,values[0]-values[49])*delta[i]
        order=np.argsort(-values,kind="stable")
        heads.append((ids[order],values[order]))
    replace_heads(panel,heads,ranked)


def run(args):
    feature_spec=json.loads((args.fit/"development.json").read_text())
    group,depth,rounds,w=feature_spec["chosen"]
    if not feature_spec["confirmed"] or group=="shuffled":
        raise ValueError("No confirmed real-source model to transfer")
    key=(group,depth,rounds)
    path=args.fit/f"{group}_{depth}.ubj"
    model=xgb.Booster(model_file=str(path),params={"nthread":2,"device":"cpu"})
    lut=np.load(args.fit/"prior.npy")
    feature=Features(args.root)
    manifest=json.loads((args.panels/"manifest.json").read_text())
    if not manifest["complete"] or abs(manifest["validation_score"]-args.expected)>1e-12:
        raise ValueError("Different parent than declared")
    args.out.mkdir(exist_ok=False,parents=True)
    read=lambda n:read_panel(args.panels/(n+".npz"))
    def predict(f,part="holdout"):
        effects=infer(f,feature.render(f,part),lut,{(group,depth):model},{key})[key]
        ranks=correction(f,effects,w)
        validate_lists(f,ranks)
        return effects,ranks
    d=select_rows(read("development_60000_65000"),62000,65000)
    _,q=predict(d)
    m=d["rows"]<63500
    development={label:{"parent":score(d,d["final_ids"],mask)["overall"],"selected":score(d,q,mask)["overall"]}
                 for label,mask in (("selection",m),("confirmation",~m))}
    report=dict(parent=args.expected,choice=[group,depth,rounds,w],development=development,
                fit_model_sha256=digest(path),fit_prior_sha256=digest(args.fit/"prior.npy"),
                parent_manifest_sha256=digest(args.panels/"manifest.json"))
    fixed=read("validation")
    _,ranks=predict(fixed)
    report["paired"]=evaluate(fixed,ranks,900,5223)
    if abs(report["paired"]["parent"]["overall"]["score"]-args.expected)>1e-12:
        raise ValueError("Fixed validation parent failed replay")
    reserve=read("reserve_65000_70000")
    _,rr=predict(reserve)
    report["reserve"]={"parent":score(reserve,reserve["final_ids"])["overall"],"selected":score(reserve,rr)["overall"]}
    report["promoted"]=all(x["selected"]["score"]>x["parent"]["score"] for x in development.values()) and report["paired"]["score_difference"]>0
    np.savez_compressed(args.out/"fixed.npz",rows=fixed["rows"],parent=fixed["final_ids"],selected=ranks)
    update_manifest(args.out/"metrics.json",report)
    print(json.dumps({k:v for k,v in report.items() if k!="paired"}),flush=True)
    print("fixed",report["paired"]["challenger"]["overall"],flush=True)
    if report["promoted"]:
        test=read("test")
        _,pred=predict(test,"test")
        if pred.max()>=8249131:
            raise ValueError("Test contains an ineligible track")
        report["submission_sha256"]=export(args.root,args.out/"submission.csv",test,pred)
        update_manifest(args.out/"metrics.json",report)
    if args.successor and report["promoted"]:
        args.successor.mkdir(parents=True,exist_ok=False)
        parent_files=manifest["files"]
        entries={}
        near=load_near(args.root)
        for name,identity in parent_files.items():
            f=read_panel(args.panels/name)
            delta,ranked=predict(f,"test" if name=="test.npz" else "holdout")
            rebase(f,delta,w,ranked)
            if name=="test.npz":
                f["submission_sha256"]=np.asarray(report["submission_sha256"])
            dest=args.successor/name
            write_panel(dest,f,near)
            entry=dict(identity,sha256=digest(dest))
            if name=="test.npz":
                entry["submission_sha256"]=report["submission_sha256"]
            else:
                entry["score"]=score(f,ranked)["overall"]
            entries[name]=entry
        manifest.update(files=entries,parent_validation_score=args.expected,validation_score=report["paired"]["challenger"]["overall"]["score"],
                        submission_sha256=report["submission_sha256"],automl_configuration=report["choice"],
                        source_parent_manifest_sha256=report["parent_manifest_sha256"])
        update_manifest(args.successor/"manifest.json",manifest)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--fit",type=Path,required=True)
    p.add_argument("--panels",type=Path,required=True)
    p.add_argument("--expected",type=float,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--successor",type=Path)
    run(p.parse_args())
