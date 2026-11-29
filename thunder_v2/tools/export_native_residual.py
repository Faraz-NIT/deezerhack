"""Replay a frozen native-song residual and publish eligible playlist results."""

import argparse
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq

from entity_collaboration_ranker import Panel
from export_interest_union import load_near
from export_spectral_playlist import atomically, digest, prepare, validate
from graph_union_benchmark import score_top
from paired_playlist_score import evaluate
from scenario_union import write_submission
from spectral_playlist_benchmark import native_projection
from spectral_playlist_graph import PANELS
from tail_ceiling import load, summarize


TOWER_INPUTS=("nn/out_v2/item_emb.npy","nn/out_v2/item_bias.npy","nn/out_v2/q_holdout.npy","nn/out_v2/q_test.npy")
ALIGNED=(("selection",62_000,63_500),("confirmation",63_500,65_000))


def metrics(panel,ranked,mask=slice(None)):
    at=np.arange(len(ranked))[mask]
    scoring=np.asarray([score_top(panel.hidden[i],ranked[i])[0] for i in at])
    return summarize(scoring,panel.raw["scenario"][at])["overall"]


def reserve(args,path,amount,limit,near):
    parent=Panel(path,PANELS["reserve_65000_70000"])
    result=prepare(parent,None,near,0,amount,native_projection(args.root,parent))
    validate(parent,result,limit)
    return {"parent_file":str(path.resolve()),"parent_sha256":digest(path),"metrics":evaluate(parent.raw,result["final_ids"])}


def run(args):
    start=monotonic()
    study=json.loads(args.report.read_text(encoding="utf-8"))
    selected=study["selection"]
    if not study["promoted"] or not selected.startswith("deep_native_"):
        raise ValueError("The trial must have an independently selected and confirmed native residual.")
    amount=float(selected.rsplit("_",1)[1])
    expected=study["validation"][selected]["metrics"]["overall"]["score"]
    proc=args.root/"proc"
    limit=pq.ParquetFile(proc/"track_text.parquet").metadata.num_rows
    catalog=pq.ParquetFile(proc/"track_ids.parquet")
    near=load_near(args.root)
    if args.reserve_only:
        print(json.dumps(reserve(args,args.reserve_only,amount,limit,near)),flush=True)
        return
    args.output.mkdir(parents=True,exist_ok=False)
    results={}
    with np.load(args.report.with_name("validation_top50.npz"),allow_pickle=False) as expected_top:
        slot=expected_top["names"].tolist().index(selected)
        earlier,ranked=expected_top["parent"],expected_top["predictions"][slot]
    paired=None
    aligned={}
    for name,rows in PANELS.items():
        filename=f"{name}.npz"
        original=args.parent/filename
        official=name=="test"
        panel=Panel(original,rows,labelled=not official)
        before=panel.raw["final_ids"]
        exact=native_projection(args.root,panel,test=official)
        output=prepare(panel,None,near,0,amount,exact)
        validate(panel,output,limit)
        after=output["final_ids"]
        record={"parent_sha256":digest(original),"rows":[int(rows[0]),int(rows[-1])+1],
                "changed_playlists":int(np.any(before!=after,axis=1).sum()),"original_path":str(original.resolve())}
        if official:
            ids=output["playlist_ids"].tolist()
            if len(ids)!=7_000 or len(set(ids))!=7_000:
                raise ValueError("The official panel must contain 7,000 distinct playlist IDs.")
            store=SimpleNamespace(masks={k:output[k] for k in ("seed_ptr","seed_idx")})
            file=args.output/"submission.csv"
            checksum=write_submission(args.root,file,store,catalog,ids,after)
            output["submission_sha256"]=np.asarray(checksum)
            record.update({"submission_sha256":checksum,"submission_predictions":350000,"submission_bytes":file.stat().st_size})
        else:
            record["parent_metrics"]=metrics(panel,before)
            record["metrics"]=metrics(panel,after)
        if name=="validation":
            if not np.array_equal(earlier,before) or not np.array_equal(ranked,after) or abs(record["metrics"]["score"]-expected)>1e-12:
                raise ValueError("Round 13 successor does not reproduce the exact before-and-after 10,000 ranks.")
            paired=evaluate(panel.raw,after)
            atomically(args.output/"validation_before_after.npz",{"rows":rows,"before":before,"after":after})
        if name=="development_60000_65000":
            for part,lo,hi in ALIGNED:
                m=(rows>=lo)&(rows<hi)
                old=metrics(panel,before,m)
                new=metrics(panel,after,m)
                if (abs(new["score"]-study["development"][selected][part]["metrics"]["score"])>1e-12
                        or new["score"]<=old["score"]):
                    raise ValueError(f"The confirmed native setting changed on the aligned {part} split.")
                aligned[part]={"rows":[lo,hi],"before":old,"after":new,"delta":new["score"]-old["score"]}
        if name=="reserve_65000_70000":
            record["paired_diagnostic"]=evaluate(panel.raw,after)
        file=args.output/filename
        atomically(file,output)
        record.update({"sha256":digest(file),"bytes":file.stat().st_size,"score":record.get("metrics",{}).get("score")})
        residual=np.asarray([amount*max(float(values[0]-values[49]),1e-8)*row
                             for values,row in zip(panel.scores,exact,strict=True)])
        replay_path=args.output/f"{name}_native_evidence.npz"
        atomically(replay_path,{"rows":rows,"ids":panel.frozen,"lengths":panel.lengths,"parent_scores":panel.scores,
                               "native_score":exact,"applied_residual":residual,"successor_ids":output["ids"],
                               "successor_scores":output["scores"]})
        record["candidate_evidence"]={"file":replay_path.name,"sha256":digest(replay_path),"bytes":replay_path.stat().st_size}
        results[filename]=record
        print(filename,record.get("score"),record.get("submission_sha256",""),flush=True)
    sources={}
    for name in TOWER_INPUTS:
        array=load(args.root,name)
        path=args.root/name
        sources[name]={"shape":list(array.shape),"dtype":str(array.dtype),"bytes":path.stat().st_size,"sha256":digest(path)}
    upstream=(args.parent/"manifest.json").resolve()
    files=set(results)
    if files!={f"{k}.npz" for k in PANELS} or any(digest(args.output/name)!=results[name]["sha256"] for name in files):
        raise ValueError("Any incomplete or modified successor panel blocks publication.")
    checksum=results["test.npz"]["submission_sha256"]
    if digest(args.output/"submission.csv")!=checksum:
        raise ValueError("Official predictions changed before checkpoint completion.")
    reserve_name="reserve_65000_70000.npz"
    aligned_reserve={"parent_file":results[reserve_name]["original_path"],"parent_sha256":results[reserve_name]["parent_sha256"],
                     "metrics":results[reserve_name]["paired_diagnostic"]}
    historical=None
    if args.historical_reserve:
        historical_digest=digest(args.historical_reserve)
        if historical_digest==aligned_reserve["parent_sha256"]:
            historical={**aligned_reserve,"parent_file":str(args.historical_reserve.resolve()),"same_parent_bytes_as_aligned":True}
        else:
            historical=reserve(args,args.historical_reserve,amount,limit,near)
            historical["same_parent_bytes_as_aligned"]=False
    report={"complete":True,"selected":selected,"native_amount":amount,"validation_score":expected,"test_sha256":checksum,
            "metadata_count":limit,"catalog_limit":limit,"source_heads":str(args.parent.resolve()),"parent_manifest":str(upstream),
            "parent_manifest_sha256":digest(upstream),"study_sha256":digest(args.report),"files":results,"aligned_development":aligned,
            "fixed_paired":paired,"native_tower_inputs":sources,"aligned_reserve":aligned_reserve,"historical_reserve":historical,
            "method":{"score":"B+C float32 dot product plus item bias",
             "residual":"sqrt of shifted native values scaled to one, multiplied by 0.010 and the parent's score span from rank 1 to 50",
             "ranking":"stable dense resort followed by the parent near-vote replay without changing its weights"},
            "seconds":monotonic()-start}
    target=args.output/"manifest.pending"
    target.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    target.replace(args.output/"manifest.json")
    print(json.dumps({"selected":selected,"fixed":expected,"sha256":checksum,"aligned":aligned}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.home()/"dz")
    parser.add_argument("--parent",type=Path)
    parser.add_argument("--report",type=Path,required=True)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--reserve-only",type=Path)
    parser.add_argument("--historical-reserve",type=Path)
    args=parser.parse_args()
    if not args.reserve_only and (not args.parent or not args.output):
        parser.error("Publishing requires the exact parent and a new output location.")
    run(args)


if __name__=="__main__":
    main()
