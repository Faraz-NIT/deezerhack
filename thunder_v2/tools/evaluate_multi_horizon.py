"""Compare exact horizon retrieval and gated Top 50 fusion on ordered scenarios."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import xgboost as xgb

from evaluate_hierarchical_track_retrieval import AMOUNTS, DEFAULT, FIT_END, SELECT_END, rankings, train_fusion
from evaluate_popularity_subspace import Inputs, diagnostics
from evaluate_privileged_rank_distillation import paired_bootstrap, score_rows, validated_parent
from multi_horizon_retrieval import HEADS, METHODS, SCENARIOS, SOURCES, WIDTH, exact_targets
from replay_v3t3 import read_song_ids, valid_id, write_csv
from tail_ceiling import summarize


class HorizonInputs(Inputs):
    methods = METHODS

    def read(self, name):
        panel, result = super().read(name)
        active = np.flatnonzero(np.isin(panel["scenario"], SCENARIOS))
        if not np.array_equal(result["active_positions"], active):
            raise ValueError("Ordered scenario routing differs between exact retrieval and parent.")
        return panel, result


def safe_rank(data, panel, discovery, name, fusion, weights):
    previous = panel["final_ids"]
    result = rankings(data, panel, discovery, name, fusion, weights)
    untouched = ~np.isin(panel["scenario"], SCENARIOS)
    result[:, untouched] = previous[untouched]
    return result


def by_horizon(args, data, panel, source):
    used = source["active_positions"]
    visible, scenario, target = exact_targets(args.root, panel["rows"][used], data.size)
    arms = {name: source[f"{name}_ids"][used] for name in METHODS}
    for method in ("ordered", "shuffled"):
        for head in range(HEADS):
            label = f"{method}_head{head}"
            arms[label] = source[label+"_ids"]
    denom = np.zeros((6, HEADS), dtype=np.int64)
    count = {name: np.zeros((6, HEADS, 2), dtype=np.int64) for name in arms}
    for i, (truth, context, scene) in enumerate(zip(target, visible, scenario, strict=True)):
        denom[scene] += list(map(len, truth))
        for name, matrix in arms.items():
            ids = matrix[i]
            if ids.shape != (WIDTH,) or len(np.unique(ids)) != WIDTH or np.isin(ids, context).any() or ids.min() < 0 or ids.max() >= data.size:
                raise ValueError("An individual horizon head returned invalid metadata candidates.")
            for group, tracks in enumerate(truth):
                count[name][scene, group] += (np.isin(tracks, ids[:50]).sum(), np.isin(tracks, ids).sum())
    return {"horizons": ["next1–5", "next6–20", "after20"], "columns": ["top50", "top120"],
            "eligible_targets": denom.sum(0).tolist(), "eligible_targets_by_scenario": denom.tolist(),
            "retrieved_by_scenario": {name: value.tolist() for name,value in count.items()},
            "recall": {name: (value.sum(0)/denom.sum(0).clip(min=1)[:,None]).tolist() for name,value in count.items()}}


def paired(data, panel, discovery, fusion, amount):
    picks, raw = validated_parent(panel)
    ranks, score = {"parent": picks}, {"parent": raw}
    untouched = ~np.isin(panel["scenario"],SCENARIOS)
    for name in METHODS:
        output=safe_rank(data,panel,discovery,name,fusion,(amount,))[0]
        if not np.array_equal(output[untouched],picks[untouched]):
            raise ValueError("The untouched scenarios must replay the exact incumbent.")
        ranks[name]=output
        score[name]=score_rows(panel,output)
    return ranks,score


def compare(args,data):
    began=monotonic()
    args.output.mkdir(parents=True,exist_ok=False)
    dev, proposals=data.read("development")
    _, baseline=validated_parent(dev)
    fit=proposals["active_positions"][proposals["active_positions"]<FIT_END]
    fusion=train_fusion(args,data,dev,proposals,METHODS,fit_rows=fit)
    print(f"Shared ordered-scenario fusion fit in {monotonic()-began:.1f}s",flush=True)
    splits=(slice(FIT_END,SELECT_END),slice(SELECT_END,None))

    def metrics(value):
        return [summarize(value[cut],dev["scenario"][cut])["overall"] for cut in splits]

    anchor=metrics(baseline)
    sweep={}
    for name in METHODS:
        candidate=safe_rank(data,dev,proposals,name,fusion,AMOUNTS)
        sweep[name]={weight:metrics(score_rows(dev,picks)) for weight,picks in zip(AMOUNTS,candidate,strict=True)}
    arm,amount=max(((name,w) for name in METHODS for w in AMOUNTS),key=lambda p:(sweep[p[0]][p[1]][0]["score"],-p[1]))
    confirmed=bool(amount and sweep[arm][amount][1]["score"]>anchor[1]["score"])
    comparison=amount or DEFAULT
    print(f"Selection {arm}/{amount}, confirmation {confirmed}, fixed diagnostic {comparison}",flush=True)
    fixed, proposals=data.read("validation")
    output, raw=paired(data,fixed,proposals,fusion,comparison)
    results={name:summarize(value,fixed["scenario"]) for name,value in raw.items()}
    if abs(results["parent"]["overall"]["score"]-args.expected)>1e-12:
        raise ValueError("The frozen Top 50 parent changed.")
    promoted=bool(confirmed and results[arm]["overall"]["score"]>args.expected)
    report={"papers":SOURCES,"metadata_track_count":data.size,"parent":args.expected,"selected":[arm,amount],
            "confirmed":confirmed,"promoted":promoted,"matched_diagnostic_strength":comparison,"ordered_scenarios":SCENARIOS.tolist(),
            "fit_rows":[60000,62000],"ranker_ordered_fit_queries":len(fit),"selection_rows":[62000,63500],
            "confirmation_rows":[63500,65000],"validation_rows":[0,10000],"reserve_rows_diagnostic_only":[65000,70000],
            "calibration":sweep,"validation":results,"fixed_retrieval":diagnostics(data,fixed,proposals),
            "horizon_recall":by_horizon(args,data,fixed,proposals),
            "paired_bootstrap_95_ci":paired_bootstrap(raw,fixed["scenario"],tuple((n,"parent") for n in METHODS)+
                                                       (("ordered","all_future"),("ordered","shuffled"))),"seconds":monotonic()-began}
    if (args.reference/"reserve_65000_70000.npz").exists():
        held, lookup=data.read("reserve")
        _, values=paired(data,held,lookup,fusion,comparison)
        report["reserve"]={name:summarize(value,held["scenario"]) for name,value in values.items()}
    np.savez_compressed(args.output/"validation_top50.npz",rows=fixed["rows"],selected=output[arm if promoted else "parent"],**output)
    (args.output/"metrics.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v["overall"] for k,v in results.items()}),flush=True)


def export(args,data):
    path=args.output/"metrics.json"
    report=json.loads(path.read_text(encoding="utf-8"))
    if not report["promoted"] or report["metadata_track_count"]!=data.size:
        raise ValueError("Official export requires a qualified metadata-clean gain.")
    arm,amount=report["selected"]
    panel,discovery=data.read("test")
    validated_parent(panel)
    fusion=xgb.Booster(model_file=str(args.output/"fusion.ubj"),params={"nthread":args.threads})
    picks=safe_rank(data,panel,discovery,arm,fusion,(amount,))[0]
    score_rows(panel,picks)
    ids,index=np.unique(picks,return_inverse=True)
    if ids.min()<0 or ids.max()>=data.size:
        raise ValueError("The export contains an out-of-metadata candidate.")
    tracks=read_song_ids(pq.ParquetFile(args.root/"proc/track_ids.parquet"),ids)
    playlists=panel["playlist_ids"].tolist()
    if len(set(playlists))!=7000 or not all(map(valid_id,tracks)) or not all(map(valid_id,playlists)):
        raise ValueError("Test roster or track mapping is invalid.")
    report["submission_sha256"]=write_csv(args.submission,playlists,tracks,index.reshape(7000,50),())
    path.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(f"Verified 350,000 predictions, SHA-256 {report['submission_sha256']}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--proposals",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--expected",type=float,required=True)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--submission",type=Path)
    args=p.parse_args()
    data=HorizonInputs(args)
    if args.submission:
        export(args,data)
    else:
        compare(args,data)


if __name__=="__main__":
    main()
