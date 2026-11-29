"""Measure real outsider admissions at a fixed candidate budget and replay the parent."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import xgboost as xgb

from evaluate_privileged_rank_distillation import paired_bootstrap, panel_at, score_rows, validated_parent
from near_duplicate_retrieval import rank_candidates
from outsider_attention_reranker import ARMS, OUTSIDERS, PANELS, SOURCES
from replay_v3t3 import read_song_ids, valid_id, write_csv
from tail_ceiling import load, summarize


STRENGTHS=(0., .08, .16, .28, .40, .60, .80)
FIT_END, SELECT_END=2000,3500


class Inputs:
    def __init__(self,args):
        self.parent,self.proposals=args.reference,args.proposals
        self.size=pq.ParquetFile(args.root/"proc/track_text.parquet").metadata.num_rows
        self.artist,self.album=(load(args.root,f"proc/track_{name}.npy") for name in ("artist","album"))
        with load(args.root,"feat/item_stats.npz") as a:
            counts=a["cnt"][:self.size]
        self.count=counts

    def read(self,name):
        rows, key=PANELS[name] if name in PANELS else (np.arange(7000),"test")
        panel=panel_at(self.parent/f"{key}.npz",rows)
        with np.load(self.proposals/f"{name}.npz",allow_pickle=False) as a:
            source={key:a[key] for key in a.files}
        if not np.array_equal(source["rows"],rows) or int(source["eligible_catalog"])!=self.size:
            raise ValueError("Exact candidate identities or metadata catalog differ.")
        expected=(*panel["ids"].shape[:1],panel["ids"].shape[1]+OUTSIDERS)
        if source["ids"].shape!=expected or any(source[name].shape!=expected for name in ARMS):
            raise ValueError("Reranking scores and incumbent candidates do not share the same shape.")
        for i,n in enumerate(panel["lengths"]):
            seed=panel["seed_idx"][panel["seed_ptr"][i]:panel["seed_ptr"][i+1]]
            ids=source["ids"][i,:n+OUTSIDERS]
            if (ids.min()<0 or ids.max()>=self.size or len(np.unique(ids))!=n+OUTSIDERS or np.isin(ids,seed).any()
                    or np.isin(ids[n:],panel["near_ids"][i]).any() or not np.array_equal(ids[:n],panel["ids"][i,:n])):
                raise ValueError(f"Candidate alignment or the equal-width outsider budget failed on row {rows[i]}.")
        return panel,source


def frame(data,panel,source,row,arm):
    n=panel["lengths"][row]
    ids=source["ids"][row,:n+OUTSIDERS]
    incumbent=panel["scores"][row,:n]
    unit=max(incumbent[0]-incumbent[49],1e-4)
    prior=np.full(len(ids),incumbent[min(n-1,69)],dtype=np.float64)
    prior[:n]=incumbent
    native=source["base"][row,:len(ids)]
    residual=source[arm][row,:len(ids)]
    score=source["base"][row,:len(ids)]+residual
    feature=np.empty((len(ids),14),dtype=np.float32)
    feature[:,0]=(prior-incumbent[49])/unit
    feature[:,1]=np.r_[np.log1p(np.arange(n)),np.full(OUTSIDERS,np.nan)]
    feature[:,2]=native
    feature[:,3]=residual
    feature[:,4]=score-np.median(score[:50])
    feature[:,5]=np.log1p(data.count[ids])
    feature[:,6]=panel["scenario"][row]
    feature[:,7]=np.arange(len(ids))>=n
    feature[:,8]=panel["near_weights"][row]
    feature[:,9]=np.isin(ids,panel["final_ids"][row])
    lo,hi=panel["seed_ptr"][row:row+2]
    seen=panel["seed_idx"][lo:hi]
    for start,names in ((10,data.artist),(12,data.album)):
        resolved=names[seen]
        count=((names[ids,None]==resolved[None,:])&(resolved[None,:]>=0)).sum(1)
        feature[:,start]=count>0
        feature[:,start+1]=count
    return ids,prior,unit,feature


def calibrator(args,data,panel,source):
    arrays,truth,groups=[],[],[]
    for i in range(FIT_END):
        lo,hi=panel["hid_ptr"][i:i+2]
        hidden=panel["hid_idx"][lo:hi]
        for arm in ARMS:
            ids,_,_,features=frame(data,panel,source,i,arm)
            arrays.append(features)
            truth.append(np.isin(ids,hidden))
            groups.append(len(ids))
    dmatrix=xgb.QuantileDMatrix(np.concatenate(arrays),label=np.concatenate(truth),group=np.asarray(groups),max_bin=64,nthread=args.threads)
    params={"objective":"rank:ndcg","tree_method":"hist","eta":.08,"max_depth":4,"min_child_weight":75,
            "max_bin":64,"reg_lambda":8,"nthread":args.threads,"lambdarank_pair_method":"topk","lambdarank_num_pair_per_sample":25}
    ranker=xgb.train(params,dmatrix,num_boost_round=40)
    ranker.save_model(args.output/"admission_calibration.ubj")
    return ranker


def rankings(data,panel,source,arm,model,levels,start=0):
    result=np.repeat(panel["final_ids"][None],len(levels),axis=0)
    for first in range(start,len(panel["rows"]),256):
        batch=range(first,min(first+256,len(panel["rows"])))
        packed=[frame(data,panel,source,i,arm) for i in batch]
        values=model.inplace_predict(np.concatenate([row[3] for row in packed]))
        cursor=0
        for row,(ids,prior,scale,_) in zip(batch,packed,strict=True):
            score=values[cursor:cursor+len(ids)]
            cursor+=len(ids)
            width=max(np.diff(np.percentile(score,[10,90]))[0],.10)
            change=((score-np.median(score[:50]))/width).clip(-2.5,2.5)
            for j,amount in enumerate(levels):
                if not amount:
                    continue
                adjusted=prior+amount*scale*change
                order=np.argsort(-adjusted,kind="stable")
                track,value=ids[order],adjusted[order]
                weight=panel["near_weights"][row]
                if weight:
                    present=panel["near_ids"][row]>=0
                    track=rank_candidates(track,value,panel["near_ids"][row,present],panel["near_scores"][row,present],[weight])[0]
                result[j,row]=track[:50]
    return result


def correct_admissions(data,panel,source,ranks):
    counts=np.zeros((6,7),dtype=np.int64)
    for i,after in enumerate(ranks):
        n=panel["lengths"][i]
        lo,hi=panel["hid_ptr"][i:i+2]
        hidden=panel["hid_idx"][lo:hi]
        before=panel["final_ids"][i]
        outside=source["ids"][i,n:n+OUTSIDERS]
        gained=np.isin(after,hidden)&~np.isin(after,before)
        lost=np.isin(before,hidden)&~np.isin(before,after)
        entered=np.isin(after,outside)
        counts[panel["scenario"][i]] += [len(outside),np.isin(outside,hidden).sum(),entered.sum(),(entered&gained).sum(),
                                        (entered&gained&(data.count[after]<10)).sum(),gained.sum(),lost.sum()]
    return {"columns":["outside_candidates","available_outside_hits","admitted_outside_candidates","admitted_outside_hits",
                       "admitted_outside_hits_count_lt_10","all_gained_hidden","all_lost_hidden"],
            "by_scenario":counts.tolist(),"overall":counts.sum(0).tolist()}


def compare(args,data):
    began=monotonic()
    args.output.mkdir(parents=True,exist_ok=False)
    development,source=data.read("development")
    _,baseline=validated_parent(development)
    ranker=calibrator(args,data,development,source)
    print(f"Fitted one shared calibration on real candidate slates, {monotonic()-began:.1f}s",flush=True)
    splits=(slice(FIT_END,SELECT_END),slice(SELECT_END,None))

    def folds(values):
        return [summarize(values[cut],development["scenario"][cut])["overall"] for cut in splits]

    y=folds(baseline)
    curve={}
    for arm in ARMS:
        tracks=rankings(data,development,source,arm,ranker,STRENGTHS,start=FIT_END)
        curve[arm]={s:folds(score_rows(development,t)) for s,t in zip(STRENGTHS,tracks,strict=True)}
    chosen,amount=max(((a,w) for a in ARMS for w in STRENGTHS),key=lambda option:(curve[option[0]][option[1]][0]["score"],-option[1]))
    confirmed=bool(amount and curve[chosen][amount][1]["score"]>y[1]["score"])
    fixed_amount=amount or .40
    print(f"Selection {chosen}/{amount}, confirmation {confirmed}, diagnostic {fixed_amount}",flush=True)
    val,scored=data.read("validation")
    base,raw=validated_parent(val)
    lists,metrics={"parent":base},{"parent":raw}
    for name in ARMS:
        tracks=rankings(data,val,scored,name,ranker,(fixed_amount,))[0]
        lists[name]=tracks
        metrics[name]=score_rows(val,tracks)
    result={name:summarize(item,val["scenario"]) for name,item in metrics.items()}
    if abs(result["parent"]["overall"]["score"]-args.expected)>1e-12:
        raise ValueError("Frozen metadata-only parent score did not replay.")
    promoted=bool(confirmed and result[chosen]["overall"]["score"]>args.expected)
    report={"papers":SOURCES,"outside_candidates":OUTSIDERS,"metadata_count":data.size,"parent":args.expected,
            "selected":[chosen,amount],"confirmed":confirmed,"promoted":promoted,"matched_strength":fixed_amount,
            "calibration":curve,"fit_rows":[60000,62000],"selection_rows":[62000,63500],"confirmation_rows":[63500,65000],
            "fixed_rows":[0,10000],"reserve_rows_diagnostic_only":[65000,70000],"validation":result,
            "admissions":{name:correct_admissions(data,val,scored,picks) for name,picks in lists.items()},
            "bootstrap_95_ci":paired_bootstrap(metrics,val["scenario"],tuple((a,"parent") for a in ARMS)+
                                                (("expanded_attention","head_attention"),("expanded_attention","expanded_additive"))),
            "seconds":monotonic()-began}
    if (args.reference/"reserve_65000_70000.npz").exists() and (args.proposals/"reserve.npz").exists():
        panel,known=data.read("reserve")
        _,raw=validated_parent(panel)
        report["reserve"]={"parent":summarize(raw,panel["scenario"])}
        for name in ARMS:
            picks=rankings(data,panel,known,name,ranker,(fixed_amount,))[0]
            report["reserve"][name]=summarize(score_rows(panel,picks),panel["scenario"])
    np.savez_compressed(args.output/"validation_top50.npz",rows=val["rows"],selected=lists[chosen if promoted else "parent"],**lists)
    (args.output/"metrics.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v["overall"] for k,v in result.items()}),flush=True)


def export(args,data):
    path=args.output/"metrics.json"
    report=json.loads(path.read_text(encoding="utf-8"))
    if not report["promoted"] or report["metadata_count"]!=data.size:
        raise ValueError("An accepted gain is required before official export.")
    arm,amount=report["selected"]
    panel,source=data.read("test")
    validated_parent(panel)
    ranker=xgb.Booster(model_file=str(args.output/"admission_calibration.ubj"),params={"nthread":args.threads})
    picks=rankings(data,panel,source,arm,ranker,(amount,))[0]
    score_rows(panel,picks)
    ids,inverse=np.unique(picks,return_inverse=True)
    if ids.min()<0 or ids.max()>=data.size:
        raise ValueError("A test prediction ID is outside official metadata.")
    tracks=read_song_ids(pq.ParquetFile(args.root/"proc/track_ids.parquet"),ids)
    playlists=panel["playlist_ids"].tolist()
    if len(set(playlists))!=7000 or not all(map(valid_id,tracks)) or not all(map(valid_id,playlists)):
        raise ValueError("Invalid official test item or playlist mapping.")
    report["submission_sha256"]=write_csv(args.submission,playlists,tracks,inverse.reshape(7000,50),())
    path.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(f"Verified 350,000 predictions, SHA-256 {report['submission_sha256']}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.home()/"dz")
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--proposals",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--expected",type=float,required=True)
    parser.add_argument("--threads",type=int,choices=(1,2),default=2)
    parser.add_argument("--submission",type=Path)
    args=parser.parse_args()
    data=Inputs(args)
    if args.submission:
        export(args,data)
    else:
        compare(args,data)


if __name__=="__main__":
    main()
