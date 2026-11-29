"""Calibrate new track proposals against the incumbent items they would replace."""

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
import xgboost as xgb

from deep_native_union import EMPTY
from entity_collaboration_ranker import DEV, FIT, VAL
from export_interest_union import load_near
from graph_union_benchmark import FrozenHead, find, matching_slots, score_top
from scenario_union import dense_blend
from tail_ceiling import summarize
from train_neural_union import Store, canonical


ARMS = ("native", "mixed")
CARE = 44
BUDGET = 100
FIT_END = 3_000
MARGINS = (0., .01, .025, .05, .10)
BLEND = .10


def eligible(ids, scores, blocked, limit):
    okay = (ids >= 0) & (ids < limit) & np.isfinite(scores)
    return canonical(ids[okay], scores[okay], blocked, len(ids))


def align(ids, reference, strength):
    columns = np.full((len(ids), 3), np.nan, dtype=np.float32)
    if len(reference):
        present, found = find(ids, reference)
        pos = found[present]
        span = max(float(strength[0] - strength[min(49, len(strength)-1)]), 1e-7)
        columns[present] = np.column_stack((strength[pos], (strength[pos]-strength[0])/span, np.log1p(pos)))
    return columns


class AdmissionStore(Store):
    def __init__(self, root, caches):
        super().__init__(root, dense=True)
        self.limit = pq.ParquetFile(root/"proc/track_text.parquet").metadata.num_rows
        self.cache = []
        self.where = np.full((110_000,2), -1, dtype=np.int32)
        for path in caches:
            with np.load(path,allow_pickle=False) as raw:
                rows, ids, scores = (raw[key] for key in ("rows","ids","scores"))
            if (len(rows) != len(np.unique(rows)) or np.any((rows<0)|(rows>=len(self.where)))
                    or np.any(self.where[rows,0]>=0) or ids.shape != scores.shape or len(ids)!=len(rows)):
                raise ValueError("Exact native fit and evaluation cache rows must be disjoint and aligned.")
            self.where[rows,0] = len(self.cache)
            self.where[rows,1] = np.arange(len(rows))
            self.cache.append((ids,scores))

    def query(self, parent, row):
        source, place = self.where[row]
        if source < 0:
            raise ValueError(f"Missing exact native controls for row {row}.")
        seeds = self.seeds(row)
        dense, nearby, votes, near_weight, final = parent.get(row)
        if (np.any(dense[0]>=self.limit) or np.any(nearby>=self.limit) or np.any(final>=self.limit)
                or np.any(final<0) or len(np.unique(final))!=50 or np.isin(final,seeds).any()):
            raise ValueError("Incumbent candidates must already have official metadata eligibility.")
        excluded = np.r_[dense[0], nearby, final, seeds]
        data = [eligible(ids[row],scores[row],seeds,self.limit) for ids,scores in self.sources]
        deep = eligible(self.cache[source][0][place],self.cache[source][1][place],seeds,self.limit)
        blocked = np.isin(deep[0],excluded)
        native = deep[0][~blocked][:BUDGET]
        v3 = data[0][0][~np.isin(data[0][0],excluded)][:45]
        tail = data[3][0][~np.isin(data[3][0],excluded)][:25]
        mixed = matching_slots(np.r_[v3,tail],native,excluded)
        if len(native) != len(mixed):
            raise ValueError("Direct proposal arms must have equal candidate budgets.")
        outside = np.unique(np.r_[native,mixed])
        target = final[CARE:]
        # The existing ranker emits conventional item/metadata/seed/tower features.
        sorted_ids, base = self.features([(np.r_[target,outside],np.ones(len(target)+len(outside),np.float32)),
                                           EMPTY,EMPTY,EMPTY],seeds,row)
        seq = np.r_[np.searchsorted(sorted_ids,target),np.searchsorted(sorted_ids,outside)]
        role = np.r_[np.arange(CARE,50),np.full(len(outside),np.nan)]
        ids = sorted_ids[seq]
        material = np.column_stack((np.arange(len(ids))<len(target), role, base[seq,16:],
                                    align(ids,*dense),align(ids,*deep),*(align(ids,*x) for x in data)))
        match = tuple(len(target)+np.searchsorted(outside, items) for items in (native,mixed))
        return ids, material.astype(np.float32), match, (dense,nearby,votes,near_weight,final), seeds


def fit_model(args, store, parent):
    data, targets, roles, offsets = [], [], [], [0]
    for r in FIT:
        ids, features, _, _, _ = store.query(parent,r)
        data.append(features)
        targets.append(np.isin(ids,store.truth(r)))
        offsets.append(offsets[-1]+len(ids))
        roles.append(features[:,0].astype(bool))
    split = offsets[FIT_END]
    matrix, labels, inside = np.concatenate(data), np.concatenate(targets), np.concatenate(roles)
    params = dict(objective="binary:logistic",eta=.06,max_depth=5,min_child_weight=30,max_bin=96,
                  reg_lambda=6,subsample=.9,colsample_bytree=.9,nthread=args.threads,tree_method="hist",seed=7591)
    pack = xgb.QuantileDMatrix(matrix[:split],label=labels[:split],max_bin=96,nthread=args.threads)
    model = xgb.train(params,pack,num_boost_round=96)
    model.save_model(args.output/"cutoff.ubj")
    res = model.inplace_predict(matrix[split:],predict_type="margin")
    maps = {}
    report = {}
    for j in (False,True):
        mask = inside[split:]==j
        outcome = labels[split:][mask]
        logit = res[mask,None]
        fit = LogisticRegression(C=10.,random_state=3305).fit(logit,outcome)
        maps[j] = (float(fit.coef_[0,0]),float(fit.intercept_[0]))
        probability = fit.predict_proba(logit)[:,1]
        report[str(j)] = {"candidates": int(mask.sum()),"prevalence":float(outcome.mean()),
                          "mean_calibrated":float(probability.mean()),"brier":float(np.square(probability-outcome).mean())}
    return model,maps,report


def calibration(margins, maps):
    transformed = margins.copy().astype(np.float64)
    transformed[:50-CARE] = maps[True][0]*transformed[:50-CARE]+maps[True][1]
    transformed[50-CARE:] = maps[False][0]*transformed[50-CARE:]+maps[False][1]
    return 1/(1+np.exp(-np.clip(transformed,-40.,40.)))


def replace(final, ids, arm, probabilities, margin):
    """Match the strongest proposals to weakest protected-cutoff items at equal ranks."""
    proposal = arm[np.argsort(-probabilities[arm],kind="stable")][:50-CARE]
    victim = np.argsort(probabilities[:50-CARE],kind="stable")[:len(proposal)]
    elected = probabilities[proposal]-probabilities[victim] > margin
    proposal, victim = proposal[elected], victim[elected]
    revised = final.copy()
    revised[victim+CARE] = ids[proposal]
    return revised, probabilities[proposal], probabilities[victim]


def control(near, parent, track, raw, arm, seeds):
    dense, nearby, votes, weight, _ = parent
    joined = np.r_[np.arange(50-CARE),arm]
    candidate = canonical(track[joined],raw[joined],seeds,len(joined))
    merged, score = dense_blend(dense,candidate,BLEND)
    return near.rank_candidates(merged,score,nearby,votes,[weight])[0] if weight else merged[:50]


def key(case):
    return case if isinstance(case,str) else f"{ARMS[case[0]]}_{case[1]:.3f}"


def evaluate(store, parent, near, rows, model, maps, options, *, capture=None):
    scores = {case:np.empty((len(rows),2),dtype=np.float64) for case in options}
    rates = {case:np.zeros((len(rows),6),dtype=np.float64) for case in options}
    for offset in range(0,len(rows),128):
        cur = rows[offset:offset+128]
        entries = [store.query(parent,int(row)) for row in cur]
        ends = np.r_[0,np.cumsum([len(v[0]) for v in entries])]
        logits = model.inplace_predict(np.concatenate([v[1] for v in entries]),predict_type="margin")
        for j,(row,(ids,_,variants,before,seeds)) in enumerate(zip(cur,entries,strict=True)):
            i = offset+j
            dense, neighbors, votes, weight, expected = before
            previous = near.rank_candidates(*dense,neighbors,votes,[weight])[0] if weight else dense[0][:50]
            if not np.array_equal(previous,expected):
                raise ValueError(f"Frozen sparse scoring failed replay on {row}.")
            raw = logits[ends[j]:ends[j+1]]
            probs = calibration(raw,maps)
            truth = store.truth(row)
            for case in options:
                bout = None
                if case == "parent":
                    revised = previous
                elif case == "naive_zero_floor":
                    revised = control(near,before,ids,raw,variants[1],seeds)
                else:
                    revised,*bout = replace(previous,ids,variants[case[0]],probs,case[1])
                added = revised[~np.isin(revised,previous)]
                removed = previous[~np.isin(previous,revised)]
                if len(added)!=len(removed) or np.any((revised<0)|(revised>=store.limit)) or np.isin(revised,seeds).any():
                    raise ValueError("A replacement must preserve a unique official, unseen top 50.")
                rates[case][i,:4] = len(added),np.isin(added,truth).sum(),np.isin(removed,truth).sum(),len(added)>0
                if bout is not None:
                    rates[case][i,4:] = [float(p.sum()) for p in bout]
                scores[case][i] = score_top(truth,revised)[0]
                if capture is not None:
                    capture[case][i] = revised
    return scores,rates


def stats(data):
    n,plus,minus,qs,estimated_new,estimated_old = data.sum(axis=0)
    return {"admitted":int(n),"changed_playlists":int(qs),"hits_admitted":int(plus),"hits_removed":int(minus),
            "net_matches":int(plus-minus),"empirical_admitted_hit_rate":float(plus/max(n,1)),
            "empirical_removed_hit_rate":float(minus/max(n,1)),"estimated_admitted_hit_rate":float(estimated_new/max(n,1)),
            "estimated_removed_hit_rate":float(estimated_old/max(n,1))}


def run(args):
    start = monotonic()
    args.output.mkdir(parents=True,exist_ok=True)
    fit_panel = args.heads/"development_60000_65000.npz"
    names = ("development_70000_80000.npz","validation.npz")
    paths = [fit_panel] if args.fit_only else [fit_panel,*(args.heads/name for name in names)]
    parent = FrozenHead(paths,required=FIT if args.fit_only else np.r_[FIT,DEV,VAL])
    store = AdmissionStore(args.root,args.native)
    calibration_file = args.output/"calibration.json"
    fit_hash = hashlib.sha256(fit_panel.read_bytes()).hexdigest()
    if args.reuse:
        calibrated = json.loads(calibration_file.read_text(encoding="utf-8"))
        if calibrated["fit_head_sha256"] != fit_hash:
            raise ValueError("Cutoff model was fitted against a different parent head panel.")
        model = xgb.Booster(model_file=str(args.output/"cutoff.ubj"),params={"nthread":args.threads})
        maps = {k:calibrated["probability_maps"][str(k)] for k in (False,True)}
        audit = calibrated["calibration"]
    else:
        model,maps,audit = fit_model(args,store,parent)
        pending = calibration_file.with_suffix(".pending")
        pending.write_text(json.dumps({"fit_head_sha256":fit_hash,"probability_maps":{str(k):v for k,v in maps.items()},
                                       "calibration":audit},indent=2)+"\n",encoding="utf-8")
        pending.replace(calibration_file)
        print(f"Fit and calibrated cutoff probabilities on independent rows in {monotonic()-start:.1f}s",flush=True)
    if args.fit_only:
        return
    near = load_near(args.root)
    proposed = [(i,margin) for i in range(len(ARMS)) for margin in MARGINS]
    dev, signal = evaluate(store,parent,near,DEV,model,maps,("parent","naive_zero_floor",*proposed))
    sc = store.masks["scenario"][DEV]
    half = len(DEV)//2
    estimates = {key(case): {name:{"metrics":summarize(metric[s],sc[s])["overall"],"activity":stats(signal[case][s])}
                              for name,s in (("selection",slice(None,half)),("confirmation",slice(half,None)))}
                 for case,metric in dev.items()}
    chosen = tuple(max((case for case in proposed if case[0]==j),
                       key=lambda case:(estimates[key(case)]["selection"]["metrics"]["score"],case[1])) for j in range(len(ARMS)))
    contenders = tuple(dict.fromkeys(("parent","naive_zero_floor",*chosen,(0,chosen[1][1]))))
    rankings = {case:np.empty((len(VAL),50),dtype=np.int32) for case in contenders}
    fixed, activity = evaluate(store,parent,near,VAL,model,maps,contenders,capture=rankings)
    values = {key(case):{"metrics":summarize(results,store.masks["scenario"][VAL]),"activity":stats(activity[case])}
              for case,results in fixed.items()}
    if abs(values["parent"]["metrics"]["overall"]["score"]-args.reference)>1e-10:
        raise ValueError("Cutoff experiment did not reproduce the metadata-only parent.")
    for result in rankings.values():
        if np.any(np.diff(np.sort(result,axis=1),axis=1)==0):
            raise ValueError("A ranked slate contains duplicate songs.")
    report = {"fit":[60_000,63_000],"probability_calibration":[63_000,65_000],"selection":[70_000,75_000],
              "confirmation":[75_000,80_000],"validation_rows":[0,10_000],"probability_maps":maps,"calibration":audit,
              "independent_choices":[key(c) for c in chosen],"matched_native":key((0,chosen[1][1])),"fixed":values,
              "development":estimates,"protected_ranks":CARE,"max_candidates":BUDGET,"seconds":monotonic()-start}
    (args.output/"metrics.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    np.savez_compressed(args.output/"validation_top50.npz",rows=VAL,parent=rankings["parent"],
                        names=np.asarray([key(case) for case in contenders[1:]]),
                        predictions=np.stack([rankings[case] for case in contenders[1:]]))
    print(json.dumps({name:{"metrics":data["metrics"]["overall"],"activity":data["activity"]} for name,data in values.items()}),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.home()/"dz")
    parser.add_argument("--heads",type=Path,required=True)
    parser.add_argument("--native",type=Path,nargs="+",required=True)
    parser.add_argument("--reference",type=float,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--threads",type=int,choices=(1,2),default=2)
    parser.add_argument("--fit-only",action="store_true")
    parser.add_argument("--reuse",action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
