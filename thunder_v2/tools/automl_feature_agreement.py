"""Bounded AutoML for source agreement and within-artist ranking on a frozen ensemble."""

import argparse
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from bag_wider_interest import select_rows
from directional_sequence_control import read_panel, score, export, validate_lists
from item_effect_rerank import rerank
from paired_playlist_score import evaluate


SOURCES = ("native", "knnS", "knnB", "title", "prf2", "dnn", "dhy")
CAP = 120
BINS = np.array([1, 3, 5, 8, 12, 18, 25, 35, 45, 55, 70, 90, 120])
POSITION = np.digitize(np.arange(1, CAP + 1), BINS, right=True)
GROUPS = ("raw", "engineered", "shuffled")
STRENGTH = (.0125, .04, .10, .20)
DEPTHS = (2, 4)
TREES = (36, 90)


def map_scores(ids, values, candidates):
    valid = (ids >= 0) & np.isfinite(values)
    if not valid.any():
        return np.zeros((len(candidates), 2), np.float32)
    ids = ids[valid]
    values = values[valid]
    ranked = np.argsort(-values, kind="stable")
    found, first = np.unique(ids[ranked], return_index=True)
    idx = np.minimum(np.searchsorted(found, candidates), len(found) - 1)
    match = found[idx] == candidates
    rank = first[idx]
    high = values[ranked[0]]
    low = values[ranked[min(99, len(values) - 1)]]
    strength = np.clip((values[ranked[rank]] - low) / max(1e-5, high - low), -1., 2.)
    # A missing item and an item at rank 500 must remain distinguishable.
    return np.column_stack([np.where(match, 1 / np.log2(rank + 2), 0),
                            np.where(match, strength, -2)]).astype(np.float32)


def entity_context(items, score, seeds):
    _, inverse, multiplicity = np.unique(items, return_inverse=True, return_counts=True)
    best = np.full(len(multiplicity), -np.inf)
    np.maximum.at(best, inverse, score)
    seed_count = (items[:, None] == seeds).sum(axis=1) if len(seeds) else np.zeros(len(items))
    observed = items >= 0
    return [np.where(observed,np.log1p(multiplicity[inverse]),0), np.where(observed,score-best[inverse],0),
            np.where(observed,np.log1p(seed_count),0)]


class Features:
    def __init__(self, root):
        self.root = root
        proc = root / "proc"
        self.artist = np.load(proc / "track_artist.npy", mmap_mode="r")
        self.album = np.load(proc / "track_album.npy", mmap_mode="r")
        self.pop = np.load(proc / "track_poprank.npy", mmap_mode="r")
        with np.load(root / "feat/item_stats.npz") as stats:
            self.support = stats["cnt"]
        self.sources = {}
        for part in ("holdout", "test"):
            files = []
            for name in SOURCES:
                folder = root / ("nn/out_v2" if name == "native" else "src")
                prefix = part if name == "native" else f"{name}_{part}"
                files.append(tuple(np.load(folder / (prefix + "_" + k + ".npy"), mmap_mode="r")
                                   for k in ("ix", "sc")))
            self.sources[part] = files

    def render(self, panel, part="holdout"):
        rows = panel["rows"]
        if panel["lengths"].min() < CAP:
            raise ValueError("Chosen rank cutoff exceeds a frozen candidate list")
        base, engineered = [], []
        labels = np.zeros((len(rows), CAP), np.float32)
        for i, row in enumerate(rows):
            ids = panel["ids"][i, :CAP]
            score_values = panel["scores"][i, :CAP]
            normalized = np.clip((score_values - score_values[49]) / max(score_values[0] - score_values[49], 1e-5), -3, 3)
            raw = np.stack([map_scores(idx[row], value[row], ids) for idx, value in self.sources[part]], axis=1)
            ranks = raw[:, :, 0]
            sorted_strength = np.sort(ranks, axis=1)
            prior = [np.log1p(self.support[ids]), self.pop[ids] / 1e6, normalized,
                     1. / np.log2(np.arange(CAP) + 2.), np.full(CAP, panel["scenario"][i])]
            basic = np.column_stack([*prior, raw.reshape(CAP, -1)])
            support = panel["seed_idx"][panel["seed_ptr"][i]:panel["seed_ptr"][i+1]]
            agreement = [ranks.mean(1), ranks.std(1), ranks.max(1),
                         sorted_strength[:, -1] - sorted_strength[:, -2],
                         (ranks > 0).mean(1), (ranks >= 1/np.log2(51)).mean(1),
                         (ranks >= 1/np.log2(11)).mean(1)]
            # The native/dense channels share a tower. Agreement with a separate retrieval family
            # can corroborate a candidate even when the three related dense scores are large.
            dense = ranks[:, (0, 5, 6)].mean(1)
            neighbors = ranks[:, (1, 2)].mean(1)
            agreement += [dense - neighbors, np.minimum(dense, neighbors), ranks[:, 3] - dense,
                          np.minimum(ranks[:, 3], neighbors), ranks[:, 4] - ranks[:, 0]]
            agreement += entity_context(self.artist[ids], normalized, self.artist[support])
            agreement += entity_context(self.album[ids], normalized, self.album[support])
            agreement += [np.full(CAP, np.std(normalized[:50])),
                          np.full(CAP, panel["near_confidence"][i]),
                          np.full(CAP, len(np.unique(self.artist[support])) / max(1, len(support)))]
            base.append(basic.astype(np.float32))
            engineered.append(np.column_stack(agreement).astype(np.float32))
            if part != "test":
                truth = panel["hid_idx"][panel["hid_ptr"][i]:panel["hid_ptr"][i+1]]
                labels[i] = np.isin(ids, truth)
            if (i+1) % 5000 == 0:
                print(f"Features on {i+1}/{len(rows)} {part} playlists", flush=True)
        return np.stack(base), np.stack(engineered), labels


def design(raw, extra, rows, name):
    if name == "raw":
        return raw.reshape(-1, raw.shape[-1])
    if name == "shuffled":
        extra = extra.copy()
        for i, row in enumerate(rows):
            rng = np.random.default_rng(94613 + int(row))
            for low, high in ((0,10),(10,25),(25,50),(50,80),(80,CAP)):
                extra[i, low:high] = extra[i, low+rng.permutation(high-low)]
    return np.concatenate([raw, extra], axis=2).reshape(-1,raw.shape[-1]+extra.shape[-1])


def prior(sc, labels):
    # Beta smoothing avoids infinite logits and reduces noisy extreme-rank cells.
    lut = np.empty((6,len(BINS)+1),np.float32)
    for k in range(6):
        for b in range(len(BINS)+1):
            group = labels[sc==k][:, POSITION==b]
            p = (8.+group.sum()) / (100.+group.size)
            lut[k,b] = np.log(p/(1-p))
    return lut


def fit(args,p,features):
    a,b,y = features.render(p)
    lut = prior(p["scenario"],y)
    margin = lut[p["scenario"][:,None], POSITION].ravel()
    train = {}
    for group in GROUPS:
        matrix = xgb.QuantileDMatrix(design(a,b,p["rows"],group), label=y.ravel(),
                                     base_margin=margin, max_bin=64, nthread=2)
        for depth in DEPTHS:
            params = dict(objective="binary:logistic", tree_method="hist", max_bin=64, device="cpu",
                          nthread=2, max_depth=depth, eta=.08, reg_lambda=70, min_child_weight=70,
                          seed=5203, subsample=1.,colsample_bytree=1.)
            model = xgb.train(params,matrix,num_boost_round=max(TREES))
            model.save_model(args.out / f"{group}_{depth}.ubj")
            train[group,depth] = model
        del matrix
    np.save(args.out / "prior.npy",lut)
    return train,lut


def correction(p,delta,w):
    total=np.zeros(p["ids"].shape,np.float32)
    total[:,:CAP]=delta
    return rerank(p,total,w)


def infer(p,render,lut,fit_models,configs):
    a,b,_ = render
    margin=lut[p["scenario"][:,None],POSITION].ravel()
    output={}
    for group in sorted({c[0] for c in configs}):
        matrix=xgb.DMatrix(design(a,b,p["rows"],group),base_margin=margin,nthread=2)
        for group_,d,t in configs:
            if group_ != group:
                continue
            margin_score=fit_models[group,d].predict(matrix,iteration_range=(0,t),output_margin=True)
            diff=(margin_score-margin).reshape(len(a),CAP)
            # The ensemble already carries a calibrated query score, so retain only relative evidence.
            output[group,d,t]=np.clip(diff-np.median(diff,axis=1)[:,None],-2.,2.)
    return output


def main(args):
    args.out.mkdir(parents=True,exist_ok=False)
    read=lambda name:read_panel(args.panels/(name+".npz"))
    p=read("development_70000_80000")
    if not np.array_equal(p["rows"],np.arange(70000,80000)):
        raise ValueError("Incorrect independent fit slice")
    bank=Features(args.root)
    model,lut=fit(args,p,bank)
    del p
    dev=select_rows(read("development_60000_65000"),62000,65000)
    configs=[(g,d,t) for g in GROUPS for d in DEPTHS for t in TREES]
    effects=infer(dev,bank.render(dev),lut,model,configs)
    split=dev["rows"]<63500
    metric=lambda panel, top, mask:scores(panel,top,mask)
    tuning={}
    parent_dev=[metric(dev,dev["final_ids"],m) for m in (split,~split)]
    for c in configs:
        for w in STRENGTH:
            top=correction(dev,effects[c],w)
            tuning[c+(w,)]=[metric(dev,top,m) for m in (split,~split)]
    selected={}
    for g in GROUPS:
        candidates=[c for c in tuning if c[0]==g]
        best=max(candidates,key=lambda c:tuning[c][0])
        selected[g]=best
    best=max(selected.values(),key=lambda c:tuning[c][0])
    confirmed=tuning[best][0]>parent_dev[0] and tuning[best][1]>parent_dev[1] and best[0]!="shuffled"
    report=dict(parent_score=args.parent_score,fit_rows=[70000,80000],selection=[62000,63500],confirmation=[63500,65000],
                features=dict(raw=5+2*len(SOURCES),additional=21,sources=SOURCES),rank_cap=CAP,
                dev_parent=parent_dev,selected=selected,chosen=best,confirmed=confirmed,
                tuning=[dict(config=k,selection=v[0],confirmation=v[1]) for k,v in tuning.items()])
    (args.out/"development.json").write_text(json.dumps(report,indent=2))
    print("Selected",best,"confirmation",confirmed,flush=True)
    fixed=read("validation")
    base=score(fixed,fixed["final_ids"])
    if abs(base["overall"]["score"]-args.parent_score)>1e-12:
        raise ValueError("Frozen fixed score differs")
    chosen={c[:3] for c in selected.values()}
    def rankset(p,part):
        effects=infer(p,bank.render(p,part),lut,model,chosen)
        return {g:correction(p,effects[c[:3]],c[3]) for g,c in selected.items()}
    rank=rankset(fixed,"holdout")
    for v in rank.values():
        validate_lists(fixed,v)
    stats={g:score(fixed,top) for g,top in rank.items()}
    selected_rank=rank[best[0]]
    testable=confirmed and stats[best[0]]["overall"]["score"]>args.parent_score
    reserve=read("reserve_65000_70000")
    rr=rankset(reserve,"holdout")
    reserve_metrics={"parent":score(reserve,reserve["final_ids"]),**{g:score(reserve,v) for g,v in rr.items()}}
    report.update(validation={"parent":base,**stats},paired=evaluate(fixed,selected_rank,900,5223),
                  reserve=reserve_metrics,promoted=testable)
    np.savez_compressed(args.out/"fixed.npz",rows=fixed["rows"],parent=fixed["final_ids"],**rank)
    if testable:
        test=read("test")
        top=rankset(test,"test")[best[0]]
        validate_lists(test,top)
        if top.max()>=8249131:
            raise ValueError("Ineligible official track")
        report["submission_sha256"]=export(args.root,args.out/"submission.csv",test,top)
    (args.out/"metrics.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(fixed={k:v["overall"]["score"] for k,v in stats.items()},promoted=testable)),flush=True)


def scores(panel,top,mask):
    return score(panel,top,mask)["overall"]["score"]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--panels",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--parent-score",type=float,default=.22780176570554186)
    main(p.parse_args())
