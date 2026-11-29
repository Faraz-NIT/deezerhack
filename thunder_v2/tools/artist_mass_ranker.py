"""Estimate the number of relevant candidates per artist and calibrate playlist rankings."""

import argparse
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from bag_wider_interest import select_rows
from cache_interest_width_heads import replay_top50, write_panel
from directional_sequence_control import export, read_panel, score, validate_lists
from export_interest_union import load_near
from item_effect_rerank import truth
from metadata_catalog_heads import metadata_size
from publish_bag_heads import FILES, digest, update_manifest


WEIGHTS = (0., .025, .075, .15, .30)
ARMS = ("artist", "shuffled")
CUTS = np.array([1,2,4,7,12,20,32,45,55,70,90,120,160,240])
SHUFFLE_CUTS = (0,5,12,25,50,85,125)


def logit(p):
    p = np.clip(p, .0001, .9999)
    return np.log(p)-np.log1p(-p)


def rank_priors(panel):
    shape = (6,len(CUTS)+1)
    counts, hit = np.zeros(shape), np.zeros(shape)
    for i, length in enumerate(panel["lengths"]):
        rank = np.searchsorted(CUTS, np.arange(length), side="right")
        scenario = panel["scenario"][i]
        ids = panel["ids"][i,:length]
        counts[scenario] += np.bincount(rank, minlength=shape[1])
        hit[scenario] += np.bincount(rank, weights=np.isin(ids,truth(panel,i)), minlength=shape[1])
    return (hit+1)/(counts+10)


def build(frame, artists, priors, arm, *, labelled=False):
    features, margins, labels, weights, pointers = [], [], [], [], [0]
    maps = []
    for i,n in enumerate(frame["lengths"]):
        ids = frame["ids"][i,:n]
        scenario = frame["scenario"][i]
        prior = priors[scenario,np.searchsorted(CUTS,np.arange(n),side="right")]
        categories = artists[ids].astype(np.int64)
        # Give each unknown artist an independent identity.
        categories = np.where(categories >= 0,categories,-1-np.arange(n))
        if arm == "shuffled":
            rng = np.random.default_rng(185413 + int(frame["rows"][i]))
            for first,end in zip(SHUFFLE_CUTS,(*SHUFFLE_CUTS[1:],n),strict=True):
                if first < n:
                    categories[first:end] = rng.permutation(categories[first:end])
        keys, group, freq = np.unique(categories,return_inverse=True,return_counts=True)
        quantity = len(keys)
        a,b = frame["seed_ptr"][i:i+2]
        observed = artists[frame["seed_idx"][a:b]]
        observed = observed[observed>=0]
        seen = np.zeros(quantity,dtype=np.float32)
        last = np.zeros(quantity,dtype=np.float32)
        seed_diversity = 0.
        if len(observed):
            seen = np.equal(keys[:,None],observed).sum(1).astype(np.float32)
            last = (keys==observed[-1]).astype(np.float32)
            seed_diversity = len(np.unique(observed))/len(observed)
        position = np.arange(n)
        first = np.full(quantity,n)
        np.minimum.at(first,group,position)
        head50 = np.bincount(group,weights=position<50,minlength=quantity)
        head12 = np.bincount(group,weights=position<12,minlength=quantity)
        mean = np.bincount(group,weights=position,minlength=quantity)/freq
        prob = np.bincount(group,weights=prior,minlength=quantity)/freq
        logits = frame["scores"][i,:n]
        normalized = (logits-logits[0])/max(logits[0]-logits[49],1e-6)
        avg_score = np.bincount(group,weights=normalized,minlength=quantity)/freq
        features.append(np.column_stack((np.log1p(freq),np.log1p(first),np.log1p(mean),head12,head50,
                                         normalized[first],avg_score,np.log1p(seen),last,
                                         np.full(quantity,seed_diversity),np.full(quantity,scenario),
                                         np.full(quantity,len(observed)),(keys>=0))).astype(np.float32))
        margins.append(logit(prob).astype(np.float32))
        weights.append(freq)
        if labelled:
            relevance = np.isin(ids,truth(frame,i))
            labels.append(np.bincount(group,weights=relevance,minlength=quantity)/freq)
        maps.append(group)
        pointers.append(pointers[-1]+quantity)
    return (np.concatenate(features),np.concatenate(margins),np.concatenate(weights),
            np.concatenate(labels) if labelled else None,maps,np.asarray(pointers))


def correction(frame, artists, priors, models, arm):
    features, margin, _, _, maps, ptr = build(frame,artists,priors,arm)
    matrix = xgb.DMatrix(features,base_margin=margin,nthread=2)
    change = np.clip(models[arm].predict(matrix,output_margin=True)-margin,-1.5,1.5)
    return [change[ptr[i]:ptr[i+1]][members] for i,members in enumerate(maps)]


def rerank(frame, delta, weight, near, save=False):
    if not weight:
        return frame["final_ids"].copy()
    ranks = frame["final_ids"].copy()
    for i,n in enumerate(frame["lengths"]):
        ids = frame["ids"][i,:n]
        raw = frame["scores"][i,:n]
        values = raw + weight*max(raw[0]-raw[49],1e-6)*delta[i]
        order = np.argsort(-values,kind="stable")
        ids, values = ids[order],values[order]
        if save:
            frame["ids"][i,:n], frame["scores"][i,:n] = ids,values
        if frame["near_weights"][i]:
            ok = frame["near_ids"][i]>=0
            ids = near.rank_candidates(ids,values,frame["near_ids"][i,ok],frame["near_scores"][i,ok],
                                       [frame["near_weights"][i]])[0]
        ranks[i] = ids[:50]
    return ranks


def run(args):
    near = load_near(args.root)
    limit,_ = metadata_size(args.root)
    parent = json.loads((args.panels/"manifest.json").read_text())
    if not parent["complete"] or parent.get("metadata_count")!=limit:
        raise ValueError("Completed metadata-qualified parent required")
    args.out.mkdir(parents=True,exist_ok=False)
    artists = np.load(args.root/"proc/track_artist.npy",mmap_mode="r")
    full = read_panel(args.panels/"development_70000_80000.npz")
    priors = rank_priors(select_rows(full,70000,75000))
    np.save(args.out/"rank_priors.npy",priors)
    fit = select_rows(full,75000,80000)
    models = {}
    for arm in ARMS:
        data,margin,weight,target,_,_ = build(fit,artists,priors,arm,labelled=True)
        matrix = xgb.QuantileDMatrix(data,label=target,weight=weight,base_margin=margin,max_bin=64,nthread=2)
        params = dict(tree_method="hist",objective="binary:logistic",max_depth=4,eta=.055,max_bin=64,nthread=2,
                      reg_lambda=16.,min_child_weight=35,subsample=.9,colsample_bytree=.9,seed=56210)
        models[arm] = xgb.train(params,matrix,num_boost_round=110)
        models[arm].save_model(args.out/f"{arm}.ubj")
        print(f"Fit {arm} on {len(target):,} playlist-artist groups",flush=True)
    dev = select_rows(read_panel(args.panels/"development_60000_65000.npz"),62000,65000)
    calibration = {}
    for arm in ARMS:
        delta = correction(dev,artists,priors,models,arm)
        calibration[arm] = {}
        for w in WEIGHTS:
            top = rerank(dev,delta,w,near)
            calibration[arm][w] = {label:score(dev,top,mask)["overall"] for label,mask in
                                   (("selection",dev["rows"]<63500),("confirmation",dev["rows"]>=63500))}
    w = max(WEIGHTS,key=lambda k:calibration["artist"][k]["selection"]["score"])
    confirmed = w>0 and all(calibration["artist"][w][k]["score"] >
                            max(calibration["artist"][0][k]["score"],calibration["shuffled"][w][k]["score"])
                            for k in ("selection","confirmation"))
    fixed = read_panel(args.panels/"validation.npz")
    scores = {"parent":score(fixed,fixed["final_ids"])}
    tops = {}
    for arm in ARMS:
        tops[arm] = rerank(fixed,correction(fixed,artists,priors,models,arm),w,near)
        validate_lists(fixed,tops[arm])
        if np.any(tops[arm]>=limit):
            raise ValueError("Artist calibration selected an ineligible track")
        scores[arm] = score(fixed,tops[arm])
    if abs(scores["parent"]["overall"]["score"]-parent["validation_score"])>1e-12:
        raise ValueError("Parent fixed score did not replay")
    promoted = confirmed and scores["artist"]["overall"]["score"]>max(scores[a]["overall"]["score"] for a in ("parent","shuffled"))
    np.savez_compressed(args.out/"validation_top50.npz",rows=fixed["rows"],top50=tops["artist"],shuffled=tops["shuffled"])
    report = dict(rank_prior_window=[70000,75000],fit_window=[75000,80000],development=calibration,
                  chosen=w,confirmed=confirmed,promoted=promoted,validation=scores)
    if promoted:
        reserve = read_panel(args.panels/"reserve_65000_70000.npz")
        top = rerank(reserve,correction(reserve,artists,priors,models,"artist"),w,near)
        report["reserve"] = {"parent":score(reserve,reserve["final_ids"]),"selected":score(reserve,top)}
        test = read_panel(args.panels/"test.npz")
        top = rerank(test,correction(test,artists,priors,models,"artist"),w,near)
        validate_lists(test,top)
        if np.any(top>=limit):
            raise ValueError("Out-of-metadata test track")
        report["submission_sha256"] = export(args.root,args.out/"submission.csv",test,top)
    (args.out/"metrics.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({"weight":w,"confirmed":confirmed,"promoted":promoted,
                      "score":{name:metric["overall"]["score"] for name,metric in scores.items()}}),flush=True)


def publish(args):
    metrics = json.loads((args.out/"metrics.json").read_text())
    if not metrics["promoted"] or not metrics.get("submission_sha256"):
        raise ValueError("Publication requires an exported winner")
    limit,_ = metadata_size(args.root)
    artists = np.load(args.root/"proc/track_artist.npy",mmap_mode="r")
    priors = np.load(args.out/"rank_priors.npy")
    models = {"artist":xgb.Booster(model_file=str(args.out/"artist.ubj"),params={"nthread":2})}
    near = load_near(args.root)
    target = {"parent_manifest_sha256":digest(args.panels/"manifest.json"),"metadata_count":limit,
              "validation_score":metrics["validation"]["artist"]["overall"]["score"],
              "test_sha256":metrics["submission_sha256"],"complete":False,"files":{}}
    args.publish.mkdir(parents=True,exist_ok=False)
    for name in FILES:
        frame = read_panel(args.panels/name)
        delta = correction(frame,artists,priors,models,"artist")
        frame["final_ids"] = rerank(frame,delta,metrics["chosen"],near,save=True)
        if np.any(frame["final_ids"]>=limit) or not np.array_equal(replay_top50(frame,near),frame["final_ids"]):
            raise ValueError("Published rank scores do not reproduce the eligible recommendations")
        if name=="test.npz":
            if export(args.root,args.publish/"submission.csv",frame,frame["final_ids"])!=target["test_sha256"]:
                raise ValueError("Test replay hash differs")
            frame["submission_sha256"] = np.asarray(target["test_sha256"])
        elif name=="validation.npz":
            saved = np.load(args.out/"validation_top50.npz")["top50"]
            if not np.array_equal(frame["final_ids"],saved):
                raise ValueError("Fixed validation replay differs")
        out = args.publish/name
        write_panel(out,frame,near)
        target["files"][name] = {"sha256":digest(out),"rows":[int(frame["rows"][0]),int(frame["rows"][-1])+1]}
        update_manifest(args.publish/"manifest.json",target)
    target["complete"] = True
    update_manifest(args.publish/"manifest.json",target)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--panels",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--publish",type=Path)
    args = p.parse_args()
    if args.publish:
        publish(args)
    else:
        run(args)
