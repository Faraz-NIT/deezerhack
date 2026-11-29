"""Cross-fit a playlist reranker using matched real and shuffled tower evidence."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import xgboost as xgb

from directional_sequence_control import export, read_panel, score, validate_lists
from evaluate_retrained_towers import parent, seed_matrix
from item_effect_rerank import rerank, truth
from paired_playlist_score import evaluate
from retrain_residual_towers import ARMS, COLLAB, WIDTH, Gallery, Model, cpu_load, cuda, save_json, sha


TOP = 120
WEIGHTS = (0., .01, .03, .06, .12)
BASE = ("rank", "score_to_50", "previous_gap", "span", "scenario", "seeds",
        "near_weight", "native_logit", "seed_max_cos", "seed_mean_cos")
EXTRA = ("joint_logit", "query_only_logit", "joint_delta", "query_only_delta",
         "joint_minus_query", "joint_x_seed", "difference_x_seed")
METHODS = ("parent_features", "tower_features", "shuffled_towers")
WINDOWS = {"fit":"development_70000_80000", "dev":"development_60000_65000",
           "fixed":"validation", "reserve":"reserve_65000_70000", "test":"test"}


def normalized(values, valid):
    marked = np.where(valid, values, np.nan)
    low, mid, high = np.nanpercentile(marked, (10, 50, 90), axis=1, keepdims=True)
    return np.where(valid, np.clip((values - mid) / np.maximum(high - low, 1e-6), -3., 3.), 0.).astype(np.float32)


@torch.inference_mode()
def features(panel, gallery, models, queries, has_labels):
    ids = panel["ids"][:, :TOP]
    valid = (np.arange(TOP)[None, :] < panel["lengths"][:, None]) & (ids >= 0)
    data = np.empty((*ids.shape, len(BASE) + len(EXTRA)), dtype=np.float32)
    labels = np.zeros(ids.shape, dtype=bool)
    if has_labels:
        for row, items in enumerate(ids):
            labels[row] = np.isin(items, truth(panel, row)) & valid[row]
    seeds = seed_matrix(panel)
    for begin in range(0, len(ids), 96):
        s = slice(begin, min(begin + 96, len(ids)))
        v = valid[s]
        row = panel["rows"][s]
        keys = cuda(ids[s].clip(min=0)).long()
        tracks = gallery.feat[keys]
        q = cuda(queries[row])
        scenario = cuda(panel["scenario"][s])
        true_native = torch.einsum("bik,bk->bi", gallery.items[keys].float(), q.float()) + gallery.bias[keys].float()
        true_native = true_native.cpu().numpy()
        delta = {arm: model.delta(q, scenario, tracks, gallery.proj).cpu().numpy() for arm, model in models.items()}
        jd, qd = delta["joint"], delta["query_only"]
        # Visible playlists can reference training-vocabulary tracks missing from official metadata.
        observed = (seeds[s] >= 0) & (seeds[s] < len(gallery.feat))
        seed_keys = cuda(np.where(observed, seeds[s], 0)).long()
        seed_ok = cuda(observed)
        col = slice(WIDTH, WIDTH + COLLAB)
        seed_vectors = gallery.feat[seed_keys][:,:,col].float()
        sim = torch.bmm(tracks[:,:,col].float(), seed_vectors.transpose(1, 2)) / COLLAB
        seed_ok = seed_ok & seed_vectors.abs().sum(-1).gt(0)
        strongest = sim.masked_fill(~seed_ok[:,None], -1.).amax(-1)
        strongest[~seed_ok.any(1)] = 0.
        strongest = strongest.cpu().numpy()
        average = (sim * seed_ok[:,None]).sum(-1) / seed_ok.sum(-1, keepdim=True).clamp(min=1)
        scores = panel["scores"][s, :TOP].astype(np.float32)
        span = np.maximum(scores[:,[0]] - scores[:,[49]], 1e-5)
        sd = normalized(jd, v)
        diff = normalized(jd - qd, v)
        columns = (np.log1p(np.arange(TOP)), (scores-scores[:,[49]])/span,
                   np.maximum(0, np.diff(-scores, axis=1, prepend=-scores[:,[0]]))/span,
                   np.log(span), panel["scenario"][s,None], np.log1p(np.diff(panel["seed_ptr"])[s,None]),
                   panel["near_weights"][s,None], normalized(true_native,v), strongest, average.cpu().numpy(),
                   normalized(true_native+jd,v), normalized(true_native+qd,v), sd,
                   normalized(qd,v), diff, sd*strongest, diff*strongest)
        for k, value in enumerate(columns):
            data[s,:,k] = np.where(v, value, 0.)
    if not np.isfinite(data).all():
        raise ValueError("Non-finite tower reranking features")
    return data, labels, valid


def shuffle_extras(data, valid, rows):
    shuffled = data.copy()
    boundaries = (0, 10, 25, 50, 80, TOP)
    for i, row in enumerate(rows):
        rng = np.random.default_rng(911413 + int(row))
        for lo, end in zip(boundaries[:-1], boundaries[1:], strict=True):
            hi = min(end, int(valid[i].sum()))
            if hi - lo > 1:
                shuffled[i,lo:hi,len(BASE):] = data[i,rng.permutation(np.arange(lo,hi)),len(BASE):]
    return shuffled


def version(data, arm):
    return data[:,:,:len(BASE)] if arm == "parent_features" else data


def matrix(data, labels, valid):
    values = data[valid]
    prior = -1.35 - .60 * values[:,0]
    return xgb.DMatrix(values, label=None if labels is None else labels[valid], base_margin=prior, nthread=3)


def fit(data, labels, valid):
    params = dict(objective="binary:logistic", tree_method="hist", max_depth=3, eta=.09,
                  min_child_weight=35, reg_lambda=12, subsample=1., nthread=3, seed=33817, max_bin=63)
    return xgb.train(params, matrix(data, labels, valid), num_boost_round=45)


def predict(model, data, valid):
    logits = np.zeros(valid.shape, np.float32)
    logits[valid] = model.predict(matrix(data,None,valid),output_margin=True)
    return logits


def cross_fit(args, panel, data, labels, valid, donor):
    rng = np.random.default_rng(78787)
    unique = rng.permutation(np.unique(donor))
    left = np.isin(donor, unique[::2])
    models = {}
    costs = {}
    shuffled = shuffle_extras(data, valid, panel["rows"])
    for arm in METHODS:
        x = version(shuffled if arm == "shuffled_towers" else data, arm)
        loss = []
        for test in (left, ~left):
            model = fit(x[~test], labels[~test], valid[~test])
            logits = predict(model, x[test], valid[test])[valid[test]]
            y = labels[test][valid[test]]
            loss.append(float(np.mean(np.logaddexp(0., logits) - y*logits)))
        models[arm] = fit(x, labels, valid)
        models[arm].save_model(args.out/f"{arm}.ubj")
        costs[arm] = loss
        print("Fit",arm,"OOF binary log loss",loss,flush=True)
    return models, costs


def residuals(data, valid, panel, models):
    shifted = shuffle_extras(data, valid, panel["rows"])
    prior = -1.35 - .60 * data[:,:,0]
    result = {}
    for arm, model in models.items():
        x = version(shifted if arm == "shuffled_towers" else data, arm)
        delta = normalized(predict(model,x,valid)-prior, valid)
        array = np.zeros(panel["ids"].shape, dtype=np.float32)
        array[:,:TOP] = delta
        result[arm] = array
    return result


def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(14*1024**3/torch.cuda.get_device_properties(0).total_memory)
    gallery = Gallery(SimpleNamespace(root=args.root, out=args.fit))
    towers = {}
    for arm in ARMS:
        state = torch.load(args.fit/f"{arm}.pt", map_location="cpu", weights_only=True)
        net = Model(arm)
        net.load_state_dict(state["state"])
        towers[arm] = net.cuda().eval()
    q = cpu_load(args.root/"nn/out_v2/q_holdout.npy")
    with np.load(args.root/"proc/holdout.npz") as h:
        donor = h["pl"]
    fit_rows = np.arange(70000,80000)
    other = np.r_[np.arange(10000),np.arange(62000,70000)]
    if np.intersect1d(donor[fit_rows],donor[other]).size:
        raise ValueError("Second-stage fit shares donors with confirmation or reports")
    frame = read_panel(parent(args,WINDOWS["fit"]))
    if not np.array_equal(frame["rows"],fit_rows):
        raise ValueError("Expected 10,000 disjoint training groups")
    values, labels, valid = features(frame,gallery,towers,q,True)
    models, losses = cross_fit(args,frame,values,labels,valid,donor[fit_rows])
    report = {"fit_rows":[70000,80000],"fit_groups":len(np.unique(donor[fit_rows])),"candidate_width":TOP,
              "oof_log_loss":losses,"calibration":"anchor binary logit -1.35-.60*log1p(rank0); 45 depth-3 boosted trees",
              "features":list(BASE+EXTRA),"model_sha256":{a:sha(args.out/f"{a}.ubj") for a in METHODS},
              "tower_sha256":{a:sha(args.fit/f"{a}.pt") for a in ARMS},
              "parent_source":str(args.parent),"reserve_source":str(args.reserve)}
    del frame, values, labels, valid
    for key in ("dev","fixed","reserve","test"):
        if key=="test" and not report["promoted"]:
            continue
        f = read_panel(parent(args, WINDOWS[key]))
        queries = cpu_load(args.root/"nn/out_v2/q_test.npy") if key=="test" else q
        values, _, valid = features(f,gallery,towers,queries,False)
        delta = residuals(values,valid,f,models)
        if key=="dev":
            select = (f["rows"]>=62000)&(f["rows"]<63500)
            confirm = (f["rows"]>=63500)&(f["rows"]<65000)
            curve = {arm:{} for arm in METHODS}
            for arm, raw in delta.items():
                for w in WEIGHTS:
                    ranks = rerank(f,raw,w)
                    curve[arm][w] = [score(f,ranks,mask)["overall"]["score"] for mask in (select, confirm)]
            chosen = max(WEIGHTS,key=lambda w:(curve["tower_features"][w][0],-w))
            strongest = max(((a,w) for a in METHODS for w in WEIGHTS),key=lambda p:(curve[p[0]][p[1]][0],-p[1]))
            confirmed = chosen>0 and curve["tower_features"][chosen][1]>max(curve[a][chosen][1] for a in ("parent_features","shuffled_towers")) and curve["tower_features"][chosen][1]>curve["tower_features"][0.][1]
            weight = chosen or .03
            report.update(selected=[strongest[0],strongest[1]],locked_true_strength=chosen,diagnostic_weight=weight,
                          selection_rows=[62000,63500],confirmation_rows=[63500,65000],development=curve,confirmed=bool(confirmed))
            save_json(args.out/"metrics.json",report)
            print("Selected",strongest,"true strength",chosen,"confirmed",confirmed,flush=True)
            continue
        predictions = {"parent":f["final_ids"], **{a:rerank(f,raw,weight) for a,raw in delta.items()}}
        for ranks in predictions.values():
            validate_lists(f,ranks)
        if key=="test":
            report["submission_sha256"]=export(args.root,args.out/"submission.csv",f,predictions["tower_features"])
        else:
            report[key] = {a:score(f,ranks)["overall"] for a,ranks in predictions.items()}
            if key=="fixed":
                if abs(report[key]["parent"]["score"]-.2278138917706327)>1e-12:
                    raise ValueError("Unexpected fixed native checkpoint")
                report["paired"]={k:evaluate(dict(f,final_ids=predictions[k]),predictions["tower_features"],600,94113)
                                  for k in ("parent","parent_features","shuffled_towers")}
            else:
                report["promoted"]=bool(confirmed and strongest[0]=="tower_features" and all(
                    report[panel]["tower_features"]["score"]>max(report[panel][k]["score"] for k in ("parent","parent_features","shuffled_towers"))
                    for panel in ("fixed","reserve")))
        np.savez_compressed(args.out/(key+"_top50.npz"),rows=f["rows"],**predictions)
        save_json(args.out/"metrics.json",report)
        print(key,report.get(key,report.get("submission_sha256")),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--parent",type=Path,default=Path("/dev/shm/deezer_native_sl001_round13_heads"))
    p.add_argument("--reserve",type=Path,default=Path("/dev/shm/deezer_native_aligned_reserve_r13/reserve_65000_70000.npz"))
    p.add_argument("--fit",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
