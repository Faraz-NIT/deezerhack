"""Estimate conditional metric denominators and assign tracks to the top 50."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.isotonic import IsotonicRegression
import xgboost as xgb

from bag_wider_interest import select_rows
from directional_sequence_control import export, read_panel, score, validate_lists
from item_effect_rerank import truth
from paired_playlist_score import evaluate as paired
from tail_ceiling import DISCOUNT, IDEAL


WIDTH = 100
GRID = (0., .08, .20, .45, .85)
ARMS = ("conditional", "shuffled", "query_only")


def slate(frame):
    rows = []
    for i, n in enumerate(frame["lengths"]):
        final = frame["final_ids"][i]
        remaining = frame["ids"][i, :n]
        unseen = remaining[~np.isin(remaining, final)]
        ids = np.r_[final, unseen][:WIDTH]
        if len(ids) != WIDTH or len(np.unique(ids)) != WIDTH:
            raise ValueError("Insufficient unique candidates in frozen ranking")
        rows.append(ids)
    return np.stack(rows)


def base_probabilities(frame):
    order = slate(frame)
    edges = np.array([0,1,2,4,7,12,18,25,34,44,55,70,85,100])
    hit = np.stack([np.isin(ids, truth(frame, i)) for i, ids in enumerate(order)])
    result = np.empty((6, WIDTH))
    for group in range(6):
        outcomes = hit[frame["scenario"] == group]
        n = len(outcomes)
        rates = np.array([(outcomes[:, a:b].sum()+1)/(n*(b-a)+2) for a,b in zip(edges[:-1], edges[1:])])
        centers = (edges[:-1]+edges[1:]-1)/2
        monotone = IsotonicRegression(increasing=False).fit_transform(centers, rates, sample_weight=np.diff(edges))
        # A strict secondary term preserves incumbent order at flat parts of the isotonic curve.
        result[group] = np.exp(np.interp(np.arange(WIDTH), centers, np.log(monotone))-.0012*np.arange(WIDTH))
    return result


class Catalog:
    def __init__(self, root):
        def load(name):
            return np.load(root/"proc"/(name+".npy"), mmap_mode="r")
        self.artist, self.album, self.pop = (load(k) for k in ("track_artist", "track_album", "track_poprank"))

    def build(self, frame, tracks):
        result = np.empty((len(tracks), WIDTH, 17), np.float32)
        for i, ids in enumerate(tracks):
            lo, hi = frame["seed_ptr"][i:i+2]
            seeds = frame["seed_idx"][lo:hi]
            x = result[i]
            x[:, 0] = frame["scenario"][i]
            x[:, 1] = len(seeds)
            x[:, 2] = np.log1p(self.pop[seeds].clip(min=0)).mean() if len(seeds) else 0
            x[:, 3] = len(np.unique(self.artist[seeds]))/max(1, len(seeds))
            x[:, 4] = len(np.unique(self.album[seeds]))/max(1, len(seeds))
            x[:, 5] = frame["near_weights"][i]
            x[:, 6] = len(np.unique(self.artist[ids[:50]]))
            x[:, 7] = len(np.unique(self.album[ids[:50]]))
            x[:, 8] = np.log1p(self.pop[ids].clip(min=0))
            x[:, 9] = np.log1p(np.arange(WIDTH))
            for c, group in ((10, self.artist), (13, self.album)):
                g, obs = group[ids], group[seeds]
                match = (g[:, None] == obs[None, :]) & (g[:, None] >= 0)
                x[:, c] = match.sum(1)
                x[:, c+1] = (g[:, None] == g[None, :50]).sum(1)*(g>=0)
                x[:, c+2] = (g==obs[-1]) & (g>=0) if len(obs) else 0
            x[:, 16] = np.isin(ids, frame["near_ids"][i])
        return result


def train(f, catalog, out):
    tracks = slate(f)
    x = catalog.build(f, tracks)
    hidden = [truth(f, i) for i in range(len(tracks))]
    hit = np.stack([np.isin(ids, t) for ids, t in zip(tracks, hidden)])
    size = np.array([len(t) for t in hidden])
    if (size==0).any():
        raise ValueError("Empty hidden label")
    targets = np.column_stack((1/IDEAL[np.minimum(size,50)], 1/size))
    perm = np.arange(len(size))
    rng = np.random.default_rng(36510)
    for s in np.unique(f["scenario"]):
        ix = np.flatnonzero(f["scenario"]==s)
        perm[ix] = rng.permutation(ix)
    models = {}
    for arm in ARMS:
        width = 8 if arm=="query_only" else x.shape[2]
        rows = np.nonzero(hit)[0]
        y = targets[perm[rows] if arm=="shuffled" else rows]
        models[arm] = []
        # Scale denominators so the training target has a numerically useful range.
        for j, scale in enumerate((10., 35.)):
            matrix = xgb.QuantileDMatrix(x[hit][:, :width], label=y[:,j]*scale, nthread=2, max_bin=64)
            model = xgb.train(dict(objective="reg:squarederror", tree_method="hist", max_bin=64, eta=.045,
                max_depth=4, nthread=2, subsample=.93, min_child_weight=50, reg_lambda=25, seed=9382+j),
                matrix, num_boost_round=120)
            model.save_model(out/f"{arm}_{j}.ubj")
            models[arm].append(model)
    return models, int(hit.sum())


def utilities(x, models, scenario):
    width = 8 if scenario=="query_only" else x.shape[2]
    rows = xgb.DMatrix(x[:,:,:width].reshape(-1, width), nthread=2)
    v = np.stack([m.predict(rows).reshape(x.shape[:2])/scale for m,scale in zip(models,(10.,35.))], axis=2)
    return np.clip(v, (1/IDEAL[50], .0001), (1.0, 1.0))


def assign(ids, moments, prior, gradient, strength):
    scale = np.maximum(moments.mean(axis=1, keepdims=True), 1e-7)
    # Interpolate expected conditional denominators toward a query-wide constant.
    # At zero strength each rank's utility is strictly increasing in parent relevance.
    scaled = scale*(moments/scale)**strength
    a = scaled[:,:,0]*prior*gradient[0]
    b = scaled[:,:,1]*prior*gradient[1]
    out = np.empty((len(ids),50), dtype=np.int32)
    for i in range(len(out)):
        _, cols = linear_sum_assignment(DISCOUNT[:,None]*a[i]+b[i], maximize=True)
        out[i] = ids[i,cols]
    return out


def run(args):
    args.output.mkdir(exist_ok=False, parents=True)
    manifest=json.loads((args.panels/"manifest.json").read_text())
    def read(name):
        return read_panel(args.panels/(name+".npz"))
    bank = read("development_70000_80000")
    base = select_rows(bank,70000,75000)
    prior = base_probabilities(base)
    h = score(base,base["final_ids"])["overall"]
    gradient = np.array([h["recall"]**2,h["ndcg"]**2])
    np.savez(args.output/"calibration.npz", probabilities=prior, gradient=gradient)
    catalog = Catalog(args.root)
    models, hits = train(select_rows(bank,75000,80000), catalog, args.output)
    def predict(frame, plans):
        ids = slate(frame)
        if np.any(ids>=manifest["metadata_count"]):
            raise ValueError("Ineligible candidate")
        x = catalog.build(frame, ids)
        output = {}
        for arm in dict.fromkeys(k[0] for k in plans):
            u = utilities(x, models[arm], arm)
            for method,strength in plans:
                if method!=arm:
                    continue
                ranked = assign(ids,u,prior[frame["scenario"]],gradient,strength)
                if (strength==0. or arm=="query_only") and not np.array_equal(ranked,ids[:,:50]):
                    raise ValueError("Constant candidate utility changed the parent")
                output[(arm,strength)] = ranked
        return output
    dev = select_rows(read("development_60000_65000"),62000,65000)
    grid = {a:{} for a in ARMS}
    for (a,w), top in predict(dev,[(a,w) for a in ARMS for w in GRID]).items():
        grid[a][w] = {part:score(dev,top,mask)["overall"]["score"] for part,mask in
            (("selection",dev["rows"]<63500),("confirmation",dev["rows"]>=63500))}
    chosen = max(((a,w) for a in ARMS for w in GRID),key=lambda key:(grid[key[0]][key[1]]["selection"],-key[1]))
    a,w = chosen
    confirmed = w>0 and grid[a][w]["confirmation"]>grid[a][0.]["confirmation"]
    fixed = read("validation")
    baseline = score(fixed,fixed["final_ids"])["overall"]
    if abs(baseline["score"]-manifest["validation_score"])>1e-12:
        raise ValueError("Wrong parent fixed score")
    sw = w or .2
    top = predict(fixed,[(name,sw) for name in ARMS])
    scores = {}
    for (name,_),ids in top.items():
        validate_lists(fixed,ids)
        scores[name] = score(fixed,ids)
    result = dict(selection=chosen, confirmed=confirmed, positive_training_examples=hits, development=grid,
                  validation=scores, matched_fixed_weight=sw, parent=baseline)
    result["promoted"] = confirmed and scores[a]["overall"]["score"]>baseline["score"]
    if result["promoted"]:
        ranked = top[chosen]
        result["paired"] = paired(fixed,ranked,600,93832)
        np.savez_compressed(args.output/"validation_top50.npz", rows=fixed["rows"], top50=ranked)
        for name in ("reserve_65000_70000","test"):
            f = read(name)
            ranked = predict(f,[chosen])[chosen]
            validate_lists(f,ranked)
            if name=="test":
                result["submission_sha256"] = export(args.root,args.output/"submission.csv",f,ranked)
            else:
                result["reserve"] = dict(parent=score(f,f["final_ids"]), selected=score(f,ranked))
    (args.output/"metrics.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(selection=chosen,confirmed=confirmed,promoted=result["promoted"],
        scores={key:v["overall"]["score"] for key,v in scores.items()})),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--panels",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    run(p.parse_args())
