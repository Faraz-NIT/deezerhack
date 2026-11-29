"""Test lyric-topic similarity on a frozen set of eligible playlist continuation candidates."""

import argparse
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from artist_mass_ranker import rank_priors
from bag_wider_interest import select_rows
from directional_sequence_control import export, read_panel, score, validate_lists
from item_effect_rerank import rerank, truth
from signed_artist_interactions import offsets


ARMS = ("availability", "lyric", "shuffled")
GRID = (0., .02, .06, .12, .24)


class LyricFeatures:
    def __init__(self, source, root, limit):
        with np.load(source, allow_pickle=False) as saved:
            ids, data = saved["ids"], saved["vectors"].astype(np.float32)
            if saved["cap"].item() != limit or np.any(np.diff(ids) <= 0) or ids[-1] >= limit:
                raise ValueError("Lyric features and metadata catalog differ")
        self.lookup = np.full(len(np.load(root/"proc/track_artist.npy", mmap_mode="r")), -1, dtype=np.int32)
        self.lookup[ids] = np.arange(len(ids))
        data /= np.maximum(np.linalg.norm(data, axis=1, keepdims=True), 1e-7)
        self.vectors = data
        rank = np.asarray(np.load(root/"proc/track_poprank.npy", mmap_mode="r")[ids], dtype=np.float64)
        strata = np.floor(2*np.log2(1+np.maximum(0., rank))).astype(np.int32)
        rng = np.random.default_rng(746920)
        self.shuffle = np.arange(len(ids), dtype=np.int32)
        for group in np.unique(strata):
            subset = np.flatnonzero(strata == group)
            self.shuffle[subset] = rng.permutation(subset)

    def build(self, frame):
        # The common control sees availability; the matched shuffled arm preserves missing values and popularity.
        pieces = []
        for row, n in enumerate(frame["lengths"]):
            ids = self.lookup[frame["ids"][row, :n]]
            a, b = frame["seed_ptr"][row:row+2]
            seeds = self.lookup[frame["seed_idx"][a:b]]
            ok = ids >= 0
            usable = seeds[seeds >= 0]
            x = np.zeros((n, 15), dtype=np.float32)
            if len(usable):
                ranks = np.arange(n)
                score_values = frame["scores"][row, :n]
                x[:, 0] = np.log1p(ranks)
                x[:, 1] = (score_values-score_values[0])/max(1e-5, score_values[0]-score_values[49])
                x[:, 2:7] = np.column_stack((np.full(n, frame["scenario"][row]), ok,
                    np.full(n, len(usable)/len(seeds)), np.full(n, np.log1p(len(usable))), np.full(n, ok.mean())))
                if ok.any():
                    for start, shuffled in ((7, False), (11, True)):
                        idx, anchors = ids[ok], usable
                        if shuffled:
                            idx, anchors = self.shuffle[idx], self.shuffle[anchors]
                        match = self.vectors[idx] @ self.vectors[anchors].T
                        x[ok, start:start+4] = np.column_stack((match.mean(1), match.max(1),
                            np.mean(match**2, axis=1), match[:, -1] if frame["scenario"][row] != 5 else match.mean(1)))
            pieces.append(x)
        return np.concatenate(pieces)


def input_columns(x, name):
    if name == "availability":
        return x[:, :7]
    return np.column_stack((x[:, :7], x[:, 7:11] if name == "lyric" else x[:, 11:15]))


def corrections(frame, extractor, prior, models):
    x = extractor.build(frame)
    use = x[:, 5] > 0
    margin = offsets(frame, prior)
    ok = frame["ids"] >= 0
    if ok.sum() != len(x):
        raise ValueError("Invalid padded panel")
    output = {}
    for arm, model in models.items():
        pred = np.zeros(len(x), dtype=np.float32)
        batch = xgb.DMatrix(input_columns(x[use], arm), base_margin=margin[use], nthread=2)
        pred[use] = (model.predict(batch, output_margin=True) - margin[use]).clip(-1.3, 1.3)
        delta = np.zeros(frame["ids"].shape, dtype=np.float32)
        delta[ok] = pred
        output[arm] = delta
    return output


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    parent = json.loads((args.panels/"manifest.json").read_text())
    limit = parent["metadata_count"]
    if not parent["complete"]:
        raise ValueError("Parent panels are incomplete")
    features = LyricFeatures(args.vectors, args.root, limit)
    def read(name):
        return read_panel(args.panels/(name+".npz"))
    data = read("development_70000_80000")
    prior = rank_priors(select_rows(data, 70000, 75000))
    fit = select_rows(data, 75000, 80000)
    x = features.build(fit)
    use = x[:, 5] > 0
    y = np.concatenate([np.isin(fit["ids"][i, :n], truth(fit, i)) for i, n in enumerate(fit["lengths"])])
    margin = offsets(fit, prior)[use]
    weight = np.repeat(np.clip((35/np.diff(fit["hid_ptr"]))**.35, .35, 2.7), fit["lengths"])[use]
    models = {}
    for arm in ARMS:
        mat = xgb.QuantileDMatrix(input_columns(x[use], arm), label=y[use], base_margin=margin,
                                  weight=weight, max_bin=64, nthread=2)
        models[arm] = xgb.train(dict(objective="binary:logistic", tree_method="hist", eta=.045,
            max_depth=4, min_child_weight=40, reg_lambda=15., subsample=.92, max_bin=64,
            nthread=2, seed=41593), mat, num_boost_round=110)
        models[arm].save_model(args.output/(arm+".ubj"))
    np.save(args.output/"rank_priors.npy", prior)
    dev = select_rows(read("development_60000_65000"), 62000, 65000)
    delta = corrections(dev, features, prior, models)
    grid = {}
    for arm in ARMS:
        grid[arm] = {}
        for w in GRID:
            top = rerank(dev, delta[arm], w)
            grid[arm][w] = {label: score(dev, top, span)["overall"]["score"] for label, span in
                (("selection", dev["rows"]<63500), ("confirmation", dev["rows"]>=63500))}
    winner = max(((a,w) for a in ARMS for w in GRID), key=lambda z:(grid[z[0]][z[1]]["selection"],-z[1]))
    arm, strength = winner
    confirmed = strength>0 and grid[arm][strength]["confirmation"]>grid[arm][0.]["confirmation"]
    fixed = read("validation")
    delta = corrections(fixed, features, prior, models)
    diagnostic = strength or .06
    result = dict(selection=winner, confirmation=confirmed, grid=grid, diagnostic_strength=diagnostic,
                  active_fit_rows=int(use.sum()), fit_examples=int(len(y)), validation={})
    parent_score = score(fixed, fixed["final_ids"])["overall"]["score"]
    if abs(parent_score-parent["validation_score"])>1e-12:
        raise ValueError("Incorrect frozen baseline")
    result["parent_score"] = parent_score
    for name in ARMS:
        top = rerank(fixed, delta[name], diagnostic)
        validate_lists(fixed, top)
        result["validation"][name] = score(fixed, top)
    promoted = confirmed and result["validation"][arm]["overall"]["score"]>parent_score
    result["promoted"] = promoted
    if promoted:
        np.savez_compressed(args.output/"validation_top50.npz", rows=fixed["rows"], top50=rerank(fixed,delta[arm],strength))
        for name in ("reserve_65000_70000", "test"):
            frame = read(name)
            correction = corrections(frame, features, prior, {arm:models[arm]})[arm]
            ranked = rerank(frame, correction, strength)
            validate_lists(frame, ranked)
            if np.any(ranked>=limit):
                raise ValueError("Prediction outside official catalog")
            if name=="test":
                result["submission_sha256"] = export(args.root, args.output/"submission.csv", frame, ranked)
            else:
                result["reserve"] = dict(parent=score(frame,frame["final_ids"]), selected=score(frame,ranked))
    (args.output/"metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(dict(selected=winner, confirmed=confirmed, promoted=promoted,
        scores={a: result["validation"][a]["overall"]["score"] for a in ARMS})), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home()/"dz")
    p.add_argument("--panels", type=Path, required=True)
    p.add_argument("--vectors", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
