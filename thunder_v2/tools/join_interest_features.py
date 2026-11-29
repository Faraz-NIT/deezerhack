"""Fit the wider playlist ranker with ID-aligned features from the 600-track shortlist."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import xgboost as xgb

from bag_wider_interest import ranks, scenario_weights, select_rows
from cache_interest_width_heads import replay_top50
from directional_sequence_control import export, read_panel, score, validate_lists
from export_interest_union import load_near
from publish_bag_heads import FILES, csv_digest, digest, replace_heads, update_manifest, write_panel
from scenario_union import test_store
from train_neural_union import build
from train_union_scale import FIT, WIDE_WIDTHS, WideInterestStore


# Fixed from the older booster's feature usage and the source definitions.
# PRF has restricted out-of-fold coverage and is deliberately omitted.
BLOCKS = {
    "X": ("knnL_rank", "fwdonly_rank", "qf0", "seed_nalb_frac", "alb_n", "alb_cov",
          "fwd_rank", "qf4", "alb_last", "knnA_sc", "mpos", "title_sc", "knnC_sc", "sym_sc"),
    "seqsc": ("x_meta", "x_fwdonly_rel", "x_meta_rel", "x_fwd_rel", "x_sym"),
    "xenc2": ("xenc2_z", "xenc2_logit"),
    "xenc": ("xenc_logit", "xenc_z"),
    "cooc": ("co_cos_med", "co_cos_mean", "co_cos_last3", "co_psc_mean", "co_nz_frac"),
    "nn2": ("nn2_dot_rank", "nn2_dot", "nn2_dot_z"),
    "nn2s": ("nn2s_nsc", "nn2s_sc", "nn2s_rank"),
    "dnn": ("dnn_rank", "dnn_nsc"),
    "dhy": ("dhy_nsc", "dhy_rank"),
}
BASE_WIDTH = 52
ARMS = ("joined", "plain")
PARTS = (.12, .25, .50, .75)
PLANS = (("frozen", 0.), *((arm, w) for arm in ARMS for w in PARTS))


class JoinedStore(WideInterestStore):
    def __init__(self, root):
        super().__init__(root)
        self.root = root
        self.open_blocks("holdout")

    def open_blocks(self, split):
        self.tables = []
        shape = self.sources[0][0].shape
        for block, fields in BLOCKS.items():
            schema = "v3_features.json" if block == "X" else f"v3_{block}_features.json"
            names = json.loads((self.root / "feat" / schema).read_text())
            columns = [names.index(name) for name in fields]
            path = self.root / "feat" / f"v3_{split}_{block}.npy"
            values = np.load(path, mmap_mode="r", allow_pickle=False)
            if values.shape != (*shape, len(names)) or len(set(columns)) != len(columns):
                raise ValueError(f"Misaligned shortlist features in {path}")
            self.tables.append((values, columns))

    def features(self, ranked, seeds, row):
        ids, base = super().features(ranked, seeds, row)
        raw = self.sources[0][0][row]
        loc = np.flatnonzero(raw >= 0)
        known, first = np.unique(raw[loc], return_index=True)
        insertion = np.searchsorted(known, ids)
        hit = np.zeros(len(ids), dtype=bool)
        valid = insertion < len(known)
        hit[valid] = known[insertion[valid]] == ids[valid]
        source_row = loc[first[insertion[hit]]]
        width = sum(len(cols) for _, cols in self.tables)
        extra = np.full((len(ids), 1 + width), np.nan, dtype=np.float32)
        extra[:, 0] = hit
        at = 1
        for values, cols in self.tables:
            extra[hit, at:at + len(cols)] = values[row][source_row[:, None], cols]
            at += len(cols)
        extra[~np.isfinite(extra)] = np.nan
        return ids, np.column_stack((base, extra))


class Predictor:
    def __init__(self, booster, width):
        self.booster, self.width = booster, width

    def inplace_predict(self, values):
        return self.booster.inplace_predict(np.ascontiguousarray(values[:, :self.width]))


def fit(args, store):
    rows = np.sort(np.random.default_rng(43621).choice(FIT, args.fit, replace=False))
    width = BASE_WIDTH + 1 + sum(map(len, BLOCKS.values()))
    maximum = len(rows) * sum(WIDE_WIDTHS)
    values = np.empty((maximum, width), dtype=np.float32)
    label = np.empty(maximum, dtype=np.uint8)
    group = np.empty(maximum, dtype=np.int32)
    n = 0
    for loc in range(0, len(rows), 256):
        block = rows[loc:loc + 256]
        features, _, target, offsets = build(store, block, targets=True)
        end = n + len(features)
        values[n:end], label[n:end] = features, target
        group[n:end] = np.repeat(np.arange(loc, loc + len(block)), np.diff(offsets))
        n = end
        if loc % 4096 == 0:
            print(f"Joined {loc + len(block):,}/{len(rows):,} playlists", flush=True)
    coverage = float(values[:n, BASE_WIDTH].mean())
    field_coverage = np.zeros(width - BASE_WIDTH - 1, dtype=np.int64)
    for i in range(0, n, 32768):
        field_coverage += np.isfinite(values[i:min(i + 32768, n), BASE_WIDTH + 1:]).sum(axis=0)
    if not .05 < coverage <= 1 or np.any(field_coverage == 0):
        raise ValueError(f"Incomplete ID join (coverage {coverage}, finite counts {field_coverage})")
    _, weights = scenario_weights(store.masks["scenario"][rows], np.diff(store.masks["hid_ptr"])[rows])
    params = dict(tree_method="hist", objective="rank:ndcg", device="cuda", eta=.065, max_depth=6,
                  min_child_weight=40, max_bin=96, nthread=2, reg_lambda=7., subsample=.88,
                  colsample_bytree=.84, lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=30,
                  seed=3117)
    models = {}
    for arm, size in zip(ARMS, (width, BASE_WIDTH), strict=True):
        matrix = xgb.QuantileDMatrix(values[:n, :size], label=label[:n], qid=group[:n],
                                     weight=weights, max_bin=96, nthread=2)
        model = xgb.train(params, matrix, num_boost_round=args.rounds)
        model.set_param({"device": "cpu", "nthread": 2})
        model.save_model(args.out / f"{arm}.ubj")
        models[arm] = Predictor(model, size)
        del matrix
        print(f"Fitted {arm}: {n:,} candidate rows, {size} features", flush=True)
    info = {"fit": len(rows), "fit_seed": 43621, "candidate_rows": n, "joined_coverage": coverage,
            "features": BLOCKS, "finite_fraction": (field_coverage / n).tolist(), "rounds": args.rounds}
    return models, info


def evaluate(args):
    began = monotonic()
    parent = json.loads((args.panels / "manifest.json").read_text())
    if not parent["complete"]:
        raise ValueError("The selected parent checkpoint hasn't finished publishing.")
    near = load_near(args.root)
    store = JoinedStore(args.root)
    args.out.mkdir(parents=True, exist_ok=False)
    models, fit_info = fit(args, store)
    dev = select_rows(read_panel(args.panels / "development_60000_65000.npz"), 62000, 65000)
    trials = ranks(store, models, dev, near, PLANS, original=False)
    results = {}
    for plan, top in zip(PLANS, trials, strict=True):
        results[str(plan)] = {label: score(dev, top, select)["overall"] for label, select in
                              (("selection", dev["rows"] < 63500), ("confirmation", dev["rows"] >= 63500))}
    chosen = max((p for p in PLANS if p[0] != "plain"), key=lambda p: results[str(p)]["selection"]["score"])
    base = PLANS[0]
    control = ("plain", chosen[1]) if chosen != base else base
    def margins(label):
        return results[str(chosen)][label]["score"] - max(results[str(p)][label]["score"] for p in (base, control))
    confirmed = chosen != base and all(margins(label) > 0. for label in ("selection", "confirmation"))
    fixed = read_panel(args.panels / "validation.npz")
    if not np.array_equal(replay_top50(fixed, near), fixed["final_ids"]):
        raise ValueError("The fixed parent playlists did not replay.")
    actual = (chosen if confirmed else base)
    plans = tuple(dict.fromkeys((base, chosen, control)))
    all_top = ranks(store, models, fixed, near, plans, original=True)
    reports = {str(p): score(fixed, top) for p, top in zip(plans, all_top, strict=True)}
    if abs(reports[str(base)]["overall"]["score"] - parent["validation_score"]) > 1e-12:
        raise ValueError("Inconsistent fixed parent score.")
    for top in all_top:
        validate_lists(fixed, top)
    promoted = confirmed and reports[str(chosen)]["overall"]["score"] > max(
        reports[str(p)]["overall"]["score"] for p in (base, control))
    np.savez_compressed(args.out / "validation_top50.npz", rows=fixed["rows"], top50=all_top[plans.index(actual)],
                        proposed=all_top[plans.index(chosen)], control=all_top[plans.index(control)])
    report = dict(fit=fit_info, development=results, proposed=chosen, selected=actual, matched_control=control,
                  confirmed=confirmed, promoted=promoted, validation=reports, seconds=monotonic() - began)
    metrics = args.out / "metrics.json"
    metrics.write_text(json.dumps(report, indent=2))
    if promoted:
        reserve = read_panel(args.panels / "reserve_65000_70000.npz")
        top = ranks(store, models, reserve, near, (actual,), original=False)[0]
        report["reserve"] = {"parent": score(reserve, reserve["final_ids"]), "selected": score(reserve, top)}
        test = read_panel(args.panels / "test.npz")
        _, pl, _ = test_store(args.root, store, 2)
        store.open_blocks("test")
        if not np.array_equal(test["playlist_ids"], pl):
            raise ValueError("Test playlist alignment changed.")
        top = ranks(store, models, test, near, (actual,), original=True)[0]
        validate_lists(test, top)
        report["submission_sha256"] = export(args.root, args.out / "submission.csv", test, top)
        metrics.write_text(json.dumps(report, indent=2))
    print(json.dumps({"chosen": chosen, "confirmed": confirmed, "promoted": promoted,
                      "fixed": {k: r["overall"]["score"] for k, r in reports.items()}}), flush=True)


def select_ensemble(args):
    """Select across all trained arms by development scores, including the control."""
    previous = json.loads((args.out / "metrics.json").read_text())
    dev = previous["development"]
    base = PLANS[0]
    chosen = max(PLANS, key=lambda case: (dev[str(case)]["selection"]["score"], -case[1]))
    if chosen == base or any(dev[str(chosen)][s]["score"] <= dev[str(base)][s]["score"]
                             for s in ("selection", "confirmation")):
        print("No ensemble addition passed both development splits.", flush=True)
        return
    print(f"Locked ensemble winner {chosen} using the development grid", flush=True)
    models = {chosen[0]: xgb.Booster(model_file=str(args.out / f"{chosen[0]}.ubj"),
                                     params={"device":"cpu", "nthread":2})}
    store = WideInterestStore(args.root) if chosen[0] == "plain" else JoinedStore(args.root)
    near = load_near(args.root)
    incoming = json.loads((args.panels / "manifest.json").read_text())
    result = dict(selected=chosen, validation={}, development=dev,
                  joined_feature_effect_confirmed=previous["confirmed"], promoted=False)
    for label, file in (("reserve","reserve_65000_70000.npz"), ("validation","validation.npz")):
        p = read_panel(args.panels / file)
        predicted = ranks(store, models, p, near, (chosen,), original=label=="validation")[0]
        validate_lists(p, predicted)
        result[label] = {str(chosen):score(p, predicted), str(base):score(p, p["final_ids"])}
        if label == "validation":
            if abs(result[label][str(base)]["overall"]["score"] - incoming["validation_score"]) > 1e-12:
                raise ValueError("Wrong parent validation score")
            result["promoted"] = result[label][str(chosen)]["overall"]["score"] > incoming["validation_score"]
            np.savez_compressed(args.out / "ensemble_top50.npz", rows=p["rows"], top50=predicted)
    if result["promoted"]:
        test = read_panel(args.panels / "test.npz")
        _, playlists, _ = test_store(args.root, store, 2)
        if isinstance(store, JoinedStore):
            store.open_blocks("test")
        if not np.array_equal(playlists,test["playlist_ids"]):
            raise ValueError("Test order changed")
        actual = ranks(store, models, test, near, (chosen,), original=True)[0]
        validate_lists(test, actual)
        result["submission_sha256"] = export(args.root,args.out / "ensemble_submission.csv",test,actual)
    (args.out / "ensemble_metrics.json").write_text(json.dumps(result,indent=2))
    print(json.dumps({"winner":chosen, "promoted":result["promoted"], "metrics":result["validation"][str(chosen)]["overall"],
                      "reserve":result["reserve"][str(chosen)]["overall"]}),flush=True)


def publish(args):
    outcome = args.out / ("ensemble_metrics.json" if args.ensemble else "metrics.json")
    report = json.loads(outcome.read_text())
    if not report["promoted"] or not report.get("submission_sha256"):
        raise ValueError("Only a scored, exported successor can publish panels.")
    chosen = tuple(report["selected"])
    expected = report["validation"][str(chosen)]["overall"]["score"]
    model_file = args.out / f"{chosen[0]}.ubj"
    model = xgb.Booster(model_file=str(model_file), params={"device": "cpu", "nthread": 2})
    models = {chosen[0]: Predictor(model, model.num_features())}
    store_type = WideInterestStore if chosen[0] == "plain" else JoinedStore
    store, near = store_type(args.root), load_near(args.root)
    args.publish.mkdir(parents=True, exist_ok=False)
    manifest = dict(parent_manifest_sha256=digest(args.panels / "manifest.json"), validation_score=expected,
                    test_sha256=report["submission_sha256"], model_sha256=digest(model_file),
                    recipe_sha256=digest(outcome), complete=False, files={})
    for name in FILES:
        p = read_panel(args.panels / name)
        test = name == "test.npz"
        if test:
            catalog, pl, _ = test_store(args.root, store, 2)
            if isinstance(store, JoinedStore):
                store.open_blocks("test")
        heads = []
        top = ranks(store, models, p, near, (chosen,), original=test or name == "validation.npz", pre_near=heads)[0]
        validate_lists(p, top)
        replace_heads(p, heads, top)
        if test:
            if not np.array_equal(p["playlist_ids"], pl) or csv_digest(catalog, pl, top) != manifest["test_sha256"]:
                raise ValueError("Successor did not replay the submission.")
            p["submission_sha256"] = np.asarray(manifest["test_sha256"])
        out = args.publish / name
        value = write_panel(out, p, near, None if test else store, expected if name == "validation.npz" else None)
        manifest["files"][name] = {"sha256": digest(out), "score": value, "rows": [int(p["rows"][0]), int(p["rows"][-1]) + 1]}
        update_manifest(args.publish / "manifest.json", manifest)
        if test:
            store = store_type(args.root)
    manifest["complete"] = True
    update_manifest(args.publish / "manifest.json", manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    p.add_argument("--panels", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fit", type=int, default=32000)
    p.add_argument("--rounds", type=int, default=200)
    p.add_argument("--publish", type=Path)
    p.add_argument("--ensemble", action="store_true", help="Evaluate the selection winner across both arms, or publish it.")
    args = p.parse_args()
    if args.publish:
        publish(args)
    elif args.ensemble:
        select_ensemble(args)
    else:
        evaluate(args)
        select_ensemble(args)
