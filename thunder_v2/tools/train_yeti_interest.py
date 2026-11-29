"""Compare YetiRank, a symmetric pointwise tree ranker, and LambdaMART."""

import argparse
import json
from pathlib import Path
from time import monotonic

import catboost as cb
import numpy as np
import xgboost as xgb

from bag_wider_interest import prepare, scenario_weights
from cache_interest_width_heads import digest, update_manifest
from train_dart_interest import CatalogStore, Predictor, compare, publish
from train_harmonic_lambdamart import FIT_WINDOWS
from train_union_scale import WIDE_WIDTHS


ARMS = ("lambdamart", "cat_pointwise", "yeti")
MODEL_FILES = {"lambdamart": "lambdamart.ubj", "cat_pointwise": "cat_pointwise.cbm", "yeti": "yeti.cbm"}
SEED = 68173
WHEEL_SHA = "b28f763776e62f50da90dddf73b36399583295032667a7e46fc5c1f2593eb80f"


class CatPredictor:
    def __init__(self, model, threads):
        self.model = model
        self.threads = threads

    def inplace_predict(self, features):
        return self.model.predict(features, thread_count=self.threads)


def fit(args):
    start = monotonic()
    store = CatalogStore(args.root, args.catalog_limit)
    source = np.concatenate([np.arange(a, b) for a, b in FIT_WINDOWS])
    rows = np.sort(np.random.default_rng(SEED).choice(source, args.fit, replace=False))
    features, labels, group = prepare(store, rows)
    scenario = store.masks["scenario"][rows]
    hidden = np.asarray([len(store.truth(row)) for row in rows], dtype=np.int32)
    if hidden.min() <= 0 or np.min(np.bincount(group, minlength=len(rows))) < 50:
        raise ValueError("A fitting playlist has no hidden truth or fewer than 50 eligible candidates.")
    _, weights = scenario_weights(scenario, hidden)
    start_arms = monotonic()
    print(f"Prepared {len(features):,} eligible candidates across {len(rows):,} full groups in {start_arms - start:.0f}s", flush=True)
    times = {}
    xgb_parameters = dict(booster="gbtree", tree_method="hist", device=args.device, objective="rank:ndcg", eta=.065,
                          max_depth=6, max_bin=96, min_child_weight=40, reg_lambda=7., subsample=1., colsample_bytree=1.,
                          nthread=args.threads, lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=50, seed=SEED)
    matrix = xgb.QuantileDMatrix(features, label=labels, qid=group, weight=weights, max_bin=96, nthread=args.threads)
    start_arm = monotonic()
    model = xgb.train(xgb_parameters, matrix, num_boost_round=args.rounds)
    model.set_param({"device": "cpu", "nthread": args.threads})
    model.save_model(args.output / MODEL_FILES["lambdamart"])
    times["lambdamart"] = monotonic() - start_arm
    del matrix, model
    print(f"Saved matched LambdaMART after {times['lambdamart']:.1f}s of fitting", flush=True)

    train = cb.Pool(features, label=labels, group_id=group, group_weight=weights[group], thread_count=args.threads)
    del features, labels, group
    core = dict(iterations=args.rounds, depth=6, learning_rate=.065, random_seed=SEED, thread_count=args.threads,
                allow_writing_files=False, border_count=96, grow_policy="SymmetricTree", l2_leaf_reg=7.,
                bootstrap_type="No", verbose=False, metric_period=args.rounds)
    gpu = {"task_type": "GPU", "gpu_ram_part": .20}
    pointwise = core | {"loss_function": "RMSE"} | (gpu if args.device == "cuda" else {"task_type": "CPU"})
    if args.yeti_mode == "ndcg":
        yeti = core | {"loss_function": "YetiRank:mode=NDCG;top=50;permutations=2", "task_type": "CPU"}
    else:
        yeti = core | {"loss_function": "YetiRank:permutations=3"} | (gpu if args.device == "cuda" else {"task_type": "CPU"})
    for name, settings, constructor in (("cat_pointwise", pointwise, cb.CatBoostRegressor), ("yeti", yeti, cb.CatBoostRanker)):
        start_arm = monotonic()
        model = constructor(**settings)
        model.fit(train)
        model.save_model(args.output / MODEL_FILES[name])
        times[name] = monotonic() - start_arm
        print(f"Saved {name} after {times[name]:.1f}s of fitting", flush=True)
    out = args.output / "training.json"
    report = {"queries": len(rows), "candidate_rows": train.num_row(), "features": train.num_col(), "fit_seed": SEED,
              "fit_windows": FIT_WINDOWS, "full_group_widths": WIDE_WIDTHS, "rounds": args.rounds,
              "catalog_limit": args.catalog_limit, "scenario_counts": np.bincount(scenario, minlength=6).tolist(),
              "xgb_version": xgb.__version__, "catboost_version": cb.__version__, "official_catboost_wheel_sha256": WHEEL_SHA,
              "settings": {"lambdamart": xgb_parameters, "cat_pointwise": pointwise, "yeti": yeti},
              "fit_seconds": times, "seconds": monotonic() - start,
              "model_files": {name: {"path": path, "sha256": digest(args.output / path)} for name, path in MODEL_FILES.items()}}
    update_manifest(out, report)


def restore(args):
    report = json.loads((args.output / "training.json").read_text())
    if report["catalog_limit"] != args.catalog_limit or report["catboost_version"] != cb.__version__:
        raise ValueError("Catalog eligibility or actual CatBoost release differs from training.")
    for model in report["model_files"].values():
        if digest(args.output / model["path"]) != model["sha256"]:
            raise ValueError("A fitted ranker changed after recording its checksums.")
    native = xgb.Booster(model_file=str(args.output / MODEL_FILES["lambdamart"]), params={"device": "cpu", "nthread": args.threads})
    models = {"lambdamart": Predictor(native)}
    for name in ("cat_pointwise", "yeti"):
        model = cb.CatBoost()
        model.load_model(args.output / MODEL_FILES[name])
        if model.tree_count_ != report["rounds"]:
            raise ValueError("A CatBoost model has different realized capacity.")
        models[name] = CatPredictor(model, args.threads)
    if native.num_boosted_rounds() != report["rounds"]:
        raise ValueError("The conventional LambdaMART model has different realized capacity.")
    return models, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "compare", "publish"))
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--catalog-limit", type=int, required=True)
    parser.add_argument("--heads", type=Path)
    parser.add_argument("--parent-score", type=float)
    parser.add_argument("--successor", type=Path)
    parser.add_argument("--fit", type=int, default=16_000)
    parser.add_argument("--rounds", type=int, default=96)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--yeti-mode", choices=("classic", "ndcg"), default="classic")
    args = parser.parse_args()
    if not 1000 <= args.fit <= 70_000 or args.rounds < 1 or args.catalog_limit <= 50:
        parser.error("Invalid evaluation scope or fitting capacity")
    if args.mode == "fit":
        args.output.mkdir(parents=True, exist_ok=False)
        fit(args)
        return
    if args.heads is None or args.parent_score is None:
        parser.error("Scoring needs the verified parent heads and score")
    models, configuration = restore(args)
    if args.mode == "compare":
        compare(args, models, configuration, arms=ARMS, model_files=MODEL_FILES)
    else:
        if args.successor is None:
            parser.error("Publication needs a distinct successor directory")
        report = json.loads((args.output / "metrics.json").read_text())
        publish(args, models, report, model_files=MODEL_FILES)


if __name__ == "__main__":
    main()
