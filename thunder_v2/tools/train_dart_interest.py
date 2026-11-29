"""Compare weighted LambdaMART with and without DART on the same wider union."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import xgboost as xgb

from bag_wider_interest import ANCHOR_MIX, prepare, ranks, scenario_weights, select_rows
from cache_interest_width_heads import digest, replay_top50, update_manifest, write_panel
from directional_sequence_control import export, read_panel, score, validate_lists
from export_interest_union import load_near
from publish_bag_heads import FILES, csv_digest, replace_heads
from scenario_union import test_store
from train_harmonic_lambdamart import DEVELOPMENT, FIT_WINDOWS, paired_interval
from train_neural_union import canonical
from train_union_scale import WIDE_WIDTHS, WideInterestStore


ARMS = ("mart", "dart")
PARENT = ("frozen", 0.)
MIXES = (.05, .12, .25, .45)
SEED = 41976
RESERVE = "reserve_65000_70000.npz"


class CatalogStore(WideInterestStore):
    def __init__(self, root, limit):
        super().__init__(root)
        self.catalog_limit = limit

    def ranked(self, row, seeds):
        result = []
        for (ids, scores), width in zip(self.sources, WIDE_WIDTHS, strict=True):
            valid = (ids[row] >= 0) & (ids[row] < self.catalog_limit)
            result.append(canonical(ids[row, valid], scores[row, valid], seeds, width))
        return result

    def base(self, row, ranked, seeds, original):
        ids, values = super().base(row, ranked, seeds, original)
        valid = ids < self.catalog_limit
        return ids[valid], values[valid]


class Predictor:
    def __init__(self, model):
        self.model = model
        self.trees = model.num_boosted_rounds()

    def inplace_predict(self, data):
        return self.model.inplace_predict(data, iteration_range=(0, self.trees))


def fit(args):
    started = monotonic()
    store = CatalogStore(args.root, args.catalog_limit)
    pool = np.concatenate([np.arange(start, stop) for start, stop in FIT_WINDOWS])
    rows = np.sort(np.random.default_rng(SEED).choice(pool, args.fit, replace=False))
    scenario = store.masks["scenario"][rows]
    hidden = np.asarray([len(store.truth(row)) for row in rows], dtype=np.int32)
    if hidden.min() <= 0:
        raise ValueError("A fitting query is missing its hidden tracks.")
    _, weight = scenario_weights(scenario, hidden)
    features, labels, qid = prepare(store, rows)
    matrix = xgb.QuantileDMatrix(features, label=labels, qid=qid, weight=weight, max_bin=96, nthread=args.threads)
    del features, labels, qid
    print(f"Prepared {matrix.num_row():,} metadata-eligible candidates in {monotonic() - started:.0f}s", flush=True)
    core = dict(booster="gbtree", tree_method="hist", device=args.device, objective="rank:ndcg", eta=.065, max_depth=6, max_bin=96,
                min_child_weight=40, reg_lambda=7., subsample=.88, colsample_bytree=.84, nthread=args.threads,
                lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=30, seed=SEED)
    drop = dict(rate_drop=.08, skip_drop=.35, normalize_type="tree", sample_type="uniform")
    settings = {"mart": core, "dart": core | drop}
    times = {}
    for arm, params in settings.items():
        before = monotonic()
        model = xgb.train(params, matrix, num_boost_round=args.rounds)
        model.set_param({"device": "cpu", "nthread": args.threads})
        model.save_model(args.output / f"{arm}.ubj")
        times[arm] = monotonic() - before
        print(f"Saved {arm} after {times[arm]:.1f}s of training", flush=True)
    report = {"queries": len(rows), "candidate_rows": matrix.num_row(), "candidate_widths": WIDE_WIDTHS,
              "features": 52, "scenario_counts": np.bincount(scenario, minlength=6).tolist(),
              "fit_windows": FIT_WINDOWS, "seed": SEED, "rounds": args.rounds, "settings": settings,
              "catalog_limit": args.catalog_limit, "upstream_mix": ANCHOR_MIX,
              "fit_seconds": times, "total_seconds": monotonic() - started}
    update_manifest(args.output / "training.json", report)


def load_arms(args):
    info = json.loads((args.output / "training.json").read_text())
    if info["catalog_limit"] != args.catalog_limit:
        raise ValueError("The fit and evaluation metadata boundaries differ.")
    models = {arm: Predictor(xgb.Booster(model_file=str(args.output / f"{arm}.ubj"),
                                        params={"device": "cpu", "nthread": args.threads})) for arm in ARMS}
    if any(model.trees != info["rounds"] for model in models.values()):
        raise ValueError("Loaded models disagree on their fixed capacity.")
    return models, info


def frozen(args, name, manifest, near):
    path = args.heads / name
    checksum = manifest["files"][name]["sha256"]
    if digest(path) != checksum:
        raise ValueError(f"Saved parent panel checksum changed for {name}.")
    panel = read_panel(path)
    for key in ("ids", "near_ids", "final_ids"):
        if np.any(panel[key] >= args.catalog_limit):
            raise ValueError(f"Parent {name} contains a non-metadata ID in {key}.")
    if not np.array_equal(replay_top50(panel, near), panel["final_ids"]):
        raise ValueError(f"Cannot reproduce both channels of the frozen parent in {name}.")
    return panel


def validate(args, panel, prediction):
    validate_lists(panel, prediction)
    if np.any(prediction >= args.catalog_limit):
        raise ValueError("Ranked output contains a track outside the official metadata catalog.")


def prepare_test(args, store, panel):
    catalog, ids, _ = test_store(args.root, store, args.threads)
    if not np.array_equal(panel["playlist_ids"], ids):
        raise ValueError("The frozen official test playlist identifiers changed.")
    return catalog, ids


def compare(args, models, info, *, arms=ARMS, make_store=CatalogStore, extra_inputs=(), model_files=None):
    started = monotonic()
    store = make_store(args.root, args.catalog_limit)
    near = load_near(args.root)
    manifest = json.loads((args.heads / "manifest.json").read_text())
    if abs(manifest["validation_score"] - args.parent_score) > 1e-12:
        raise ValueError("The saved parent score differs from the declared comparison point.")
    dev = frozen(args, "development_60000_65000.npz", manifest, near)
    dev = select_rows(dev, DEVELOPMENT[0], DEVELOPMENT[2])
    fixed = frozen(args, "validation.npz", manifest, near)
    if not np.array_equal(fixed["rows"], np.arange(10_000)) or abs(score(fixed, fixed["final_ids"])["overall"]["score"] - args.parent_score) > 1e-12:
        raise ValueError("The fixed score does not independently match the original 10,000 playlists.")

    plans = (PARENT, *((arm, amount) for arm in arms for amount in MIXES))
    predictions = ranks(store, models, dev, near, plans, original=False)
    selection = dev["rows"] < DEVELOPMENT[1]
    development = {plan: [score(dev, ranked, part)["overall"] for part in (selection, ~selection)]
                   for plan, ranked in zip(plans, predictions, strict=True)}
    selected = max(plans, key=lambda plan: (development[plan][0]["score"], -plan[1]))
    challenger = max(plans[1:], key=lambda plan: (development[plan][0]["score"], -plan[1]))
    confirmed = selected != PARENT and development[selected][1]["score"] > development[PARENT][1]["score"]
    print(f"Selected {selected}, best challenger {challenger}, confirmed {confirmed}", flush=True)
    fixed_plans = (PARENT, *((arm, challenger[1]) for arm in arms))
    top = ranks(store, models, fixed, near, fixed_plans, original=True)
    for ranked in top:
        validate(args, fixed, ranked)
    validation = {arm: score(fixed, ranked) for (arm, _), ranked in zip(fixed_plans, top, strict=True)}
    intervals = {arm: paired_interval(fixed, top[0], ranked)
                 for (arm, _), ranked in zip(fixed_plans[1:], top[1:], strict=True)}
    for i, arm in enumerate(arms, 1):
        for j in range(1, i):
            intervals[f"{arm}_minus_{arms[j - 1]}"] = paired_interval(fixed, top[j], top[i])
    promoted = bool(confirmed and validation[selected[0]]["overall"]["score"] > args.parent_score)
    report = {"parent_heads": str(args.heads), "parent_score": args.parent_score, "training": info,
              "selection_rows": list(DEVELOPMENT[:2]), "confirmation_rows": list(DEVELOPMENT[1:]),
              "validation_rows": [0, 10_000], "development": {str(key): result for key, result in development.items()},
              "selected": selected, "best_nonzero_challenger": challenger, "fixed_comparison_blend": challenger[1],
              "confirmed": confirmed, "promoted": promoted, "validation": validation,
              "paired_score_delta_bootstrap": intervals, "catalog_limit": args.catalog_limit,
              "split_note": "Fit rows are disjoint from both development and fixed evaluation. Earlier ancestor selection has reused these development slices.",
              "seconds": monotonic() - started}
    file = args.output / "metrics.json"
    np.savez_compressed(args.output / "validation_top50.npz", rows=fixed["rows"],
                        **{arm: ranked for (arm, _), ranked in zip(fixed_plans, top, strict=True)})
    update_manifest(file, report)
    print(json.dumps({key: value["overall"] for key, value in validation.items()}), flush=True)

    if RESERVE in manifest["files"]:
        reserve = frozen(args, RESERVE, manifest, near)
        predictions = ranks(store, models, reserve, near, fixed_plans, original=False)
        for ranked in predictions:
            validate(args, reserve, ranked)
        report["reserve"] = {"used_for_selection": False, "rows": [65_000, 70_000],
                             "results": {arm: score(reserve, ranked)["overall"]
                                         for (arm, _), ranked in zip(fixed_plans, predictions, strict=True)}}
        update_manifest(file, report)

    if promoted:
        manifest = json.loads((args.heads / "manifest.json").read_text())
        test = frozen(args, "test.npz", manifest, near)
        catalog, playlists = prepare_test(args, store, test)
        final = ranks(store, models, test, near, (selected,), original=True)[0]
        validate(args, test, final)
        output = args.output / "submission.csv"
        expected = csv_digest(catalog, playlists, final)
        actual = export(args.root, output, test, final)
        if not actual == expected == digest(output):
            raise ValueError("Official catalogue replay and emitted CSV checksums differ.")
        report["submission_sha256"] = actual
        update_manifest(file, report)
        if args.successor:
            publish(args, models, report, make_store=make_store, extra_inputs=extra_inputs, model_files=model_files)


def publish(args, models, report, *, make_store=CatalogStore, extra_inputs=(), model_files=None):
    if not report["promoted"] or not report.get("submission_sha256"):
        raise ValueError("Publication requires a confirmed winner and a verified submission.")
    parent_path = args.heads / "manifest.json"
    parent = json.loads(parent_path.read_text())
    if not parent["complete"]:
        raise ValueError("The successor needs all five frozen parent panels.")
    store = make_store(args.root, args.catalog_limit)
    near = load_near(args.root)
    selected = tuple(report["selected"])
    expected = report["validation"][selected[0]]["overall"]["score"]
    checksum = report["submission_sha256"]
    model = args.output / (f"{selected[0]}.ubj" if model_files is None else model_files[selected[0]])
    args.successor.mkdir(parents=True, exist_ok=False)
    path = args.successor / "manifest.json"
    manifest = {"schema_version": 1, "parent_manifest": str(parent_path), "parent_manifest_sha256": digest(parent_path),
                "catalog_limit": args.catalog_limit, "metadata_count": args.catalog_limit,
                "recipe": str(args.output / "metrics.json"), "validation_score": expected, "selected": selected,
                "test_sha256": checksum, "sparse_actions": "exact frozen parent actions", "files": {}, "complete": False,
                "attention_gate_fit_rows": [60_000, 62_000], "selection_rows": list(DEVELOPMENT[:2]),
                "confirmation_rows": list(DEVELOPMENT[1:]),
                "models": {str(file): digest(file) for file in (model, *extra_inputs)}}
    for name in FILES:
        panel = frozen(args, name, parent, near)
        is_test = name == "test.npz"
        if is_test:
            catalog, playlists = prepare_test(args, store, panel)
        heads = []
        final = ranks(store, models, panel, near, (selected,), original=is_test or name == "validation.npz", pre_near=heads)[0]
        validate(args, panel, final)
        replace_heads(panel, heads, final)
        if is_test:
            if csv_digest(catalog, playlists, final) != checksum:
                raise ValueError("Successor test does not reproduce the official CSV checksum.")
            panel["submission_sha256"] = np.asarray(checksum)
        file = args.successor / name
        metric = write_panel(file, panel, near, None if is_test else store, expected if name == "validation.npz" else None)
        manifest["files"][name] = {"rows": [int(panel["rows"][0]), int(panel["rows"][-1]) + 1],
                                   "sha256": digest(file), "score": metric, "mode": "test" if is_test else "labelled"}
        if name.startswith("reserve_"):
            manifest["files"][name]["selection_allowed"] = False
        update_manifest(path, manifest)
        print(f"Verified successor {name}", flush=True)
        if is_test:
            store = make_store(args.root, args.catalog_limit)
    manifest["complete"] = True
    update_manifest(path, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--heads", type=Path)
    parser.add_argument("--parent-score", type=float)
    parser.add_argument("--catalog-limit", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--successor", type=Path)
    parser.add_argument("--fit", type=int, default=24_000)
    parser.add_argument("--rounds", type=int, default=96)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("mode", choices=("fit", "compare", "publish"))
    args = parser.parse_args()
    if args.catalog_limit <= 50 or not 1000 <= args.fit <= 70_000 or args.rounds < 1:
        parser.error("Invalid metadata count or fit dimensions")
    if args.mode == "fit":
        args.output.mkdir(parents=True, exist_ok=False)
        fit(args)
        return
    if not args.heads or args.parent_score is None:
        parser.error("The held-out run needs the frozen parent cache and score")
    models, info = load_arms(args)
    if args.mode == "compare":
        compare(args, models, info)
    else:
        if not args.successor:
            parser.error("Publication needs a separate successor output directory")
        publish(args, models, json.loads((args.output / "metrics.json").read_text()))


if __name__ == "__main__":
    main()
