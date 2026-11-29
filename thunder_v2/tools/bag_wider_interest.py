"""Compare larger-fit, scenario-weighted and query-bootstrap LambdaMART rankers."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import xgboost as xgb

from cache_interest_width_heads import EXPECTED, replay_top50
from directional_sequence_control import export, read_panel, score, validate_lists
from export_interest_union import load_near
from scenario_union import dense_blend, test_store
from tail_ceiling import WEIGHTS
from train_neural_union import HEAD, build, canonical
from train_union_scale import FIT, WIDE_WIDTHS, WideInterestStore


FAMILY = ("larger_fit", "weighted", "bagged_weighted")
PARTS = (.25, .50, .75, 1.)
PLANS = (("frozen", 0.), *((arm, strength) for arm in FAMILY for strength in PARTS))
DEVELOPMENT_START = 62_000
SPLIT = 63_500
DEVELOPMENT_END = 65_000
ANCHOR_MIX = .85
SEED = 3117


def prepare(store, rows):
    """Aggregate once in RAM, avoiding a second full copy and avoiding spill files."""
    limit = len(rows) * sum(WIDE_WIDTHS)
    features = np.empty((limit, 52), dtype=np.float32)
    labels = np.empty(limit, dtype=np.uint8)
    qid = np.empty(limit, dtype=np.int32)
    used = 0
    started = monotonic()
    for start in range(0, len(rows), 600):
        block = rows[start:start + 600]
        frame, _, truth, offsets = build(store, block, targets=True)
        end = used + len(frame)
        if end > limit or frame.shape[1] != 52:
            raise ValueError("Unexpected dimensions for the frozen wider-interest features.")
        features[used:end] = frame
        labels[used:end] = truth
        qid[used:end] = np.repeat(np.arange(start, start + len(block), dtype=np.int32), np.diff(offsets))
        used = end
        if (start // 600 + 1) % 10 == 0:
            print(f"Prepared {min(start + len(block), len(rows)):,}/{len(rows):,} groups in {monotonic() - started:.0f}s", flush=True)
    return features[:used], labels[:used], qid[:used]


def scenario_weights(scenarios, hidden):
    basic = np.clip((35 / hidden) ** .38, .35, 2.7)
    observed = np.bincount(scenarios, minlength=6) / len(scenarios)
    if (observed == 0).any():
        raise ValueError("Every scored scenario needs training groups.")
    weighted = basic * (WEIGHTS / observed)[scenarios]
    return basic, weighted * (basic.mean() / weighted.mean())


def bootstrap_counts(scenarios, seed):
    rng = np.random.default_rng(seed)
    counts = np.zeros(len(scenarios), dtype=np.int32)
    for code in range(6):
        indices = np.flatnonzero(scenarios == code)
        counts[indices] = np.bincount(rng.integers(0, len(indices), len(indices)), minlength=len(indices))
    if counts.sum() != len(scenarios):
        raise ValueError("Unexpected bootstrap sample size.")
    return counts


def fit_arms(args, store, rows):
    start = monotonic()
    scenarios = store.masks["scenario"][rows]
    hidden = np.diff(store.masks["hid_ptr"])[rows]
    plain_weight, weighted = scenario_weights(scenarios, hidden)
    boot_seeds = (31171, 31172)
    bootstrapped = [bootstrap_counts(scenarios, seed) for seed in boot_seeds]
    schemes = [("larger_fit", plain_weight), ("weighted", weighted)]
    for seed, counts in zip(boot_seeds, bootstrapped, strict=True):
        sampled = weighted * counts
        schemes.append((f"bootstrap_{seed}", sampled * (plain_weight.mean() / sampled.mean())))
    numeric, labels, qid = prepare(store, rows)
    matrix = xgb.QuantileDMatrix(numeric, label=labels, qid=qid, weight=plain_weight,
                                 max_bin=96, nthread=args.threads)
    del numeric, labels, qid
    print(f"Built shared 96-bin matrix for {matrix.num_row():,} candidate rows in {monotonic() - start:.0f}s", flush=True)
    settings = dict(tree_method="hist", objective="rank:ndcg", device=args.device, eta=.065, max_depth=6,
                    min_child_weight=40, max_bin=96, nthread=args.threads, reg_lambda=7., subsample=.88,
                    colsample_bytree=.84, lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=30, seed=SEED)
    models = {}
    for name, weight in schemes:
        if len(weight) != len(rows) or not np.isfinite(weight).all() or weight.min() < 0:
            raise ValueError("A ranking arm supplied invalid query weights.")
        matrix.set_weight(weight)
        model = xgb.train(settings, matrix, num_boost_round=args.rounds)
        model.set_param({"device": "cpu", "nthread": args.threads})
        model.save_model(args.output / f"{name}.ubj")
        models[name] = model
        print(f"Fitted {name} in {monotonic() - start:.0f}s elapsed", flush=True)
    fit_info = {"playlists": len(rows), "unique_bootstrap_groups": [int(np.count_nonzero(a)) for a in bootstrapped],
                "bootstrap_seeds": boot_seeds, "candidate_rows": matrix.num_row(), "scenario_training_counts": np.bincount(scenarios, minlength=6).tolist(),
                "training_windows": [[10_000, 60_000], [80_000, 110_000]], "rounds": args.rounds}
    return models, fit_info


def select_rows(panel, start, stop):
    rows = panel["rows"]
    begin, end = np.searchsorted(rows, [start, stop])
    if not np.array_equal(rows[begin:end], np.arange(start, stop)):
        raise ValueError("Held-out development cache does not contain the requested rows.")
    ragged = {f"{head}_{tail}" for head in ("seed", "hid") for tail in ("idx", "ptr")}
    output = {key: value[begin:end] if value.ndim and len(value) == len(rows) else value
              for key, value in panel.items() if key not in ragged}
    for name in ("seed", "hid"):
        offsets = panel[f"{name}_ptr"][begin:end + 1]
        output[f"{name}_idx"] = panel[f"{name}_idx"][offsets[0]:offsets[-1]]
        output[f"{name}_ptr"] = offsets - offsets[0]
    return output


def ranks(store, models, panel, near, plans, *, original, pre_near=None):
    rows = panel["rows"]
    result = np.empty((len(plans), len(rows), 50), dtype=np.int32)
    arms = {case for case, _ in plans if case != "frozen"}
    if pre_near is not None and (len(plans) != 1 or len(arms) != 1):
        raise ValueError("Successor head capture requires one selected non-frozen plan.")
    if not arms:
        result[:] = panel["final_ids"]
        return result
    need = set(arms)
    if "bagged_weighted" in need:
        need.remove("bagged_weighted")
        need.update(("bootstrap_31171", "bootstrap_31172"))
    started = monotonic()
    for start in range(0, len(rows), 256):
        block = rows[start:start + 256]
        frame, candidates, _, ptr = build(store, block)
        predictions = {name: models[name].inplace_predict(frame) for name in sorted(need)}
        if "bagged_weighted" in arms:
            predictions["bagged_weighted"] = (predictions["bootstrap_31171"] + predictions["bootstrap_31172"]) * .5
        for local, row in enumerate(block):
            i = start + local
            length = panel["lengths"][i]
            parent = panel["ids"][i, :length], panel["scores"][i, :length]
            seeds = store.seeds(row)
            prior = store.base(row, store.ranked(row, seeds), seeds, original)
            variants = {name: dense_blend(prior, canonical(candidates[local], predictions[name][ptr[local]:ptr[local + 1]],
                                                           seeds, HEAD), ANCHOR_MIX) for name in sorted(arms)}
            active = panel["near_ids"][i] >= 0
            near_ids, near_scores = panel["near_ids"][i, active], panel["near_scores"][i, active]
            weight = panel["near_weights"][i]
            for j, (arm, blend) in enumerate(plans):
                if arm == "frozen":
                    result[j, i] = panel["final_ids"][i]
                    continue
                ids, values = dense_blend(parent, variants[arm], blend)
                if pre_near is not None:
                    pre_near.append((ids, values))
                if weight:
                    ids = near.rank_candidates(ids, values, near_ids, near_scores, [weight])[0]
                result[j, i] = ids[:50]
        if start and (start // 256 + 1) % 10 == 0:
            print(f"Scored {min(start + len(block), len(rows)):,}/{len(rows):,} heads in {monotonic() - started:.0f}s", flush=True)
    return result


def run(args):
    began = monotonic()
    near = load_near(args.root)
    development = select_rows(read_panel(args.heads / "development_60000_65000.npz"), DEVELOPMENT_START, DEVELOPMENT_END)
    validation = read_panel(args.heads / "validation.npz")
    for panel, scope in ((development, (DEVELOPMENT_START, DEVELOPMENT_END)), (validation, (0, 10_000))):
        if not np.array_equal(panel["rows"], np.arange(*scope)) or not np.array_equal(replay_top50(panel, near), panel["final_ids"]):
            raise ValueError("Frozen candidate ranks or row identifiers changed.")
    fixed = score(validation, validation["final_ids"])["overall"]
    if abs(fixed["score"] - args.expected_score) > 1e-12:
        raise ValueError(f"Fixed cache has score {fixed['score']:.15f}; expected {args.expected_score:.15f}.")
    args.output.mkdir(parents=True, exist_ok=False)
    store = WideInterestStore(args.root)
    rows = np.sort(np.random.default_rng(SEED).choice(FIT, args.fit, replace=False))
    models, fit_info = fit_arms(args, store, rows)
    tune = ranks(store, models, development, near, PLANS, original=False)
    selection = development["rows"] < SPLIT
    pick_score = [score(development, prediction, selection)["overall"] for prediction in tune]
    check_score = [score(development, prediction, ~selection)["overall"] for prediction in tune]
    choice = max(range(len(PLANS)), key=lambda i: (pick_score[i]["score"], -i))
    actual = choice if choice and check_score[choice]["score"] > check_score[0]["score"] else 0
    selected = PLANS[actual]
    print(f"Development picked {PLANS[choice]}; after confirmation froze {selected}", flush=True)
    # Single fixed pass also keeps the matched larger-fit control and weighted arm at this mix.
    plans = tuple(dict.fromkeys((PLANS[0], *((family, selected[1]) for family in FAMILY if actual), selected)))
    evaluated = ranks(store, models, validation, near, plans, original=True)
    check = evaluated[plans.index(selected)]
    validate_lists(validation, check)
    validation_metrics = {str(plan): score(validation, prediction) for plan, prediction in zip(plans, evaluated, strict=True)}
    alternative = validation_metrics[str(selected)]["overall"]
    promotion = bool(actual and alternative["score"] > max(args.expected_score, args.promote_threshold))
    result = {"fit": fit_info, "candidate_mixture": ANCHOR_MIX, "selection_rows": [DEVELOPMENT_START, SPLIT],
              "confirmation_rows": [SPLIT, DEVELOPMENT_END], "validation_rows": [0, 10_000], "base_score": fixed["score"],
              "selection_winner": PLANS[choice], "selected": selected, "promoted": promotion,
              "development": {str(plan): {"selection": p, "confirmation": c} for plan, p, c in zip(PLANS, pick_score, check_score, strict=True)},
              "validation": validation_metrics, "seconds": monotonic() - began}
    np.savez_compressed(args.output / "validation_top50.npz", rows=validation["rows"], reference=validation["final_ids"], selected=check)
    print(json.dumps({"baseline": fixed, "challenger": alternative, "promoted": promotion}), flush=True)
    report_path = args.output / "metrics.json"
    report_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    reserve_path = args.heads / "reserve_65000_70000.npz"
    if actual and reserve_path.is_file():
        reserve = read_panel(reserve_path)
        if not np.array_equal(reserve["rows"], np.arange(65_000, 70_000)):
            raise ValueError("The auxiliary reserve rows changed.")
        auxiliary = ranks(store, models, reserve, near, (selected,), original=False)[0]
        result["auxiliary_reserve"] = {"rows": [65_000, 70_000], "used_for_selection": False,
                                        "baseline": score(reserve, reserve["final_ids"])["overall"],
                                        "selected": score(reserve, auxiliary)["overall"]}
    if promotion:
        test = read_panel(args.heads / "test.npz")
        _, playlists, _ = test_store(args.root, store, args.threads)
        if not np.array_equal(test["rows"], np.arange(len(playlists))) or not np.array_equal(test["playlist_ids"], playlists):
            raise ValueError("Test cache does not align with the official scenario preparation.")
        candidate = ranks(store, models, test, near, (selected,), original=True)[0]
        validate_lists(test, candidate)
        result["submission_sha256"] = export(args.root, args.output / "submission.csv", test, candidate)
    report_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--heads", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit", type=int, default=64_000)
    parser.add_argument("--rounds", type=int, default=210)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--expected-score", type=float, default=EXPECTED)
    parser.add_argument("--promote-threshold", type=float, default=EXPECTED)
    args = parser.parse_args()
    if not 1000 <= args.fit <= len(FIT) or args.rounds < 1:
        parser.error("Use a valid out-of-fold sample size and a positive tree count.")
    run(args)


if __name__ == "__main__":
    main()
