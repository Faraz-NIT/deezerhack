"""Learn partially pooled scenario weights from a disjoint OOF ranker library."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit

from bag_wider_interest import select_rows
from cache_interest_width_heads import digest, ragged, replay_top50, update_manifest
from directional_sequence_control import export, read_panel, score
from export_interest_union import load_near
from publish_bag_heads import csv_digest
from select_ranker_library import Library, LIBRARY, publish, rank
from tail_ceiling import WEIGHTS
from train_dart_interest import RESERVE, frozen, validate
from train_harmonic_lambdamart import DEVELOPMENT, paired_interval
from train_neural_union import HEAD, canonical


ALL_OOF = np.r_[10_000:60_000, 80_000:110_000]
PURE_OOF = np.r_[10_000:50_000, 80_000:110_000]
MODEL_DRAWS = (("weighted", "wide", 64_000, 3117), ("joined", "wide", 32_000, 43621),
               ("harmonic_and_native", "pure", 18_000, 29303), ("tabm_and_mlp", "pure", 18_000, 41879),
               ("mart", "pure", 24_000, 41976), ("wide_parent", "wide", 48_000, 3117))
TOTAL = .15
PAIR_COUNT = 16
PAIR_SEED = 51683


def clean_rows():
    rows = ALL_OOF.copy()
    for _, pool, count, seed in MODEL_DRAWS:
        source = ALL_OOF if pool == "wide" else PURE_OOF
        observed = np.random.default_rng(seed).choice(source, count, replace=False)
        rows = np.setdiff1d(rows, observed)
    return rows[(rows < 50_000) | (rows >= 60_000)]


def fit_panel(store, rows):
    masks = store.masks
    frame = {"rows": rows, "scenario": masks["scenario"][rows], "ids": np.full((len(rows), HEAD), -1, dtype=np.int32),
             "scores": np.full((len(rows), HEAD), -np.inf), "lengths": np.empty(len(rows), dtype=np.int32)}
    # The upstream cross-encoder anchor is available on every fitting row without a fitted spectral decision.
    for i, row in enumerate(rows):
        observed = store.seeds(row)
        ids, rank_scores = store.base(row, store.ranked(row, observed), observed, False)
        if len(ids) < 50:
            raise ValueError("The fit-only cross-encoder anchor is incomplete.")
        frame["lengths"][i] = len(ids)
        frame["ids"][i, :len(ids)], frame["scores"][i, :len(ids)] = ids, rank_scores
    for name in ("hid", "seed"):
        frame[f"{name}_ptr"], frame[f"{name}_idx"] = ragged(masks[f"{name}_ptr"], masks[f"{name}_idx"], rows)
    return frame


def hard_pairs(panel, bank):
    rng = np.random.default_rng(PAIR_SEED)
    pairs, opening, scopes, relevance_weight = [], [], [], []
    hidden_ptr = panel["hid_ptr"]
    for i, (ids, scores) in enumerate(bank):
        observed = np.unique(panel["hid_idx"][hidden_ptr[i]:hidden_ptr[i + 1]])
        relevant = np.isin(ids, observed)
        ordinal = np.argsort(-scores[0], kind="stable")[:min(len(ids), 200)]
        p = ordinal[relevant[ordinal]]
        negative_window = ordinal[24:100]
        n = negative_window[~relevant[negative_window]]
        if not len(p) or not len(n):
            continue
        hit = rng.choice(p, PAIR_COUNT, replace=len(p) < PAIR_COUNT)
        miss = rng.choice(n, PAIR_COUNT, replace=len(n) < PAIR_COUNT)
        d = (scores[:, hit] - scores[:, miss]).T * 2.5
        pairs.append(d[:, 1:] - d[:, :1])
        opening.append(d[:, 0])
        scopes.append(int(panel["scenario"][i]))
        relevance_weight.append(np.clip((35. / len(observed)) ** .38, .35, 2.7))
    group = np.asarray(scopes, dtype=np.int32)
    return (np.concatenate(pairs), np.concatenate(opening), np.repeat(group, PAIR_COUNT),
            np.repeat(relevance_weight, PAIR_COUNT), np.bincount(group, minlength=len(WEIGHTS)))


def optimum(x, margin, sample, center, shrink):
    sample = sample / sample.sum()
    def objective(weights):
        gap = margin + x @ weights
        diff = weights - center
        loss = sample @ np.logaddexp(0, -gap) + shrink * (diff @ diff)
        derivative = -(sample * expit(-gap)) @ x + 2 * shrink * diff
        return loss, derivative
    conditions = {"type": "eq", "fun": lambda w: w.sum() - TOTAL, "jac": lambda w: np.ones_like(w)}
    state = minimize(objective, center, jac=True, method="SLSQP", bounds=[(0, TOTAL)] * len(center),
                     constraints=(conditions,), options={"maxiter": 120, "ftol": 1e-11})
    if not state.success or not np.isfinite(state.x).all() or abs(state.x.sum() - TOTAL) > 1e-8:
        raise ValueError(f"Scenario weight optimization failed: {state.message}")
    return np.maximum(state.x, 0.)


def fit_weights(panel, bank):
    n_sources = len(LIBRARY)
    x, margin, group, class_weight, counts = hard_pairs(panel, bank)
    if np.any(counts < 40):
        raise ValueError("Every scenario requires at least 40 true paired fitting queries.")
    natural = WEIGHTS[group] / counts[group] * class_weight
    even = np.full(n_sources, TOTAL / n_sources)
    global_fit = optimum(x, margin, natural, even, 0.)
    global_ridge = optimum(x, margin, natural, even, .30)
    individual, partial = [], []
    for code, n in enumerate(counts):
        m = group == code
        individual.append(optimum(x[m], margin[m], class_weight[m], global_fit, 0.))
        ridge = .45 * np.median(counts) / n
        partial.append(optimum(x[m], margin[m], class_weight[m], global_fit, float(ridge)))
    return {"frozen": np.zeros(n_sources), "equal": even, "global": global_fit, "global_l2": global_ridge,
            "unpooled": np.stack(individual), "pooled": np.stack(partial)}, counts


def residual_check(args, library, historical, near):
    panel = historical
    if args.residual_dev_heads:
        panel = select_rows(read_panel(args.residual_dev_heads), DEVELOPMENT[0], DEVELOPMENT[2])
        if not np.array_equal(panel["rows"], historical["rows"]):
            raise ValueError("Residual-rendered and historical parent rows differ.")
        if any(np.any(panel[key] >= args.catalog_limit) for key in ("ids", "near_ids", "final_ids")):
            raise ValueError("The residual-rendered parent contains invalid tracks.")
        if not np.array_equal(replay_top50(panel, near), panel["final_ids"]):
            raise ValueError("The residual-rendered parent is not an exact replay.")
    with np.load(args.residual_dev_predictions, allow_pickle=False) as source:
        rows = source["rows"]
        aligned = np.searchsorted(rows, panel["rows"])
        if aligned.max() >= len(rows) or not np.array_equal(rows[aligned], panel["rows"]):
            raise ValueError("Fresh residual scores do not align with the original development rows.")
        ids, scores = source["ids"][aligned], source["scores"][aligned]
    base = []
    for row, tracks, values in zip(panel["rows"], ids, scores, strict=True):
        keep = tracks < args.catalog_limit
        base.append(canonical(tracks[keep], values[keep], library.store.seeds(row), HEAD))
    if any(len(ids) < 50 for ids, _ in base):
        raise ValueError("A residual anchor lacks enough legal candidates.")
    aligned_bank = library.build(panel, original=False, base_override=base)
    proposed = rank(panel, aligned_bank, near, np.full(len(LIBRARY), .25 / len(LIBRARY)))
    validate(args, panel, proposed)
    first = panel["rows"] < DEVELOPMENT[1]
    return {"used_for_selection": False, "uniform_shrinkage": .25, "prospective_parent_rerendered": bool(args.residual_dev_heads),
            "residual_raw_sha256": digest(args.residual_dev_predictions),
            "parent_panel_sha256": digest(args.residual_dev_heads) if args.residual_dev_heads else None,
            "baseline": [score(panel, panel["final_ids"], m) for m in (first, ~first)],
            "uniform": [score(panel, proposed, m) for m in (first, ~first)]}


def compare(args, library, near, manifest):
    start = monotonic()
    rows = clean_rows()
    panel = fit_panel(library.store, rows)
    bank = library.build(panel, original=False)
    weights, counts = fit_weights(panel, bank)
    del bank
    fit_info = {"queries": len(rows), "pairable_queries_by_scenario": counts.tolist(), "paired_queries": int(counts.sum()),
                "row_sha256": sha256(np.asarray(rows, dtype="<i8").tobytes()).hexdigest(), "model_draws": MODEL_DRAWS,
                "excluded_anchor_fit_and_residual_selection": [50_000, 60_000], "pair_seed": PAIR_SEED, "pairs_per_query": PAIR_COUNT,
                "pair_loss": "Convex hard-pair logistic likelihood, with identical total corrective weight across arms.",
                "total": TOTAL, "global_l2": .30, "pooled_shrink": .45,
                "fit_anchor": "Upstream v3 cross-encoder scored independently of all six constituent rankers and later spectral fit-selection rows."}
    output = args.output / "metrics.json"
    record = {"parent_heads": str(args.heads), "parent_score": args.parent_score, "model_order": LIBRARY,
              "fit": fit_info, "selection_rows": list(DEVELOPMENT[:2]), "confirmation_rows": list(DEVELOPMENT[1:]),
              "weights": {name: vector.tolist() for name, vector in weights.items()},
              "models": {str(file): digest(file) for file in library.dependencies()},
              "validation_provenance": "Exact saved spectral scores are used for selection, confirmation and evaluation. The two development partitions were not used to fit these weights and may have been reused by earlier ancestors."}
    update_manifest(output, record)
    print(json.dumps({"fit_groups": int(counts.sum()), "scenario_paired": counts.tolist(), "pooled": record["weights"]["pooled"]}), flush=True)
    dev = select_rows(frozen(args, "development_60000_65000.npz", manifest, near), DEVELOPMENT[0], DEVELOPMENT[2])
    dev_bank = library.build(dev, original=False)
    split = dev["rows"] < DEVELOPMENT[1]
    metrics = {arm: [score(dev, ranked, sample) for sample in (split, ~split)]
               for arm, vector in weights.items() for ranked in (rank(dev, dev_bank, near, vector),)}
    del dev_bank
    winner = max(weights, key=lambda arm: (metrics[arm][0]["overall"]["score"], arm == "frozen"))
    confirm = winner != "frozen" and metrics[winner][1]["overall"]["score"] > metrics["frozen"][1]["overall"]["score"]
    record.update(selected=winner, confirmed=confirm, development=metrics)
    update_manifest(output, record)
    print(f"Development choice {winner}, confirmed {confirm}", flush=True)
    if args.residual_dev_predictions:
        record["residual_uniform_diagnostic"] = residual_check(args, library, dev, near)
        update_manifest(output, record)
    fixed = frozen(args, "validation.npz", manifest, near)
    fixed_bank = library.build(fixed, original=True)
    validate_all = {arm: rank(fixed, fixed_bank, near, w) for arm, w in weights.items()}
    for pred in validate_all.values():
        validate(args, fixed, pred)
    fixed_scores = {arm: score(fixed, ranks) for arm, ranks in validate_all.items()}
    if abs(fixed_scores["frozen"]["overall"]["score"] - args.parent_score) > 1e-12:
        raise ValueError("The spectral parent fixed validation score did not replay.")
    record["validation"] = fixed_scores
    record["promoted"] = bool(confirm and fixed_scores[winner]["overall"]["score"] > args.parent_score)
    record["paired_score_delta_bootstrap"] = {arm: paired_interval(fixed, validate_all["frozen"], pred)
                                               for arm, pred in validate_all.items() if arm != "frozen"}
    record["seconds"] = monotonic() - start
    np.savez_compressed(args.output / "validation_top50.npz", rows=fixed["rows"], **validate_all)
    update_manifest(output, record)
    print(json.dumps({name: case["overall"] for name, case in fixed_scores.items()}), flush=True)
    del fixed_bank
    if RESERVE in manifest["files"]:
        reserve = frozen(args, RESERVE, manifest, near)
        reserve_bank = library.build(reserve, original=False)
        record["reserve"] = {"used_for_selection": False, "rows": [65_000, 70_000],
                             "results": {arm: score(reserve, rank(reserve, reserve_bank, near, w)) for arm, w in weights.items()}}
        update_manifest(output, record)
    if record["promoted"]:
        refreshed = json.loads((args.heads / "manifest.json").read_text())
        test = frozen(args, "test.npz", refreshed, near)
        catalog, playlists = library.test(test)
        final = rank(test, library.build(test, original=True), near, weights[winner])
        validate(args, test, final)
        path = args.output / "submission.csv"
        checksum = export(args.root, path, test, final)
        if not checksum == csv_digest(catalog, playlists, final) == digest(path):
            raise ValueError("Ensemble submission did not match metadata-valid replay.")
        record["submission_sha256"] = checksum
        update_manifest(output, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("compare", "residual", "publish"))
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--heads", type=Path, required=True)
    parser.add_argument("--parent-score", type=float, required=True)
    parser.add_argument("--catalog-limit", type=int, required=True)
    parser.add_argument("--residual-dev-predictions", type=Path)
    parser.add_argument("--residual-dev-heads", type=Path)
    parser.add_argument("--successor", type=Path)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if (args.residual_dev_heads or args.mode == "residual") and not args.residual_dev_predictions:
        parser.error("Residual-rendered parent panels need the aligned raw residual scores")
    torch.set_num_threads(args.threads)
    manifest = json.loads((args.heads / "manifest.json").read_text())
    if abs(manifest["validation_score"] - args.parent_score) > 1e-12 or manifest["metadata_count"] != args.catalog_limit:
        raise ValueError("The frozen spectral parent score or metadata count changed.")
    library, near = Library(args), load_near(args.root)
    if args.mode == "compare":
        args.output.mkdir(parents=True, exist_ok=False)
        compare(args, library, near, manifest)
    elif args.mode == "residual":
        scope = frozen(args, "development_60000_65000.npz", manifest, near)
        scope = select_rows(scope, DEVELOPMENT[0], DEVELOPMENT[2])
        output = args.output / "residual_metrics.json"
        update_manifest(output, residual_check(args, library, scope, near))
    else:
        if args.successor is None:
            parser.error("Publication requires a distinct successor directory")
        report = json.loads((args.output / "metrics.json").read_text())
        publish(args, report, library, near, manifest)


if __name__ == "__main__":
    main()
