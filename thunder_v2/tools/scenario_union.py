"""Calibrate a scenario ensemble of the frozen neural union and playlist matches."""

import argparse
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import xgboost as xgb

from replay_v3t3 import complete_predictions, load_seed_arrays, read_song_ids, valid_id, write_csv
from tail_ceiling import DISCOUNT, IDEAL, SCENARIOS, load, score, summarize
from thunder_residual import score_test
from train_neural_union import BASE_PATH, HEAD, Store, build, canonical, head_scores


NEURAL_WEIGHTS = (0.35, 0.50, 0.70, 0.85, 1.0)
CHALLENGERS = tuple((weight, sparse) for weight in NEURAL_WEIGHTS for sparse in (False, True))
REFERENCE = (0.70, False)
ARCHIVE = 0.22571674711265
DEV = np.arange(70_000, 80_000)
VAL = np.arange(10_000)
SOURCE = "experiment_parallel/goal026/neural/dense-union"
NEIGHBOR = "experiment_parallel/goal026/retrieval"


def dense_blend(base, other, weight):
    if weight == 1:
        return other
    a, s = base
    b, t = other
    ids, loc = np.unique(np.r_[a, b], return_inverse=True)
    left, right = np.zeros(len(ids)), np.zeros(len(ids))
    left[loc[:len(a)]] = head_scores(s)
    right[loc[len(a):]] = head_scores(t)
    priority = np.full(len(ids), 2 * HEAD, dtype=np.int32)
    priority[loc[len(a):]] = HEAD + np.arange(len(b))
    priority[loc[:len(a)]] = np.arange(len(a))
    values = (1 - weight) * left + weight * right
    order = np.lexsort((priority, -values))
    return ids[order], values[order]


def predictions(store, model, rows, *, use_checkpoint, trees=96):
    for start in range(0, len(rows), 256):
        block = rows[start:start + 256]
        frame, ids, _, ptr = build(store, block)
        scores = model.inplace_predict(frame, iteration_range=(0, trees))
        for i, row in enumerate(block):
            seeds = store.seeds(row)
            native = store.ranked(row, seeds)
            base = store.base(row, native, seeds, use_checkpoint)
            learned = canonical(ids[i], scores[ptr[i]:ptr[i + 1]], seeds, HEAD)
            yield row, base, learned


def collect(store, model, rows, sparse, policy, *, original, candidates):
    from near_duplicate_retrieval import rank_candidates

    masks = store.masks["scenario"][rows]
    evaluations = np.empty((len(candidates), len(rows), 2), dtype=np.float64)
    previous = None
    start = monotonic()
    for i, (row, base, learned) in enumerate(predictions(store, model, rows, use_checkpoint=original)):
        hidden = store.truth(row)
        denominator = IDEAL[min(50, len(hidden))]
        gate = policy[SCENARIOS[masks[i]]]
        near_weight = gate["blend_weight"] if sparse[2][i] >= gate["min_confidence"] else 0
        for j, (weight, combine) in enumerate(candidates):
            if previous != weight:
                ids, values = dense_blend(base, learned, weight)
                previous = weight
            if combine and near_weight:
                top = rank_candidates(ids, values, sparse[0][i], sparse[1][i], [near_weight])[0]
            else:
                top = ids[:50]
            matches = np.isin(top, hidden)
            evaluations[j, i] = (matches @ DISCOUNT / denominator, matches.sum() / len(hidden))
        previous = None
        if i and i % 2500 == 0:
            print(f"Evaluated {i:,}/{len(rows):,} queries in {monotonic() - start:.0f}s", flush=True)
    return evaluations


def choose(evaluation, scenarios):
    frozen_index = CHALLENGERS.index(REFERENCE)
    chosen = np.full(6, frozen_index, dtype=np.int32)
    table = {}
    for code, name in enumerate(SCENARIOS):
        tune = np.flatnonzero(scenarios[:5000] == code)
        check = 5000 + np.flatnonzero(scenarios[5000:] == code)
        base = evaluation[frozen_index]
        best = max(range(len(CHALLENGERS)), key=lambda j: (score(evaluation[j, tune].mean(0))["score"], j == frozen_index))
        delta = score(evaluation[best, check].mean(0))["score"] - score(base[check].mean(0))["score"]
        changed = int(np.any(evaluation[best, check] != base[check], axis=1).sum())
        if delta > 0 and changed >= 10:
            chosen[code] = best
        table[name] = {"neural_weight": CHALLENGERS[chosen[code]][0], "playlist_match": CHALLENGERS[chosen[code]][1],
                       "confirmed_gain": delta, "changed_metrics": changed}
    return chosen, table


def run(args):
    store = Store(args.root, dense=True)
    model = xgb.Booster(model_file=str(args.root / SOURCE / "model.ubj"), params={"device": "cpu", "nthread": args.threads})
    policy = json.loads((args.root / NEIGHBOR / "near_duplicate_expanded_results.json").read_text())["policy"]
    with np.load(args.root / NEIGHBOR / "near_duplicate_expanded_shortlists.npz", allow_pickle=False) as archive:
        if not np.array_equal(archive["rows"], np.r_[DEV, VAL]):
            raise ValueError("The archived playlist matches do not align with development and validation.")
        extra = [archive[name] for name in ("ids", "scores", "confidence")]
    data = collect(store, model, DEV, [a[:len(DEV)] for a in extra], policy, original=False, candidates=CHALLENGERS)
    elected, route = choose(data, store.masks["scenario"][DEV])
    print(f"Development routing {route}", flush=True)
    val_options = tuple(dict.fromkeys([REFERENCE, (0.70, True), *(CHALLENGERS[i] for i in elected)]))
    val = collect(store, model, VAL, [a[len(DEV):] for a in extra], policy, original=True, candidates=val_options)
    scenarios = store.masks["scenario"][VAL]
    routed = val[[val_options.index(CHALLENGERS[elected[code]]) for code in scenarios], np.arange(len(VAL))]
    dense = summarize(val[0], scenarios)
    if abs(dense["overall"]["score"] - ARCHIVE) > 1e-8:
        raise ValueError(f"Could not reproduce frozen dense union: {dense['overall']['score']:.12f}")
    report = {"development_rows": [70000, 80000], "scenario_policy": route, "playlist_policy": policy,
              "validation": {"dense_reference": dense, "near_duplicate_addon": summarize(val[1], scenarios),
                             "scenario_routed": summarize(routed, scenarios)}}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v["overall"] for k, v in report["validation"].items()}), flush=True)


def test_store(root, store, threads):
    store.sources = (
        (load(root, "feat/v3_test_cand.npy"), load(root, "xenc/v3_test_xenc3.npy")[:, :, 0]),
        (load(root, "nn/out_v2/test_ix.npy"), load(root, "nn/out_v2/test_sc.npy")),
        (load(root, "nn/out_mm/test_ix.npy"), load(root, "nn/out_mm/test_sc.npy")),
        (load(root, "nn/out_mm/tail_test_ix.npy"), load(root, "nn/out_mm/tail_test_sc.npy")),
    )
    store.towers = [(load(root, f"{folder}/q_test.npy"), item, bias)
                    for folder, (_, item, bias) in zip(("nn/out_v2", "nn/out_mm"), store.towers, strict=True)]
    proc = root / "proc"
    catalog = pq.ParquetFile(proc / "track_ids.parquet")
    size = catalog.metadata.num_rows
    seed_ptr, seeds = load_seed_arrays(proc, size)
    metadata = pq.read_table(proc / "test_meta.parquet", columns=["playlist_id", "title"])
    title = metadata["title"].combine_chunks()
    mapping = {(0, True): 0, (1, True): 1, (5, False): 2, (10, False): 3, (10, True): 4, (25, True): 5}
    scenarios = np.array([mapping[count, name is not None] for count, name in zip(np.diff(seed_ptr), title.to_pylist(), strict=True)], np.uint8)
    playlist_ids = metadata["playlist_id"].to_pylist()
    if (np.bincount(scenarios).tolist() != [702, 682, 710, 722, 3500, 684] or len(set(playlist_ids)) != 7000
            or not all(map(valid_id, playlist_ids)) or any(ids.shape != values.shape or len(ids) != 7000 for ids, values in store.sources)):
        raise ValueError("Invalid test scenario, playlist IDs, or retrieval score alignment.")
    store.masks = {"seed_ptr": seed_ptr, "seed_idx": seeds, "scenario": scenarios}
    store.winning_ids, store.winning_scores = score_test(root, root / BASE_PATH, threads)
    return catalog, playlist_ids, title


def write_submission(root, destination, store, catalog, playlist_ids, ranked):
    seed_ptr = store.masks["seed_ptr"]
    seeds = store.masks["seed_idx"]
    fills = complete_predictions(ranked, (seed_ptr, seeds), catalog.metadata.num_rows, root / "feat/item_stats.npz")
    unique, indices = np.unique(ranked, return_inverse=True)
    songs = read_song_ids(catalog, unique)
    if not all(map(valid_id, songs)):
        raise ValueError("Invalid catalog song ID mapping.")
    digest = write_csv(destination, playlist_ids, songs, indices.reshape(ranked.shape), ())
    print(f"{destination} | {ranked.size:,} predictions | {fills} fills | SHA-256 {digest}", flush=True)
    return digest


def export(args):
    root = args.root
    store = Store(root, dense=True)
    model = xgb.Booster(model_file=str(root / SOURCE / "model.ubj"), params={"device": "cpu", "nthread": args.threads})
    catalog, playlist_ids, title = test_store(root, store, args.threads)
    scenarios = store.masks["scenario"]
    default = {s: {"neural_weight": REFERENCE[0], "playlist_match": False} for s in SCENARIOS}
    route = default
    if not args.dense_only:
        policy = json.loads(args.report.read_text())
        base = policy["validation"]["dense_reference"]["overall"]["score"]
        if args.near_addon:
            if policy["validation"]["near_duplicate_addon"]["overall"]["score"] <= base:
                raise ValueError("The frozen playlist match addition did not improve the recorded score.")
            route = {s: {"neural_weight": REFERENCE[0], "playlist_match": True} for s in SCENARIOS}
        elif policy["validation"]["scenario_routed"]["overall"]["score"] > base:
            route = policy["scenario_policy"]
    sparse = None
    if any(rule["playlist_match"] for rule in route.values()):
        from near_duplicate_retrieval import build_graph, library, rank_candidates, retrieve_queries

        dll = library(root / NEIGHBOR / "near_duplicate_retrieval.so")
        with load(root, "proc/holdout.npz") as holdout:
            excluded = holdout["pl"][np.r_[VAL, DEV]]
        graph = build_graph(root, excluded, dll, extra_titles=title)
        offsets = np.ascontiguousarray(store.masks["seed_ptr"], dtype=np.int64)
        observed = np.ascontiguousarray(store.masks["seed_idx"], dtype=np.int32)
        sparse = retrieve_queries(dll, graph, SimpleNamespace(threads=args.threads), offsets, observed, scenarios, graph[-1])
        del graph
    ranked = np.empty((7000, 50), dtype=np.int32)
    for row, original, learned in predictions(store, model, np.arange(7000), use_checkpoint=True):
        name = SCENARIOS[scenarios[row]]
        rule = route[name]
        ids, values = dense_blend(original, learned, rule["neural_weight"])
        if sparse is not None and rule["playlist_match"]:
            near = policy["playlist_policy"][name]
            if near["blend_weight"] and sparse[2][row] >= near["min_confidence"]:
                ids = rank_candidates(ids, values, sparse[0][row], sparse[1][row], [near["blend_weight"]])[0]
        ranked[row] = ids[:50]
    write_submission(root, args.submission, store, catalog, playlist_ids, ranked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--submission", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dense-only", action="store_true")
    mode.add_argument("--near-addon", action="store_true", help="Use fixed dense weights and the frozen playlist-match gates")
    parser.add_argument("--threads", type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    if args.submission:
        export(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
