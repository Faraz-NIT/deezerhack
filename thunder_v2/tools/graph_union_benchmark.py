"""Compare matched-budget neural and higher-order graph candidates under one ranker."""

import argparse
import json
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np
import xgboost as xgb

from deep_native_union import BASE_FEATURES, DEPTH, DEV, EMPTY, FIT, VAL, DeepStore
from export_interest_union import load_near
from higher_order_graph import GRAPH_MIXES
from scenario_union import dense_blend
from tail_ceiling import DISCOUNT, IDEAL, summarize
from train_neural_union import HEAD, canonical


ARMS = ("neural_depth", "one_hop", "two_hop_32", "two_hop_62")
NOVEL_BUDGET = 120
TREES = (72, 144)
WEIGHTS = (.10, .20, .35, .50, .70)
PARENT = 0.2275213750210994


def find(ids, reference):
    order = np.argsort(reference)
    positions = np.searchsorted(reference, ids, sorter=order).clip(max=len(reference)-1)
    positions = order[positions]
    return reference[positions] == ids, positions


def matching_slots(source, fallback, blocked):
    invited = source[(source >= 0) & ~np.isin(source, blocked)]
    combined = np.r_[invited, fallback]
    _, first = np.unique(combined, return_index=True)
    return combined[np.sort(first)[:len(fallback)]]


def graph_columns(ids, neighbors, scores):
    values = np.full((len(ids), len(GRAPH_MIXES)*3), np.nan, dtype=np.float32)
    for source, (tracks, weights) in enumerate(zip(neighbors, scores, strict=True)):
        valid = (tracks >= 0) & np.isfinite(weights)
        tracks, weights = tracks[valid], weights[valid]
        if not len(tracks):
            continue
        known, indices = find(ids, tracks)
        idx = indices[known]
        offset = 3*source
        values[known, offset] = weights[idx]
        values[known, offset+1] = weights[idx] / max(float(weights[0]), 1e-8)
        values[known, offset+2] = np.log1p(idx)
    return values


def shared_candidates(store, row, seeds, common, original, extras):
    """Build one score matrix while retaining matched candidate arms as index lists."""
    if any(len(group) != len(extras[0]) or len(np.unique(group)) != len(group) for group in extras):
        raise ValueError("Candidate arms have different budget or duplicate tracks.")
    extras_union = np.unique(np.concatenate(extras))
    if len(extras_union):
        tracks, features = store.features([(extras_union, np.ones(len(extras_union), dtype=np.float32)),
                                            EMPTY, EMPTY, EMPTY], seeds, row)
        features[:, :16] = np.nan
        features[:, 19] = 0.
        ids, matrix = np.r_[common, tracks], np.concatenate((original, features), axis=0)
        for column in (32, 35):
            raw = matrix[:, column]
            matrix[:, column+1] = (raw-raw.mean()) / max(raw.std(), 1e-6)
            matrix[:, column+2] = np.argsort(np.argsort(-raw, kind="stable"), kind="stable")
    else:
        ids, matrix = common, original
    arms = [np.r_[np.arange(len(common)), len(common)+np.searchsorted(extras_union, extra)] for extra in extras]
    return ids, matrix, arms


class GraphStore(DeepStore):
    def __init__(self, root, native_cache, graph_cache):
        super().__init__(root, native_cache)
        with np.load(graph_cache, allow_pickle=False) as a:
            if not np.array_equal(a["rows"], np.r_[FIT, DEV, VAL]) or not np.array_equal(a["propagation_mixes"], GRAPH_MIXES):
                raise ValueError("Graph candidates do not match the neural fit and evaluation split.")
            self.graph_ids, self.graph_scores = a["candidates"], a["graph_scores"]
        desired = (len(GRAPH_MIXES), len(FIT) + len(DEV) + len(VAL))
        if self.graph_ids.shape[:2] != desired or self.graph_ids.shape != self.graph_scores.shape:
            raise ValueError("Malformed graph candidate layout.")

    def graph_query(self, row):
        location = self.lookup[row]
        if location < 0:
            raise ValueError(f"No independently generated candidates on row {row}.")
        seeds = self.seeds(row)
        raw_sources = self.ranked(row, seeds)
        common, old = self.features(raw_sources, seeds, row)
        if old.shape[1] != BASE_FEATURES:
            raise ValueError("The archived common feature schema changed.")
        depth, exact = self.deep_ids[location], self.deep_logits[location]
        usable = (depth >= 0) & np.isfinite(exact)
        depth, exact = depth[usable], exact[usable]
        if len(depth) < 500:
            raise ValueError(f"Incomplete neural tower results for row {row}.")
        blocked = np.r_[common, self.sources[1][0][row], seeds]
        deep_candidates = depth[500:]
        native = deep_candidates[~np.isin(deep_candidates, blocked)][:NOVEL_BUDGET]
        graphs = self.graph_ids[:, location]
        extras = [native, *(matching_slots(variant, native, blocked) for variant in graphs)]
        ids, matrix, controls = shared_candidates(self, row, seeds, common, old, extras)
        panel = np.column_stack((matrix, self.depth_columns(ids, depth, exact, len(common)),
                                 graph_columns(ids, graphs, self.graph_scores[:, location])))
        genuine = [np.count_nonzero(~np.isin(source, native)) for source in extras]
        return ids, panel, seeds, controls, len(common), genuine


class FrozenHead:
    def __init__(self, paths, *, required=None):
        self.panels = []
        self.visit = np.full((110_000, 2), -1, dtype=np.int32)
        for path in paths:
            with np.load(path, allow_pickle=False) as cache:
                rows = cache["rows"]
                if len(np.unique(rows)) != len(rows) or np.any((rows < 0) | (rows >= len(self.visit))) or np.any(self.visit[rows, 0] >= 0):
                    raise ValueError("The immutable parent heads contain duplicate or invalid playlist rows.")
                keys = ("ids", "scores", "lengths", "near_ids", "near_scores", "near_weights", "final_ids")
                arrays = {key: cache[key] for key in keys}
                if any(len(array) != len(rows) for array in arrays.values()):
                    raise ValueError("Parent ranking, sparse action or result arrays do not align.")
                self.visit[rows, 0] = len(self.panels)
                self.visit[rows, 1] = np.arange(len(rows))
                self.panels.append(arrays)
        if required is None:
            required = np.r_[DEV, VAL]
        if np.any(self.visit[required, 0] < 0):
            raise ValueError("The immutable parent heads are missing exact development or validation rows.")

    def get(self, row):
        panel, slot = self.visit[row]
        if panel < 0:
            raise ValueError(f"No frozen parent ranking on row {row}.")
        a = self.panels[panel]
        length = int(a["lengths"][slot])
        if length < 50:
            raise ValueError(f"Parent has too few candidates on row {row}.")
        return ((a["ids"][slot, :length], a["scores"][slot, :length]),
                a["near_ids"][slot], a["near_scores"][slot], float(a["near_weights"][slot]), a["final_ids"][slot, :50])


def fit(store, args, *, candidates=None, filename="graph_ranker.ubj"):
    start = monotonic()
    rows, frames, labels, sizes = FIT, [], [], []
    make = store.graph_query if candidates is None else candidates
    for index, row in enumerate(rows):
        ids, values, _, _, _, _ = make(row)
        frames.append(values)
        labels.append(np.isin(ids, store.truth(row)))
        sizes.append(len(ids))
        if (index+1) % 2000 == 0:
            print(f"Built features for {index+1:,}/{len(rows):,} fit queries in {monotonic()-start:.1f}s", flush=True)
    if args.device == "cuda":
        free = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)
        if int(free.strip()) < 55*1024:
            raise RuntimeError("Shared A100 needs 55 GiB free before fitting the graph benchmark.")
    hidden = store.masks["hid_ptr"]
    weight = np.clip((35 / (hidden[rows+1] - hidden[rows])) ** .35, .35, 2.7)
    array = np.concatenate(frames)
    del frames
    training = xgb.QuantileDMatrix(array, label=np.concatenate(labels), qid=np.repeat(np.arange(len(rows), dtype=np.int32), sizes),
                                   weight=weight, max_bin=64, nthread=args.threads)
    del array, labels
    params = dict(tree_method="hist", objective="rank:ndcg", device=args.device, eta=.075, max_depth=5,
                  min_child_weight=30, max_bin=64, nthread=args.threads, reg_lambda=7., subsample=.86,
                  colsample_bytree=.85, lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=26, seed=3117)
    model = xgb.train(params, training, num_boost_round=max(TREES))
    model.set_param({"device": "cpu", "nthread": args.threads})
    model.save_model(args.output / filename)
    print(f"Fit one shared ranker for both candidate sources in {monotonic()-start:.1f}s", flush=True)
    return model


def score_top(truth, ranked):
    found = np.isin(ranked, truth)
    return (found @ DISCOUNT / IDEAL[min(len(truth), 50)], found.sum() / len(truth)), found


def evaluate(store, model, parent, near, rows, options, *, arm_names=ARMS, candidates=None, rankings=None):
    base = np.empty((len(rows), 2), dtype=np.float64)
    competition = {case: np.empty_like(base) for case in options}
    sums = {case: 0 for case in options}
    oracle = np.empty((len(arm_names), len(rows), 2), dtype=np.float64)
    coverage = np.empty((len(rows), len(arm_names)), dtype=np.int32)
    width = np.empty(len(rows), dtype=np.int32)
    start = monotonic()
    make = store.graph_query if candidates is None else candidates
    for begin in range(0, len(rows), 192):
        block = rows[begin:begin+192]
        data = [make(row) for row in block]
        matrix = np.concatenate([item[1] for item in data])
        offsets = np.r_[0, np.cumsum([len(item[0]) for item in data])]
        predicted = {trees: model.inplace_predict(matrix, iteration_range=(0, trees))
                     for trees in {option[1] for option in options}}
        for i, (row, (ids, _, seeds, arms, common, proposed)) in enumerate(zip(block, data, strict=True)):
            j = begin+i
            truth = store.truth(row)
            dense, nearby, strength, near_weight, final = parent.get(row)
            reference = near.rank_candidates(*dense, nearby, strength, [near_weight])[0] if near_weight else dense[0][:50]
            if not np.array_equal(reference, final):
                raise ValueError(f"Parent head and frozen nearby blend disagree on row {row}.")
            base[j] = score_top(truth, final)[0]
            if rankings is not None:
                rankings["parent"][j] = final
            coverage[j] = proposed
            width[j] = len(arms[0]) - common
            for arm, chosen in enumerate(arms):
                found = min(50, np.isin(truth, ids[chosen]).sum())
                oracle[arm, j] = IDEAL[found] / IDEAL[min(50, len(truth))], found / len(truth)
            sorted_heads = {}
            for option in options:
                arm, trees, weight = option
                key = arm, trees
                selected = arms[arm]
                if key not in sorted_heads:
                    logits = predicted[trees][offsets[i]:offsets[i+1]]
                    sorted_heads[key] = canonical(ids[selected], logits[selected], seeds, HEAD)
                slate, values = dense_blend(dense, sorted_heads[key], weight)
                ranked = near.rank_candidates(slate, values, nearby, strength, [near_weight])[0] if near_weight else slate[:50]
                competition[option][j], correct = score_top(truth, ranked)
                if rankings is not None:
                    rankings[option][j] = ranked
                sums[option] += int(np.isin(ranked[correct], ids[selected[common:]]).sum())
        if begin and begin % 1920 == 0:
            print(f"Scored {begin:,}/{len(rows):,} matched-budget queries in {monotonic()-start:.0f}s", flush=True)
    scenario = store.masks["scenario"][rows]
    detailed_coverage = {name: {"candidate_oracle": summarize(oracle[i], scenario),
                                "real_graph_rate": float(np.mean(coverage[:, i] > 0)),
                                "mean_graph_candidates": float(np.mean(coverage[:, i]))}
                         for i, name in enumerate(arm_names)}
    return base, competition, sums, detailed_coverage, float(width.mean())


def key(option):
    arm, trees, weight = option
    return f"{ARMS[arm]}_{trees}_{weight:.2f}"


def run(args):
    start = monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    store = GraphStore(args.root, args.native, args.graph)
    saved = args.output / "graph_ranker.ubj"
    if args.reuse and saved.is_file():
        model = xgb.Booster(model_file=str(saved), params={"device": "cpu", "nthread": args.threads})
    else:
        model = fit(store, args)
    if args.fit_only:
        return
    parent = FrozenHead(args.parent_head)
    near = load_near(args.root)
    options = tuple((arm, trees, weight) for arm in range(len(ARMS)) for trees in TREES for weight in WEIGHTS)
    parent_dev, merged, _, _, _ = evaluate(store, model, parent, near, DEV, options)
    scenario = store.masks["scenario"][DEV]
    half = len(DEV) // 2
    dev = {key(option): {"tune": summarize(value[:half], scenario[:half])["overall"],
                          "confirmation": summarize(value[half:], scenario[half:])["overall"]}
           for option, value in merged.items()}
    dev["parent"] = {"tune": summarize(parent_dev[:half], scenario[:half])["overall"],
                     "confirmation": summarize(parent_dev[half:], scenario[half:])["overall"]}
    frozen = tuple(max((option for option in options if option[0] == arm),
                       key=lambda opt: (dev[key(opt)]["tune"]["score"], -opt[2], -opt[1])) for arm in range(len(ARMS)))
    matched = tuple((0, *option[1:]) for option in frozen[1:])
    selected = max(frozen[1:], key=lambda opt: (dev[key(opt)]["tune"]["score"], -opt[0]))
    score = dev[key(selected)]["confirmation"]["score"]
    qualified = score > max(dev["parent"]["confirmation"]["score"], dev[key((0, *selected[1:]))]["confirmation"]["score"])
    print(f"Frozen independent choices {[key(option) for option in frozen]}, graph qualified {qualified}", flush=True)
    evaluators = tuple(dict.fromkeys((*frozen, *matched)))
    base, validation, hits, cover, budget = evaluate(store, model, parent, near, VAL, evaluators)
    sc = store.masks["scenario"][VAL]
    reference = summarize(base, sc)
    if abs(reference["overall"]["score"] - args.reference) > 1e-10:
        raise ValueError(f"Parent score mismatch: {reference['overall']['score']:.12f} vs {args.reference:.12f}.")
    final = {key(option): {"metrics": summarize(value, sc), "extra_hidden_hits@50": hits[option]}
             for option, value in validation.items()}
    accepted = bool(qualified and final[key(selected)]["metrics"]["overall"]["score"] > max(
        args.reference, final[key((0, *selected[1:]))]["metrics"]["overall"]["score"]))
    report = {"fit_rows": [50_000, 60_000], "selection_rows": [70_000, 75_000], "confirmation_rows": [75_000, 80_000],
              "validation_rows": [0, 10_000], "extra_candidate_budget": budget, "development": dev,
              "validation_parent": reference, "validation_arms": final, "coverage": cover,
              "selected_graph_arm": key(selected), "promoted": accepted, "seconds": monotonic()-start}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"parent": reference["overall"], "validation": {name: item["metrics"]["overall"] for name, item in final.items()},
                      "promoted": accepted}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home()/"dz")
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--parent-head", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--reference", type=float, default=PARENT)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--fit-only", action="store_true")
    args = parser.parse_args()
    if not args.fit_only and not args.parent_head:
        parser.error("Use frozen parent candidate heads for evaluation.")
    run(args)


if __name__ == "__main__":
    main()
