"""Test the utility of items beyond the native tower's original 500 candidates."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import xgboost as xgb

from adaptive_near_blend import STRENGTHS, decisions, features, frozen_action, gains
from export_interest_union import load_near
from interest_union import InterestStore
from scenario_union import NEIGHBOR, dense_blend, predictions
from tail_ceiling import DISCOUNT, IDEAL, summarize
from train_neural_union import HEAD, canonical, head_scores
from train_union_scale import WideInterestStore


FIT = np.arange(50_000, 60_000)
DEV = np.arange(70_000, 80_000)
VAL = np.arange(10_000)
DEPTH = 1250
NOVEL_LIMIT = 240
BASE_FEATURES = 52
INTEREST = "experiment_parallel/research_next/multiinterest"
EMPTY = (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32))
GRID = tuple((trees, weight) for trees in (48, 96, 144) for weight in (.50, .70, .85, 1.0))


class DeepStore(WideInterestStore):
    def __init__(self, root, cache):
        super().__init__(root)
        with np.load(cache, allow_pickle=False) as a:
            rows = a["rows"]
            if not np.array_equal(rows, np.r_[FIT, DEV, VAL]):
                raise ValueError("Deep native candidates do not align with the fit and fixed evaluation rows.")
            self.deep_ids, self.deep_logits = a["ids"], a["scores"]
        if self.deep_ids.shape != (len(rows), DEPTH) or self.deep_logits.shape != self.deep_ids.shape:
            raise ValueError("Unexpected depth or candidate score shape.")
        self.lookup = np.full(len(self.masks["scenario"]), -1, dtype=np.int32)
        self.lookup[rows] = np.arange(len(rows))

    @staticmethod
    def depth_columns(ids, head, scores, original_count):
        frame = np.full((len(ids), 6), np.nan, dtype=np.float32)
        frame[:, 4] = 0.
        frame[:, 5] = np.arange(len(ids)) >= original_count
        order = np.argsort(head)
        indices = np.searchsorted(head, ids, sorter=order).clip(max=len(head)-1)
        found = order[indices]
        match = head[found] == ids
        positions = found[match]
        span = max(float(scores[0] - scores[min(49, len(scores)-1)]), 1e-6)
        frame[match, 0] = scores[positions]
        frame[match, 1] = (scores[positions] - scores[0]) / span
        frame[match, 2] = np.log1p(positions)
        frame[match, 3] = 1 / np.sqrt(positions + 1)
        frame[match, 4] = positions >= 500
        return frame

    def query(self, row):
        pos = self.lookup[row]
        if pos < 0:
            raise ValueError(f"Missing OOF depth cache for row {row}.")
        seeds = self.seeds(row)
        ranked = self.ranked(row, seeds)
        old_ids, old_frame = self.features(ranked, seeds, row)
        if old_frame.shape[1] != BASE_FEATURES:
            raise ValueError("The archived multi-interest features changed.")
        head, exact = self.deep_ids[pos], self.deep_logits[pos]
        okay = (head >= 0) & np.isfinite(exact)
        if int(okay.sum()) < 500:
            raise ValueError(f"Unexpectedly short native depth head on row {row}.")
        head, exact = head[okay], exact[okay]
        deep = head[500:]
        known = np.r_[old_ids, self.sources[1][0][row], seeds]
        added = deep[~np.isin(deep, known)][:NOVEL_LIMIT]
        if len(added):
            extra, other = self.features([(added, np.ones(len(added), dtype=np.float32)), EMPTY, EMPTY, EMPTY], seeds, row)
            other[:, :16] = np.nan
            other[:, 19] = 0.
            expanded = np.r_[old_ids, extra]
            wider = np.concatenate((old_frame, other), axis=0)
            for column in (32, 35):
                native = wider[:, column]
                wider[:, column + 1] = (native - native.mean()) / max(native.std(), 1e-6)
                wider[:, column + 2] = np.argsort(np.argsort(-native, kind="stable"), kind="stable")
        else:
            expanded, wider = old_ids, old_frame
        depth = self.depth_columns(expanded, head, exact, len(old_ids))
        return ((old_ids, np.column_stack((old_frame, depth[:len(old_ids)]))),
                (expanded, np.column_stack((wider, depth)))), seeds, ranked, len(old_ids)


def prepare(store, rows):
    frames = ([], [])
    labels = ([], [])
    sizes = ([], [])
    timer = monotonic()
    for i, row in enumerate(rows):
        truth = store.truth(row)
        batches, _, _, _ = store.query(row)
        for j, (ids, data) in enumerate(batches):
            frames[j].append(data)
            labels[j].append(np.isin(ids, truth))
            sizes[j].append(len(ids))
        if (i + 1) % 2_000 == 0:
            print(f"Prepacked both matched rankers for {i + 1:,}/{len(rows):,} queries in {monotonic()-timer:.1f}s", flush=True)
    return [tuple((np.concatenate(frames[i]), np.concatenate(labels[i]), np.asarray(sizes[i], dtype=np.int32))) for i in range(2)]


def fit(data, store, args):
    import subprocess

    if args.device == "cuda":
        memory = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)
        if int(memory.strip()) < 55 * 1024:
            raise RuntimeError("Wait for at least 55 GiB free on the shared A100.")
    models = []
    params = dict(tree_method="hist", objective="rank:ndcg", device=args.device, eta=.075, max_depth=5,
                  min_child_weight=30, max_bin=64, nthread=args.threads, reg_lambda=7., subsample=.86,
                  colsample_bytree=.85, lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=26, seed=3127)
    hidden = store.masks["hid_ptr"]
    group_weight = np.clip((35 / (hidden[FIT+1] - hidden[FIT])) ** .35, .35, 2.7)
    for name in ("matched_control", "deep_union"):
        frame, labels, group = data.pop(0)
        print(f"Fitting {name} on {len(frame):,} items", flush=True)
        matrix = xgb.QuantileDMatrix(frame, label=labels, qid=np.repeat(np.arange(len(FIT), dtype=np.int32), group),
                                    weight=group_weight, max_bin=64, nthread=args.threads)
        del frame, labels
        model = xgb.train(params, matrix, num_boost_round=144)
        del matrix
        model.set_param({"device": "cpu", "nthread": args.threads})
        model.save_model(args.output / f"{name}.ubj")
        models.append(model)
    return models


class Nearby:
    def __init__(self, root, args):
        self.near = load_near(root)
        self.policy = json.loads((root / NEIGHBOR / "near_duplicate_expanded_results.json").read_text())["policy"]
        with np.load(root / NEIGHBOR / "near_duplicate_expanded_shortlists.npz", allow_pickle=False) as cache:
            if not np.array_equal(cache["rows"], np.r_[DEV, VAL]):
                raise ValueError("The frozen nearby cache is not aligned.")
            self.data = [cache[name] for name in ("ids", "scores", "confidence", "exact")]
        folder = root / INTEREST
        settings = {"device": "cpu", "nthread": args.threads}
        self.store = InterestStore(root)
        self.base = xgb.Booster(model_file=str(folder / "ablation/model.ubj"), params=settings)
        self.gate = xgb.Booster(model_file=str(folder / "adaptive-near/gate.ubj"), params=settings)
        selection = json.loads((folder / "adaptive-near/metrics.json").read_text())["selected"]
        self.threshold, self.max_jump = selection["threshold"], selection["max_action_jump"]

    def prepare(self, rows, *, original):
        start = len(DEV) if original else 0
        ids, score, confidence, exact = (a[start:start+len(rows)] for a in self.data)
        weights = np.zeros(len(rows), dtype=np.float64)
        enabled = np.flatnonzero((ids[:, 0] >= 0) & (score[:, 0] > 0))
        for i, (row, prior, learned) in zip(enabled, predictions(self.store, self.base, rows[enabled],
                                                                  use_checkpoint=original, trees=48), strict=True):
            main = dense_blend(prior, learned, .70)
            valid = ids[i] >= 0
            fixed = frozen_action(self.policy, self.store.masks["scenario"][row], confidence[i])
            clues = features(self.store, row, *main, ids[i, valid], score[i, valid], confidence[i], exact[i], fixed)[None, :]
            action = decisions(gains(self.gate, clues, np.array([fixed])), np.array([fixed]), self.threshold, self.max_jump)[0]
            weights[i] = STRENGTHS[action]
        return ids, score, weights


def evaluate(store, models, rows, options, nearby, *, original):
    results = [{trial: np.empty((len(rows), 2), dtype=np.float64) for trial in option} for option in options]
    hits = [{trial: 0 for trial in option} for option in options]
    slate_width = [0, 0]
    sparse_ids, sparse_sc, sparse_weights = nearby.prepare(rows, original=original)
    timer = monotonic()
    for start in range(0, len(rows), 192):
        block = rows[start:start+192]
        data = [store.query(row) for row in block]
        for number, (model, trials) in enumerate(zip(models, options, strict=True)):
            items = [view[0][number] for view in data]
            matrix = np.concatenate([frame for _, frame in items])
            offsets = np.r_[0, np.cumsum([len(ids) for ids, _ in items])]
            pred = {trees: model.inplace_predict(matrix, iteration_range=(0, trees)) for trees in {trial[0] for trial in trials}}
            for i, (row, (ids, _), (_, seeds, ranked, shallow)) in enumerate(zip(block, items, data, strict=True)):
                prior = store.base(row, ranked, seeds, original)
                hidden = store.truth(row)
                j = start + i
                learned = {trees: canonical(ids, scores[offsets[i]:offsets[i+1]], seeds, HEAD) for trees, scores in pred.items()}
                slate_width[number] += len(ids)
                for trees, weight in trials:
                    selected, score = dense_blend(prior, learned[trees], weight)
                    strength = sparse_weights[j]
                    if strength:
                        selected = nearby.near.rank_candidates(selected, score, sparse_ids[j], sparse_sc[j], [strength])[0]
                    else:
                        selected = selected[:50]
                    correct = np.isin(selected, hidden)
                    results[number][trees, weight][j] = (correct @ DISCOUNT / IDEAL[min(len(hidden), 50)], correct.sum()/len(hidden))
                    if number:
                        hits[number][trees, weight] += int(np.isin(selected[correct], ids[shallow:]).sum())
        if start and start % 1920 == 0:
            print(f"Scored {start:,}/{len(rows):,} queries in {monotonic()-timer:.0f}s", flush=True)
    return results, hits, [width / len(rows) for width in slate_width]


def select(data, scenarios):
    split = len(scenarios) // 2
    reports = {trial: {"tune": summarize(values[:split], scenarios[:split]),
                       "confirmation": summarize(values[split:], scenarios[split:])} for trial, values in data.items()}
    chosen = max(reports, key=lambda k: (reports[k]["tune"]["overall"]["score"], -k[1], -k[0]))
    return chosen, {f"{trees}_{weight:.2f}": report for (trees, weight), report in reports.items()}


def run(args):
    timer = monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    store = DeepStore(args.root, args.cache)
    model_paths = [args.output / f"{name}.ubj" for name in ("matched_control", "deep_union")]
    if args.reuse and all(path.is_file() for path in model_paths):
        models = [xgb.Booster(model_file=str(path), params={"device": "cpu", "nthread": args.threads}) for path in model_paths]
    else:
        models = fit(prepare(store, FIT), store, args)
    print(f"Fitting complete in {monotonic()-timer:.0f}s", flush=True)
    near = Nearby(args.root, args)
    data, _, _ = evaluate(store, models, DEV, (GRID, GRID), near, original=False)
    choices = [select(part, store.masks["scenario"][DEV]) for part in data]
    print(f"Independent selection froze control and deep settings {[c[0] for c in choices]}", flush=True)
    data, novel, widths = evaluate(store, models, VAL, [(case[0],) for case in choices], near, original=True)
    report = {"fit_rows": [50_000, 60_000], "selection_rows": [70_000, 75_000], "confirmation_rows": [75_000, 80_000],
              "validation_rows": [0, 10_000], "native_depth": DEPTH, "extra_limit": NOVEL_LIMIT,
              "archived_cross_transfer": .22707997863043833, "seconds": monotonic()-timer}
    for j, name in enumerate(("matched_control", "deep_union")):
        chosen, metrics = choices[j]
        report[name] = {"selected": list(chosen), "development": metrics,
                        "validation": summarize(data[j][chosen], store.masks["scenario"][VAL]),
                        "novel_hidden_hits": novel[j][chosen], "mean_candidates": widths[j]}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({name: report[name]["validation"]["overall"] for name in ("matched_control", "deep_union")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home()/"dz")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--reuse", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
