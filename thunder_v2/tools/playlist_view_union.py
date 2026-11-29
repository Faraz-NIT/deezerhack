"""Calibrate playlist-view candidates against a fit-matched frozen-tower ranker."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import xgboost as xgb

from export_interest_union import load_near
from interest_union import InterestStore
from scenario_union import DEV, NEIGHBOR, VAL, dense_blend
from tail_ceiling import DISCOUNT, IDEAL, SCENARIOS, summarize
from train_neural_union import HEAD, canonical, head_scores


FIT = np.arange(50_000, 60_000)
BASE_SIZE = 52
VIEW_WIDTH = 150
SELECTION = ((48, .35), (48, .5), (48, .7), (48, .85), (96, .35), (96, .5), (96, .7), (96, .85))
EMPTY = (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32))


class ViewStore(InterestStore):
    def __init__(self, root, cache):
        super().__init__(root)
        with np.load(cache, allow_pickle=False) as archive:
            rows = archive["rows"]
            if not np.array_equal(rows, np.r_[FIT, DEV, VAL]) or float(archive["weight"]) != .5:
                raise ValueError("The adapted candidate cache does not match the frozen split or strength.")
            self.view_ids = archive["ids"]
            self.view_scores = archive["scores"]
            self.view_queries = archive["adapted_queries"]
        self.lookup = np.full(len(self.masks["scenario"]), -1, dtype=np.int32)
        self.lookup[rows] = np.arange(len(rows))
        if (self.view_ids.shape != (len(rows), 500) or self.view_scores.shape != self.view_ids.shape
                or self.view_queries.shape != (len(rows), self.towers[0][0].shape[1])):
            raise ValueError("Playlist-view arrays are inconsistent.")

    def query(self, row, include_view):
        location = self.lookup[row]
        if location < 0:
            raise ValueError(f"No independently adapted vectors for row {row}.")
        seeds = self.seeds(row)
        ranked = self.ranked(row, seeds)
        control_ids, control = self.features(ranked, seeds, row)
        if control.shape[1] != BASE_SIZE:
            raise ValueError("The archived interest features changed.")
        if not include_view:
            return (control_ids, control), None, seeds, ranked
        adapted, scores = canonical(self.view_ids[location], self.view_scores[location], seeds, 500)
        novel_mask = ~np.isin(adapted, np.r_[control_ids, self.sources[1][0][row]])
        injected = adapted[novel_mask][:VIEW_WIDTH]
        ids, frame = control_ids, control.copy()
        if len(injected):
            extra_ids, extra = self.features([(injected, np.ones(len(injected), dtype=np.float32)), EMPTY, EMPTY, EMPTY], seeds, row)
            extra[:, :16] = np.nan
            extra[:, 19] = 0
            ids = np.r_[control_ids, extra_ids]
            frame = np.concatenate((frame, extra), axis=0)
            for column in (32, 35):
                native = frame[:, column]
                frame[:, column + 1] = (native - native.mean()) / max(native.std(), 1e-6)
                frame[:, column + 2] = np.argsort(np.argsort(-native, kind="stable"), kind="stable")
        _, item, bias = self.towers[0]
        adapted_logit = item[ids].astype(np.float32) @ self.view_queries[location] + bias[ids]
        view = np.full((len(ids), 8), np.nan, dtype=np.float32)
        view[:, 0] = adapted_logit
        view[:, 1] = adapted_logit - frame[:, 32]
        view[:, 2] = (adapted_logit - adapted_logit.mean()) / max(adapted_logit.std(), 1e-6)
        view[:, 3] = np.argsort(np.argsort(-adapted_logit, kind="stable"), kind="stable")
        view[:, 7] = np.arange(len(ids)) >= len(control_ids)
        if len(adapted):
            sorter = np.argsort(adapted)
            pos = np.searchsorted(adapted, ids, sorter=sorter).clip(max=len(adapted) - 1)
            match = sorter[pos]
            seen = adapted[match] == ids
            view[seen, 4] = scores[match[seen]]
            view[seen, 5] = np.log1p(match[seen])
            view[seen, 6] = head_scores(scores)[match[seen]]
        return (control_ids, control), (ids, np.column_stack((frame, view))), seeds, ranked


def training(store, rows, target):
    frames, labels, sizes = [], [], []
    clock = monotonic()
    for step, row in enumerate(rows):
        ids, frame = store.query(row, bool(target))[target]
        frames.append(frame)
        labels.append(np.isin(ids, store.truth(row)))
        sizes.append(len(ids))
        if (step + 1) % 3000 == 0:
            print(f"Prepared {step + 1:,} fit rows in {monotonic()-clock:.0f}s", flush=True)
    return np.concatenate(frames), np.concatenate(labels), np.asarray(sizes, dtype=np.int32)


def fit_model(store, rows, target, rounds, threads):
    data, relevance, sizes = training(store, rows, target)
    counts = store.masks["hid_ptr"][rows + 1] - store.masks["hid_ptr"][rows]
    weights = np.clip((35 / counts) ** .30, .35, 2.7)
    dtrain = xgb.QuantileDMatrix(data, label=relevance, qid=np.repeat(np.arange(len(rows), dtype=np.int32), sizes),
                                weight=weights, max_bin=64, nthread=threads)
    del data, relevance
    parameters = dict(tree_method="hist", objective="rank:ndcg", eta=.11, max_depth=5, min_child_weight=24,
                      max_bin=64, nthread=threads, reg_lambda=5., subsample=.85, colsample_bytree=.83,
                      lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=24, seed=2117)
    return xgb.train(parameters, dtrain, num_boost_round=rounds)


def evaluate(store, model, rows, target, configurations, sparse, policy, near, *, use_checkpoint):
    metrics = {case: np.empty((len(rows), 2), dtype=np.float64) for case in configurations}
    novel_hits = {case: 0 for case in configurations}
    for start in range(0, len(rows), 220):
        block = rows[start:start + 220]
        group = [store.query(row, bool(target)) for row in block]
        pool = [item[target] for item in group]
        frame = np.concatenate([value for _, value in pool])
        offsets = np.r_[0, np.cumsum([len(ids) for ids, _ in pool])]
        logits = {n: model.inplace_predict(frame, iteration_range=(0, n)) for n in {case[0] for case in configurations}}
        for i, (row, (ids, _), (control, adapted, seeds, ranked)) in enumerate(zip(block, pool, group, strict=True)):
            prior = store.base(row, ranked, seeds, use_checkpoint)
            hidden = store.truth(row)
            learned = {n: canonical(ids, scores[offsets[i]:offsets[i+1]], seeds, HEAD) for n, scores in logits.items()}
            j = start + i
            rule = policy[SCENARIOS[store.masks["scenario"][row]]]
            sparse_weight = rule["blend_weight"] if sparse[2][j] >= rule["min_confidence"] else 0
            for (n, weight), results in metrics.items():
                shown, confidence = dense_blend(prior, learned[n], weight)
                top = near.rank_candidates(shown, confidence, sparse[0][j], sparse[1][j], [sparse_weight])[0] if sparse_weight else shown[:50]
                hits = np.isin(top, hidden)
                results[j] = hits @ DISCOUNT / IDEAL[min(50, len(hidden))], hits.sum() / len(hidden)
                if target:
                    novel_hits[(n, weight)] += int(np.isin(top[hits], adapted[0][len(control[0]):]).sum())
    return metrics, novel_hits


def select(challengers, scenarios):
    midpoint = len(scenarios) // 2
    record = {case: {"selection": summarize(result[:midpoint], scenarios[:midpoint]),
                     "confirmation": summarize(result[midpoint:], scenarios[midpoint:])}
              for case, result in challengers.items()}
    choice = max(record, key=lambda case: (record[case]["selection"]["overall"]["score"], -case[1], -case[0]))
    return choice, {f"{n}_{weight:.2f}": value for (n, weight), value in record.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--incumbent", type=Path, default=Path("experiment_parallel/research_next/multiinterest/ablation/combined_report.json"))
    args = parser.parse_args()
    timer = monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    root = args.root
    store = ViewStore(root, args.cache)
    near = load_near(root)
    neighbor = root / NEIGHBOR
    policy = json.loads((neighbor / "near_duplicate_expanded_results.json").read_text(encoding="utf-8"))["policy"]
    with np.load(neighbor / "near_duplicate_expanded_shortlists.npz", allow_pickle=False) as archive:
        if not np.array_equal(archive["rows"], np.r_[DEV, VAL]):
            raise ValueError("Sparse addon is unavailable for the requested benchmark.")
        sparse = [archive[name] for name in ("ids", "scores", "confidence")]
    incumbent = json.loads((root / args.incumbent).read_text(encoding="utf-8"))["validation"]["combined"]
    report = {"fit_rows": [50_000, 60_000], "selection_rows": [70_000, 75_000], "confirmation_rows": [75_000, 80_000],
              "validation_rows": [0, 10_000], "incumbent": incumbent}
    for target, name in enumerate(("fit_matched_control", "playlist_view_union")):
        path = args.output / f"{name}.ubj"
        if path.is_file():
            model = xgb.Booster(model_file=str(path), params={"device": "cpu", "nthread": args.threads})
        else:
            model = fit_model(store, FIT, target, 96, args.threads)
            model.save_model(path)
        print(f"Fitted {name} after {monotonic()-timer:.0f}s", flush=True)
        development, _ = evaluate(store, model, DEV, target, SELECTION, [a[:len(DEV)] for a in sparse], policy, near,
                                  use_checkpoint=False)
        choice, record = select(development, store.masks["scenario"][DEV])
        print(f"{name} selected trees/weight {choice} in {monotonic()-timer:.0f}s", flush=True)
        fixed, novel = evaluate(store, model, VAL, target, [choice], [a[len(DEV):] for a in sparse], policy, near,
                                use_checkpoint=True)
        report[name] = {"selected": list(choice), "development": record,
                        "validation": summarize(fixed[choice], store.masks["scenario"][VAL]),
                        "novel_hidden_hits": novel[choice]}
        print(json.dumps({name: report[name]["validation"]["overall"]}), flush=True)
        (args.output / "metrics.partial.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["elapsed_seconds"] = monotonic() - timer
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
