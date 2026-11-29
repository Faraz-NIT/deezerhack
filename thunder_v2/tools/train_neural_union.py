"""Fit a scorer for new tracks outside the fixed candidate slate."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import xgboost as xgb

from tail_ceiling import DISCOUNT, IDEAL, load, summarize


BASE_PATH = "experiment_parallel/residual-xenc3"
WIDTHS = (160, 180, 180, 80)
WEIGHTS = (0., .2, .35, .5, .7, 1.)
HEAD = 120


class Store:
    def __init__(self, root, *, dense=False):
        self.sources = (
            (load(root, "feat/v3_holdout_cand.npy"), load(root, "xenc/v3_holdout_xenc3.npy")[:, :, 0]),
            (load(root, "nn/out_v2/holdout_ix.npy"), load(root, "nn/out_v2/holdout_sc.npy")),
            (load(root, "nn/out_mm/holdout_ix.npy"), load(root, "nn/out_mm/holdout_sc.npy")),
            (load(root, "nn/out_mm/tail_holdout_ix.npy"), load(root, "nn/out_mm/tail_holdout_sc.npy")),
        )
        if any(ids.shape != scores.shape or len(ids) != 110_000 for ids, scores in self.sources):
            raise ValueError("Cached candidates and native logits must align on all original queries.")
        self.winning_ids = load(root, f"{BASE_PATH}/validation_ids.npy")
        self.winning_scores = load(root, f"{BASE_PATH}/validation_scores.npy")
        with load(root, "proc/holdout.npz") as masks:
            self.masks = {name: masks[name] for name in ("seed_idx", "seed_ptr", "hid_idx", "hid_ptr", "scenario")}
        with load(root, "feat/item_stats.npz") as stats:
            self.count = stats["cnt"]
        self.artist = load(root, "proc/track_artist.npy")
        self.album = load(root, "proc/track_album.npy")
        self.lyrics = load(root, "proc/track_lyrics.npy")
        self.pop = load(root, "proc/track_poprank.npy")
        self.collab = load(root, "proc/collab_i8.npy")
        self.has_collab = load(root, "proc/collab_scale.npy") > 0
        self.audio = load(root, "proc/audio_pca128.npy")
        self.has_audio = load(root, "proc/audio_has.npy")
        self.towers = []
        if dense:
            for folder in ("nn/out_v2", "nn/out_mm"):
                query = load(root, f"{folder}/q_holdout.npy")
                item = load(root, f"{folder}/item_emb.npy")
                bias = load(root, f"{folder}/item_bias.npy")
                if query.shape != (110_000, item.shape[1]) or len(bias) != len(item) or len(bias) != len(self.count):
                    raise ValueError(f"{folder} item and query embeddings are not aligned.")
                self.towers.append((query, item, bias))

    def seeds(self, row):
        ptr, idx = self.masks["seed_ptr"], self.masks["seed_idx"]
        return idx[ptr[row]:ptr[row + 1]]

    def truth(self, row):
        ptr, idx = self.masks["hid_ptr"], self.masks["hid_idx"]
        return np.unique(idx[ptr[row]:ptr[row + 1]])

    def ranked(self, row, seeds):
        prepared = []
        for (ids, scores), width in zip(self.sources, WIDTHS, strict=True):
            prepared.append(canonical(ids[row], scores[row], seeds, width))
        return prepared

    def base(self, row, ranked, seeds, original):
        if original:
            ids = self.winning_ids[row]
            scores = np.where(ids >= 0, self.winning_scores[row], -np.inf)
            ranked_ids = np.argsort(-scores)
            valid = ranked_ids[(ids[ranked_ids] >= 0) & ~np.isin(ids[ranked_ids], seeds)][:HEAD]
            return ids[valid], scores[valid]
        ids, scores = ranked[0]
        return ids[:HEAD], scores[:HEAD]

    def features(self, ranked, seeds, row):
        ids, position = np.unique(np.concatenate([tracks for tracks, _ in ranked]), return_inverse=True)
        features = np.full((len(ids), 32 + 3 * len(self.towers)), np.nan, dtype=np.float32)
        offset = 0
        for source, (track, scores) in enumerate(ranked):
            mapped = position[offset:offset + len(track)]
            values = head_scores(scores)
            features[mapped, 4 * source:4 * source + 4] = np.column_stack((
                scores, values, np.log1p(np.arange(len(track))), 1 / (1 + np.arange(len(track)))))
            offset += len(track)
        features[:, 16] = np.log1p(self.count[ids])
        features[:, 17] = np.log1p(self.pop[ids])
        features[:, 18] = self.masks["scenario"][row]
        features[:, 19] = np.isfinite(features[:, :16:4]).sum(axis=1)
        features[:, 20] = self.has_collab[ids]
        features[:, 21] = self.has_audio[ids]
        if len(seeds):
            for column, groups in zip((22, 23, 24), (self.artist, self.album, self.lyrics), strict=True):
                observed = groups[seeds]
                observed = observed[observed >= 0]
                entities, frequency = np.unique(observed, return_counts=True)
                indices = np.searchsorted(entities, groups[ids])
                valid = indices < len(entities)
                valid[valid] = entities[indices[valid]] == groups[ids[valid]]
                features[:, column] = 0
                features[valid, column] = frequency[indices[valid]]
            features[:, 25] = len(np.unique(self.artist[seeds])) / len(seeds)
            features[:, 26:29] = similarities(self.collab, self.has_collab, ids, seeds)
            features[:, 29:32] = similarities(self.audio, self.has_audio, ids, seeds)
        for index, (query, item, bias) in enumerate(self.towers):
            start = 32 + 3 * index
            dense = item[ids].astype(np.float32) @ query[row] + bias[ids]
            features[:, start] = dense
            features[:, start + 1] = (dense - dense.mean()) / max(dense.std(), 1e-6)
            features[:, start + 2] = np.argsort(np.argsort(-dense, kind="stable"), kind="stable")
        return ids, features


def canonical(ids, scores, seeds, width):
    scores = scores.astype(np.float32, copy=False)
    valid = (ids >= 0) & np.isfinite(scores) & ~np.isin(ids, seeds)
    ids, scores = ids[valid], scores[valid]
    select = np.argsort(-scores, kind="stable") if width != HEAD else np.argsort(-scores)
    ids, scores = ids[select], scores[select]
    _, first = np.unique(ids, return_index=True)
    chosen = np.sort(first)[:width]
    return ids[chosen], scores[chosen]


def unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-6)


def similarities(table, available, ids, seeds):
    output = np.full((len(ids), 3), np.nan, dtype=np.float32)
    mask = available[ids]
    seeds = seeds[available[seeds]]
    if not mask.any() or not len(seeds):
        return output
    tracks = unit(table[ids[mask]].astype(np.float32))
    reference = unit(table[seeds].astype(np.float32))
    sim = tracks @ reference.T
    output[mask] = np.column_stack((sim.mean(axis=1), sim.max(axis=1), sim[:, -1]))
    return output


def head_scores(scores):
    if not len(scores):
        return scores
    span = scores[0] - scores[min(49, len(scores) - 1)]
    if span <= 1e-8:
        span = scores[0] - scores[-1]
    if span <= 1e-8:
        return (len(scores) - np.arange(len(scores))) / len(scores)
    return (scores - scores[-1]) / span


def build(store, rows, *, targets=False):
    features, candidates, labels, ptr = [], [], [], [0]
    for row in rows:
        seeds = store.seeds(row)
        kept, frame = store.features(store.ranked(row, seeds), seeds, row)
        features.append(frame)
        candidates.append(kept)
        ptr.append(ptr[-1] + len(kept))
        if targets:
            labels.append(np.isin(kept, store.truth(row)))
    return np.concatenate(features), candidates, np.concatenate(labels) if targets else None, np.array(ptr)


def blend(base, other, weight):
    if not weight:
        return base[0][:50]
    if weight == 1:
        return other[0][:50]
    a, b = base[0], other[0]
    ids, position = np.unique(np.r_[a, b], return_inverse=True)
    left, right = np.zeros(len(ids)), np.zeros(len(ids))
    left[position[:len(a)]] = head_scores(base[1])
    right[position[len(a):]] = head_scores(other[1])
    priority = np.full(len(ids), 2 * HEAD, dtype=np.int32)
    priority[position[len(a):]] = HEAD + np.arange(len(b))
    priority[position[:len(a)]] = np.arange(len(a))
    order = np.lexsort((priority, -((1 - weight) * left + weight * right)))
    return ids[order[:50]]


def evaluate(store, rows, model, rounds, weights, *, original=False):
    cases = {(count, strength): np.empty((len(rows), 2)) for count in rounds for strength in weights}
    novel_hits = {case: 0 for case in cases}
    for start in range(0, len(rows), 300):
        block = rows[start:start + 300]
        frame, ids, _, ptr = build(store, block)
        scores = {count: model.inplace_predict(frame, iteration_range=(0, count)) for count in rounds}
        for i, row in enumerate(block):
            seeds = store.seeds(row)
            native = store.ranked(row, seeds)
            base = store.base(row, native, seeds, original)
            truth = store.truth(row)
            denominator = IDEAL[min(len(truth), 50)]
            xids = store.sources[0][0][row]
            ordered = {count: canonical(ids[i], values[ptr[i]:ptr[i + 1]], seeds, HEAD)
                       for count, values in scores.items()}
            for case, results in cases.items():
                count, weight = case
                top = blend(base, ordered[count], weight)
                hit = np.isin(top, truth)
                novel_hits[case] += int(np.count_nonzero(~np.isin(top[hit], xids)))
                results[start + i] = (DISCOUNT[:len(top)] @ hit / denominator, hit.sum() / len(truth))
    report = {case: summarize(values, store.masks["scenario"][rows]) for case, values in cases.items()}
    for case, number in novel_hits.items():
        report[case]["novel_confirmed_hits"] = number
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--fit", type=int, default=4000)
    parser.add_argument("--rounds", type=int, default=72)
    parser.add_argument("--dense", action="store_true", help="Score every candidate with both archived two-tower models.")
    parser.add_argument("--reuse", action="store_true", help="Resume evaluation of the model already saved in --output.")
    args = parser.parse_args()
    if not 500 <= args.fit <= 8000 or args.rounds < 3 or args.threads < 1:
        parser.error("Use 500–8000 fit queries, at least 3 trees, and a positive thread count.")

    timer = monotonic()
    store = Store(args.root, dense=args.dense)
    fit = np.arange(50_000, 50_000 + args.fit)
    dev = np.arange(50_000 + args.fit, 60_000)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "model.ubj"
    if args.reuse:
        model = xgb.Booster(model_file=str(path), params={"nthread": args.threads})
        if model.num_boosted_rounds() != args.rounds or model.num_features() != 32 + 3 * len(store.towers):
            raise ValueError("The saved model does not match the evaluation settings.")
    else:
        frame, _, target, ptr = build(store, fit, targets=True)
        counts = store.masks["hid_ptr"][fit + 1] - store.masks["hid_ptr"][fit]
        group_weight = np.clip((35 / counts) ** .3, .35, 2.7)
        dtrain = xgb.QuantileDMatrix(frame, label=target, qid=np.repeat(np.arange(len(fit)), np.diff(ptr)),
                                     weight=group_weight, max_bin=64, nthread=args.threads)
        del frame, target
        print(f"Built {len(fit):,} fit queries and {ptr[-1]:,} candidates in {monotonic() - timer:.1f}s", flush=True)
        params = dict(tree_method="hist", objective="rank:ndcg", eta=.11, max_depth=5, min_child_weight=24,
                      max_bin=64, nthread=args.threads, reg_lambda=5., subsample=.85, colsample_bytree=.83,
                      lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=24, seed=2117)
        model = xgb.train(params, dtrain, num_boost_round=args.rounds)
        del dtrain
        model.save_model(path)
        print(f"Trained {args.rounds} trees in {monotonic() - timer:.1f}s elapsed", flush=True)
    rounds = (args.rounds // 2, args.rounds)
    development = evaluate(store, dev, model, rounds, WEIGHTS)
    choice = max(development, key=lambda case: (development[case]["overall"]["score"], -case[1], -case[0]))
    print(f"Development selected {choice[0]} trees and {choice[1]:.2f} fusion weight", flush=True)

    val = np.arange(10_000)
    validation = evaluate(store, val, model, (choice[0],), sorted({0., choice[1], 1.}), original=True)
    key = lambda item: f"{item[0]}_{item[1]:.2f}"
    report = {"fit": [int(fit[0]), int(fit[-1] + 1)], "development": {key(item): result for item, result in development.items()},
              "development_rows": [int(dev[0]), int(dev[-1] + 1)],
              "validation": {key(item): result for item, result in validation.items()}, "selected": key(choice),
              "dense": args.dense, "elapsed_seconds": monotonic() - timer}
    baseline = validation[(choice[0], 0.)]["overall"]["score"]
    if not np.isclose(baseline, 0.22492408842021955, atol=1e-8, rtol=0):
        raise ValueError(f"Validation benchmark changed from the archived 0.2249240884 to {baseline:.10f}.")
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key(item): result["overall"] for item, result in validation.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
