"""Learn a small LambdaMART correction to the frozen Thunder v3t3 booster."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import xgboost as xgb


ORIGINAL = ("X", "cooc", "nn", "ver", "seqsc", "xenc", "xenc2", "prf", "nn2", "nn2s", "dnn", "dhy")
CHECKPOINT = "v3+" + "+".join(ORIGINAL[1:]) + "_t3"
SCENARIOS = ("title_only", "title_first_1", "first_5", "first_10", "title_first_10", "title_random_25")
WEIGHTS = np.array([702, 682, 710, 722, 3500, 684], dtype=np.float64) / 7000
DISCOUNTS = 1 / np.log2(np.arange(2, 52))
IDEAL = np.r_[0.0, DISCOUNTS.cumsum()]
HEAD = 300


def rank_metrics(ids, predictions, hidden, rows):
    scores = np.array(predictions, copy=True).reshape(ids.shape)
    scores[ids < 0] = -1e9
    ranked = np.take_along_axis(ids, np.argsort(-scores, axis=1)[:, :50], axis=1)
    counts = hidden["hid_ptr"][rows + 1] - hidden["hid_ptr"][rows]
    matches = np.asarray([np.isin(row, hidden["hid_idx"][lo:hi])
                          for row, lo, hi in zip(ranked, hidden["hid_ptr"][rows], hidden["hid_ptr"][rows + 1], strict=True)])
    values = np.column_stack(((matches * DISCOUNTS).sum(axis=1) / IDEAL[np.minimum(counts, 50)],
                              matches.sum(axis=1) / counts))
    summary = {}
    for code, name in enumerate(SCENARIOS):
        group = hidden["scenario"][rows] == code
        ndcg, recall = values[group].mean(axis=0)
        summary[name] = metrics(ndcg, recall)
    means = np.asarray([[summary[name]["ndcg"], summary[name]["recall"]] for name in SCENARIOS])
    summary["overall"] = metrics(*(WEIGHTS @ means))
    return summary


def metrics(ndcg, recall):
    return {"ndcg": float(ndcg), "recall": float(recall), "score": float(2 * ndcg * recall / (ndcg + recall + 1e-12))}


class Cache:
    def __init__(self, root, extra, split="holdout"):
        self.feat = root / "feat"
        self.names = []
        self.features = {}
        queries = 110_000 if split == "holdout" else 7000
        for block in (*ORIGINAL, *extra):
            name = "v3_features.json" if block == "X" else f"v3_{block}_features.json"
            directory = root / "xenc" if block == "xenc3" else self.feat
            names = json.loads((directory / name).read_text(encoding="utf-8"))
            values = np.load(directory / f"v3_{split}_{block}.npy", mmap_mode="r", allow_pickle=False)
            if values.shape != (queries, 600, len(names)):
                raise ValueError(f"Unexpected shape for {block}: {values.shape}")
            self.features[block] = values
            self.names.extend(names)
        self.original_width = sum(block.shape[2] for name, block in self.features.items() if name in ORIGINAL)
        if self.original_width != 149 or len(set(self.names)) != len(self.names):
            raise ValueError("The frozen feature order is invalid or has duplicate columns.")
        self.candidates = np.load(self.feat / f"v3_{split}_cand.npy", mmap_mode="r", allow_pickle=False)
        if self.candidates.shape != (queries, 600):
            raise ValueError("The original candidate IDs are not aligned.")
        self.labels = None
        if split == "holdout":
            self.labels = np.load(self.feat / "v3_holdout_y.npy", mmap_mode="r", allow_pickle=False)
            if self.labels.shape != self.candidates.shape:
                raise ValueError("The validation labels do not match the candidates.")
            with np.load(root / "proc/holdout.npz", allow_pickle=False) as data:
                self.hidden = {name: data[name] for name in ("hid_ptr", "hid_idx", "scenario")}

    def make(self, rows, booster, mode, threads):
        n = len(rows)
        values = np.empty((n, HEAD, len(self.names)), dtype=np.float32)
        ids = np.empty((n, HEAD), dtype=np.int32)
        labels = None if self.labels is None else np.empty((n, HEAD), dtype=np.uint8)
        prior = np.empty((n, HEAD), dtype=np.float32)
        for lo in range(0, n, 192):
            hi = min(lo + 192, n)
            q = rows[lo:hi, None]
            z = self.features["xenc2"][rows[lo:hi], :, 1].astype(np.float32)
            z[np.isinf(z)] = np.nan
            chosen = np.argsort(-np.nan_to_num(z, nan=-1e9), axis=1)[:, :HEAD]
            col = 0
            for source in self.features.values():
                width = source.shape[2]
                values[lo:hi, :, col:col + width] = source[q, chosen]
                col += width
            view = values[lo:hi]
            view[np.isinf(view)] = np.nan
            matrix = xgb.DMatrix(view[:, :, :self.original_width].reshape(-1, self.original_width),
                                 feature_names=self.names[:self.original_width], nthread=threads)
            prior[lo:hi] = booster.predict(matrix, iteration_range=(0, booster.best_iteration + 1)).reshape(-1, HEAD)
            ids[lo:hi] = self.candidates[q, chosen]
            if labels is not None:
                labels[lo:hi] = self.labels[q, chosen]
        if mode == "new":
            active = [i for i, name in enumerate(self.names)
                      if i >= self.original_width or name.startswith(("xenc", "nn2", "dnn", "dhy", "prf"))
                      or name in ("scen", "lcnt", "seed_nart_frac", "seed_nalb_frac", "mpos", "mlen")]
            names = [self.names[i] for i in active]
            values = values[:, :, active]
        else:
            names = self.names
        position = np.argsort(np.argsort(-prior, axis=1), axis=1).astype(np.float32)
        values = np.column_stack((values.reshape(n * HEAD, -1), prior.reshape(-1), (1 / np.sqrt(1 + position)).reshape(-1)))
        return values, ids, labels, prior, [*names, "frozen_score", "frozen_rank_inverse_sqrt"]


def dmatrix(panel, rows, hidden, threads, anchor, *, train=False):
    values, _, labels, _, names = panel
    qid = np.repeat(np.arange(len(rows), dtype=np.int32), HEAD)
    if train:
        counts = hidden["hid_ptr"][rows + 1] - hidden["hid_ptr"][rows]
        weights = np.clip((35 / counts) ** 0.40, 0.35, 2.7).astype(np.float32)
        return xgb.QuantileDMatrix(values, label=labels.reshape(-1), base_margin=anchor.reshape(-1),
                                   qid=qid, weight=weights, feature_names=names, max_bin=96, nthread=threads)
    return xgb.DMatrix(values, base_margin=anchor.reshape(-1), qid=qid, feature_names=names, nthread=threads)


def margin(panel, name):
    values, ids, _, prior, names = panel
    if name == "original":
        return prior
    logits = values[:, names.index("xenc3_z")].reshape(ids.shape)
    return np.nan_to_num(logits, nan=-6.0)


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    timer = monotonic()
    original = xgb.Booster(model_file=str(args.root / "feat" / f"{CHECKPOINT}_r3.json"))
    original.set_param({"device": "cpu", "nthread": args.threads})
    if original.best_iteration != 175:
        raise ValueError("The archived booster has an unexpected selected iteration.")
    cache = Cache(args.root, args.extra)
    fit = np.arange(50_000, 57_500)
    dev = np.arange(57_500, 60_000)
    fitdata = cache.make(fit, original, args.mode, args.threads)
    dm = dmatrix(fitdata, fit, cache.hidden, args.threads, margin(fitdata, args.anchor), train=True)
    del fitdata
    devdata = cache.make(dev, original, args.mode, args.threads)
    dev_margin = margin(devdata, args.anchor)
    devmat = dmatrix(devdata, dev, cache.hidden, args.threads, dev_margin)
    print(f"Built independent fit and development matrices in {monotonic() - timer:.1f}s", flush=True)
    parameters = dict(objective="rank:ndcg", tree_method="hist", device=args.device, eta=0.055,
                      max_depth=args.depth, min_child_weight=24, max_bin=96,
                      reg_lambda=8.0, subsample=0.82, colsample_bytree=0.82, nthread=args.threads,
                      lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=40, seed=2028)
    model = xgb.train(parameters, dm, num_boost_round=args.rounds)
    del dm
    model.set_param({"device": "cpu", "nthread": args.threads})
    _, dev_ids, _, dev_prior, _ = devdata
    results = {"reference": rank_metrics(dev_ids, dev_prior, cache.hidden, dev)}
    results["anchor"] = rank_metrics(dev_ids, dev_margin, cache.hidden, dev)
    best = (results["anchor"]["overall"]["score"], 0, 0.0)
    for trees in sorted({max(1, args.rounds // 3), max(1, 2 * args.rounds // 3), args.rounds}):
        delta = model.predict(devmat, iteration_range=(0, trees)).reshape(dev_margin.shape) - dev_margin
        for weight in (0.20, 0.45, 0.70, 1.0):
            trial = rank_metrics(dev_ids, dev_margin + weight * delta, cache.hidden, dev)
            results[f"{trees}_{weight:.2f}"] = trial
            score = trial["overall"]["score"]
            if score > best[0]:
                best = score, trees, weight
    _, trees, weight = best
    model.save_model(args.output / "residual.ubj")
    recipe = {"mode": args.mode, "extra": args.extra, "anchor": args.anchor, "depth": args.depth,
              "trees": trees, "weight": weight,
              "fit_rows": [50000, 57500], "development_rows": [57500, 60000],
              "checkpoint": f"feat/{CHECKPOINT}_r3.json", "checkpoint_rounds": 176}
    (args.output / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    print(f"Frozen on appended development: {trees} trees, {weight:.2f} correction, score {best[0]:.8f}", flush=True)
    del devdata, devmat, dev_prior, dev_margin

    val = np.arange(10_000)
    valdata = cache.make(val, original, args.mode, args.threads)
    val_margin = margin(valdata, args.anchor)
    valmat = dmatrix(valdata, val, cache.hidden, args.threads, val_margin)
    _, ids, _, baseline, _ = valdata
    saved_ids = np.load(cache.feat / f"{CHECKPOINT}_val_cand.npy", mmap_mode="r", allow_pickle=False)
    if not np.array_equal(ids, saved_ids):
        raise ValueError("The archived top-300 candidate slates did not replay exactly.")
    archived = np.load(cache.feat / f"{CHECKPOINT}_val_pred.npy", mmap_mode="r", allow_pickle=False)
    if not np.allclose(baseline, archived, rtol=2e-6, atol=2e-6):
        delta = float(np.max(np.abs(baseline - archived)))
        raise ValueError(f"Frozen booster scores differ from the archive by up to {delta:.8g}.")
    correction = model.predict(valmat, iteration_range=(0, trees)).reshape(val_margin.shape) - val_margin if trees else 0.0
    untouched = np.asarray(archived) if args.anchor == "original" else val_margin
    selected = untouched + weight * correction
    base = rank_metrics(ids, archived, cache.hidden, val)
    recorded = json.loads((cache.feat / f"{CHECKPOINT}_r3_metrics.json").read_text(encoding="utf-8"))["score"]
    if not np.isclose(base["overall"]["score"], recorded, atol=1e-10, rtol=0):
        raise ValueError(f"Frozen v3t3 score did not reproduce: {base['overall']['score']:.10f} versus {recorded:.10f}.")
    final = rank_metrics(ids, selected, cache.hidden, val)
    np.save(args.output / "validation_ids.npy", ids, allow_pickle=False)
    np.save(args.output / "validation_scores.npy", selected, allow_pickle=False)
    report = {"development": results, "validation": {"frozen": base, "anchor": rank_metrics(ids, untouched, cache.hidden, val),
                                                       "selected": final}, "elapsed": monotonic() - timer}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Frozen v3t3 {base['overall']['score']:.8f} -> selected {final['overall']['score']:.8f}", flush=True)


def score_test(root, output, threads):
    recipe = json.loads((output / "recipe.json").read_text(encoding="utf-8"))
    report = json.loads((output / "metrics.json").read_text(encoding="utf-8"))["validation"]
    if report["selected"]["overall"]["score"] <= report["frozen"]["overall"]["score"]:
        raise ValueError("Selected model must improve the recorded holdout score for export.")
    cache = Cache(root, recipe["extra"], split="test")
    checkpoint = xgb.Booster(model_file=str(root / recipe["checkpoint"]))
    checkpoint.set_param({"device": "cpu", "nthread": threads})
    if checkpoint.best_iteration + 1 != recipe["checkpoint_rounds"]:
        raise ValueError("The original checkpoint has a different iteration range from the training recipe.")
    rows = np.arange(7000)
    panel = cache.make(rows, checkpoint, recipe["mode"], threads)
    _, ids, _, prior, _ = panel
    archived_ids = np.load(cache.feat / f"{CHECKPOINT}_test_cand.npy", mmap_mode="r", allow_pickle=False)
    archived_scores = np.load(cache.feat / f"{CHECKPOINT}_test_pred.npy", mmap_mode="r", allow_pickle=False)
    if not np.array_equal(ids, archived_ids) or not np.allclose(prior[ids >= 0], archived_scores[ids >= 0], rtol=2e-6, atol=2e-6):
        raise ValueError("The original test candidate scores failed to replay.")
    anchor = margin(panel, recipe["anchor"])
    selected = np.array(archived_scores if recipe["anchor"] == "original" else anchor, copy=True)
    if recipe["trees"]:
        booster = xgb.Booster(model_file=str(output / "residual.ubj"))
        booster.set_param({"device": "cpu", "nthread": threads})
        matrix = dmatrix(panel, rows, None, threads, anchor)
        delta = booster.predict(matrix, iteration_range=(0, recipe["trees"])).reshape(ids.shape) - anchor
        selected += recipe["weight"] * delta
    selected[ids < 0] = -np.inf
    return ids, selected


def export_submission(args):
    import pyarrow.parquet as pq

    from replay_v3t3 import complete_predictions, load_seed_arrays, read_song_ids, valid_id, write_csv

    ids, selected = score_test(args.root, args.output, args.threads)
    ranked = np.take_along_axis(ids, np.argsort(-selected, axis=1)[:, :50], axis=1)
    proc = args.root / "proc"
    catalog = pq.ParquetFile(proc / "track_ids.parquet")
    catalog_size = catalog.metadata.num_rows
    seeds = load_seed_arrays(proc, catalog_size)
    fills = complete_predictions(ranked, seeds, catalog_size, args.root / "feat/item_stats.npz")
    playlist_ids = pq.read_table(proc / "test_meta.parquet", columns=["playlist_id"])["playlist_id"].to_pylist()
    if len(playlist_ids) != len(ids) or len(set(playlist_ids)) != len(ids) or not all(map(valid_id, playlist_ids)):
        raise ValueError("The test playlist ID mapping is invalid.")
    unique, indices = np.unique(ranked, return_inverse=True)
    song_ids = read_song_ids(catalog, unique)
    if not all(map(valid_id, song_ids)):
        raise ValueError("The song ID mapping is invalid.")
    digest = write_csv(args.submission, playlist_ids, song_ids, indices.reshape(ranked.shape), ())
    print(f"{args.submission} | {ranked.size:,} predictions | {fills} popularity fills | SHA-256 {digest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--submission", type=Path, help="Export a completed experiment using its saved recipe and booster")
    parser.add_argument("--extra", nargs="+", default=["prf2", "sco", "sknn"])
    parser.add_argument("--mode", choices=("new", "all"), default="new")
    parser.add_argument("--anchor", choices=("original", "xenc3"), default="original")
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=120)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if min(args.rounds, args.depth, args.threads) < 1:
        parser.error("Use positive tree depth, tree count and thread count.")
    if args.anchor == "xenc3" and "xenc3" not in args.extra:
        parser.error("The xenc3 anchor requires xenc3 in --extra.")
    if args.submission:
        export_submission(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
