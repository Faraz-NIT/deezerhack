"""Test out-of-fold artist, album and seed-to-artist target statistics."""

import argparse
from functools import partial
import json
from pathlib import Path
from time import monotonic

import numpy as np
import xgboost as xgb

from bag_wider_interest import scenario_weights
from cache_interest_width_heads import digest, update_manifest
from train_dart_interest import CatalogStore, Predictor, compare, publish
from train_harmonic_lambdamart import FIT_WINDOWS, SOURCE, shortlist
from train_neural_union import build


ARMS = ("numeric", "shuffled", "categorical")
SEED = 43487
FEATURES = 52
STAT_FEATURES = 8
RANK_BANDS = (25, 50, 100)
CONTEXTS = 6 * (len(RANK_BANDS) + 1)
SEED_ARTISTS = 2
SIZE = FEATURES + 2 * STAT_FEATURES


def context(scenario, ranks):
    return scenario * (len(RANK_BANDS) + 1) + np.searchsorted(RANK_BANDS, ranks, side="right")


def encode_keys(store, tracks, seeds, region, radix):
    artist = store.artist[tracks].astype(np.int64)
    album = store.album[tracks].astype(np.int64)
    visible = store.artist[seeds].astype(np.int64)
    visible = visible[visible >= 0]
    values, counts = np.unique(visible, return_counts=True)
    query = values[np.lexsort((values, -counts))[:SEED_ARTISTS]]
    key_artist = np.where(artist >= 0, artist * CONTEXTS + region, -1)
    key_album = np.where(album >= 0, album * CONTEXTS + region, -1)
    pair = np.full((len(tracks), SEED_ARTISTS), -1, dtype=np.int64)
    if len(query):
        code = query[None, :] * radix + artist[:, None]
        pair[:, :len(query)] = np.where(artist[:, None] >= 0, code * CONTEXTS + region[:, None], -1)
    return key_artist, key_album, pair


def cells(keys, positive, shuffled):
    valid = keys >= 0
    keys, inv, counts = np.unique(keys[valid], return_inverse=True, return_counts=True)
    yes = np.bincount(inv, weights=positive[valid], minlength=len(keys)).astype(np.uint32)
    permutation = np.bincount(inv, weights=shuffled[valid], minlength=len(keys)).astype(np.uint32)
    return keys, np.column_stack((counts.astype(np.uint32), yes, permutation))


def ordered_stats(args, store, anchor, rows):
    start = monotonic()
    radix = int(store.artist.max()) + 2
    rng = np.random.default_rng(SEED + 1)
    sizes = (len(rows), args.width)
    left = np.full(sizes, -1, dtype=np.int64)
    albums = np.full(sizes, -1, dtype=np.int64)
    cross = np.full((*sizes, SEED_ARTISTS), -1, dtype=np.int64)
    real = np.zeros(sizes, dtype=np.bool_)
    false = np.zeros_like(real)
    frequency = np.zeros(CONTEXTS, dtype=np.int64)
    hit = np.zeros_like(frequency)
    for start_row in range(0, len(rows), 384):
        block = rows[start_row:start_row + 384]
        _, tracks, labels, ptr, _ = shortlist(store, anchor, block, args.width, targets=True)
        for j, (row, ids) in enumerate(zip(block, tracks, strict=True)):
            dest = start_row + j
            targets = labels[ptr[j]:ptr[j + 1]]
            region = context(store.masks["scenario"][row], np.arange(len(ids)))
            artist, album, pair = encode_keys(store, ids, store.seeds(row), region, radix)
            left[dest, :len(ids)] = artist
            albums[dest, :len(ids)] = album
            cross[dest, :len(ids)] = pair
            real[dest, :len(ids)] = targets
            for level in np.unique(region):
                choose = np.flatnonzero(region == level)
                false[dest, choose] = rng.permutation(targets[choose])
            frequency += np.bincount(region, minlength=CONTEXTS)
            hit += np.bincount(region, weights=targets, minlength=CONTEXTS).astype(np.int64)
        if (start_row // 384 + 1) % 10 == 0:
            print(f"Collected categorical targets for {start_row + len(block):,}/{len(rows):,} disjoint playlists", flush=True)
    if frequency.min() <= 0:
        raise ValueError("A challenge scenario or rank band had no encoding-bank exposure.")
    truth, placebo = real.ravel(), false.ravel()
    result = {
        "prior": (hit + 2.) / (frequency + 40.),
        "radix": np.array(radix),
        "width": np.array(args.width),
    }
    for name, keys, n_seeds in (("artist", left, 1), ("album", albums, 1), ("relations", cross, SEED_ARTISTS)):
        key, table = cells(keys.ravel(), np.repeat(truth, n_seeds), np.repeat(placebo, n_seeds))
        result[f"{name}_keys"], result[f"{name}_counts"] = key, table
    output = args.output / "category_statistics.npz"
    np.savez_compressed(output, **result)
    print(f"Saved {sum(len(result[k + '_keys']) for k in ('artist', 'album', 'relations')):,} categorical cells in {monotonic()-start:.0f}s", flush=True)
    return result


def locate(keys, index, counts):
    values = keys.ravel()
    bounds = np.searchsorted(index, values)
    valid = (values >= 0) & (bounds < len(index))
    valid[valid] = index[bounds[valid]] == values[valid]
    result = np.zeros((len(values), 3), dtype=np.float32)
    result[valid] = counts[bounds[valid]]
    return result.reshape((*keys.shape, 3))


def posterior(counts, baseline, shrink):
    exposure = counts[..., :1]
    estimate = (counts[..., 1:] + shrink * baseline) / (exposure + shrink)
    estimate = np.clip(estimate, .0001, .9999)
    base = np.clip(baseline, .0001, .9999)
    lift = np.log(estimate / (1 - estimate)) - np.log(base / (1 - base))
    return estimate, lift, np.log1p(exposure)


class EncodedStore(CatalogStore):
    def __init__(self, root, limit, *, tables, anchor):
        super().__init__(root, limit)
        self.tables, self.anchor = tables, anchor
        self.width = int(tables["width"])
        self.radix = int(tables["radix"])

    def stats(self, keys, name):
        return locate(keys, self.tables[f"{name}_keys"], self.tables[f"{name}_counts"])

    def features(self, ranked, seeds, row):
        tracks, frame = super().features(ranked, seeds, row)
        prior = self.anchor.inplace_predict(frame, iteration_range=(0, 48), predict_type="margin")
        order = np.argsort(-prior, kind="stable")[:self.width]
        region = context(self.masks["scenario"][row], np.arange(len(order)))
        chosen = tracks[order]
        art, alb, rel = encode_keys(self, chosen, seeds, region, self.radix)
        base = self.tables["prior"][region, None].astype(np.float32)
        artist_rate, artist_lift, artist_count = posterior(self.stats(art, "artist"), base, 50.)
        _, album_lift, album_count = posterior(self.stats(alb, "album"), base, 20.)
        _, pair_lift, pair_count = posterior(self.stats(rel, "relations"), artist_rate[:, None, :], 35.)
        explored = pair_count > 0
        has_any = explored.any(axis=1)
        best = np.where(explored, pair_lift, -np.inf).max(axis=1)
        best = np.where(has_any, best, 0.)
        mean = (pair_lift * explored).sum(axis=1) / explored.sum(axis=1).clip(1)
        support = pair_count.max(axis=1)[:, 0]
        support_fraction = explored.mean(axis=1)[:, 0]
        conditions = [np.column_stack((artist_lift[:, i], artist_count[:, 0], album_lift[:, i], album_count[:, 0],
                                      best[:, i], mean[:, i], support, support_fraction)) for i in (0, 1)]
        canonical = np.argsort(order, kind="stable")
        features = np.column_stack((frame[order], *conditions)).astype(np.float32, copy=False)
        return chosen[canonical], features[canonical]


class ProjectedBooster(Predictor):
    def __init__(self, model, arm):
        super().__init__(model)
        begin = FEATURES if arm == "categorical" else FEATURES + STAT_FEATURES
        self.columns = np.r_[np.arange(FEATURES), np.arange(begin, begin + STAT_FEATURES)] if arm != "numeric" else np.arange(FEATURES)

    def inplace_predict(self, data):
        return super().inplace_predict(np.ascontiguousarray(data[:, self.columns]))


def fitting_arrays(store, rows, width):
    cap = len(rows) * width
    numeric = np.empty((cap, SIZE), dtype=np.float32)
    labels = np.empty(cap, dtype=np.uint8)
    groups = np.empty(cap, dtype=np.int32)
    used = 0
    for lo in range(0, len(rows), 384):
        batch = rows[lo:lo + 384]
        frame, _, target, offsets = build(store, batch, targets=True)
        end = used + len(frame)
        numeric[used:end] = frame
        labels[used:end] = target
        groups[used:end] = np.repeat(np.arange(lo, lo + len(batch)), np.diff(offsets))
        used = end
        if (lo // 384 + 1) % 10 == 0:
            print(f"Prepared {lo + len(batch):,}/{len(rows):,} distinct booster fit playlists", flush=True)
    return numeric[:used], labels[:used], groups[:used]


def fit(args, anchor):
    start = monotonic()
    pool = np.concatenate([np.arange(lo, hi) for lo, hi in FIT_WINDOWS])
    sampled = np.random.default_rng(SEED).choice(pool, args.bank + args.fit, replace=False)
    stats_rows, train_rows = np.sort(sampled[:args.bank]), np.sort(sampled[args.bank:])
    if np.intersect1d(stats_rows, train_rows).size:
        raise ValueError("Categorical encoding and model fit shared queries.")
    raw = CatalogStore(args.root, args.catalog_limit)
    tables = ordered_stats(args, raw, anchor, stats_rows)
    del raw
    store = EncodedStore(args.root, args.catalog_limit, tables=tables, anchor=anchor)
    frame, labels, groups = fitting_arrays(store, train_rows, args.width)
    hidden = np.asarray([len(store.truth(row)) for row in train_rows])
    if hidden.min() <= 0:
        raise ValueError("A booster fit query has no actual hidden tracks.")
    _, weights = scenario_weights(store.masks["scenario"][train_rows], hidden)
    settings = dict(booster="gbtree", tree_method="hist", device=args.device, objective="rank:ndcg", eta=.065,
                    max_depth=6, max_bin=96, min_child_weight=40, reg_lambda=7., subsample=.88, colsample_bytree=.84,
                    nthread=args.threads, lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=30, seed=SEED)
    for arm in ARMS:
        j = FEATURES if arm == "categorical" else FEATURES + STAT_FEATURES
        indices = np.r_[np.arange(FEATURES), np.arange(j, j + STAT_FEATURES)] if arm != "numeric" else slice(0, FEATURES)
        x = np.ascontiguousarray(frame[:, indices])
        dmatrix = xgb.QuantileDMatrix(x, label=labels, qid=groups, weight=weights, max_bin=96, nthread=args.threads)
        del x
        model = xgb.train(settings, dmatrix, num_boost_round=args.rounds)
        model.set_param({"device": "cpu", "nthread": args.threads})
        model.save_model(args.output / f"{arm}.ubj")
        del dmatrix
        print(f"Saved {arm} control after {monotonic() - start:.0f}s", flush=True)
    report = {"encoding_bank_queries": len(stats_rows), "booster_fit_queries": len(train_rows),
              "fit_windows": FIT_WINDOWS, "baseline_features": FEATURES, "categorical_features": STAT_FEATURES,
              "catalog_limit": args.catalog_limit, "statistics_sha256": digest(args.output / "category_statistics.npz"),
              "anchor": str(SOURCE), "anchor_fit_rows": [50_000, 56_000], "fit_seed": SEED,
              "rank_bands": RANK_BANDS, "width": args.width, "settings": settings, "rounds": args.rounds,
              "candidate_fit_rows": len(frame), "seconds": monotonic() - start,
              "shuffled_control": "Targets were permuted within each encoding query and rank band, preserving all exposures and per-query base rates.",
              "feature_columns": ["artist uplift", "artist log exposure", "album uplift", "album log exposure",
                                  "maximum relation uplift", "mean relation uplift", "maximum relation exposure", "fraction of seed artists observed"]}
    update_manifest(args.output / "training.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "compare", "publish"))
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--heads", type=Path)
    parser.add_argument("--parent-score", type=float)
    parser.add_argument("--successor", type=Path)
    parser.add_argument("--catalog-limit", type=int, required=True)
    parser.add_argument("--bank", type=int, default=18_000)
    parser.add_argument("--fit", type=int, default=24_000)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--rounds", type=int, default=96)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if (min(args.bank, args.fit) < 1000 or args.bank + args.fit > 70_000
            or not RANK_BANDS[-1] < args.width <= 400 or args.rounds <= 0 or args.catalog_limit <= 50):
        parser.error("Invalid bank, booster fit, tree count or candidate width")
    anchor_path = args.root / SOURCE
    anchor = xgb.Booster(model_file=str(anchor_path), params={"device": "cpu", "nthread": args.threads})
    if args.mode == "fit":
        args.output.mkdir(parents=True, exist_ok=False)
        fit(args, anchor)
        return
    if args.heads is None or args.parent_score is None:
        parser.error("Evaluation needs a verified metadata-catalog parent and score")
    source = args.output / "category_statistics.npz"
    info = json.loads((args.output / "training.json").read_text())
    if info["catalog_limit"] != args.catalog_limit or digest(source) != info["statistics_sha256"]:
        raise ValueError("The stored categorical statistics or catalog count changed.")
    with np.load(source, allow_pickle=False) as file:
        tables = {k: file[k] for k in file.files}
    factory = partial(EncodedStore, tables=tables, anchor=anchor)
    models = {arm: ProjectedBooster(xgb.Booster(model_file=str(args.output / f"{arm}.ubj"),
                                               params={"device": "cpu", "nthread": args.threads}), arm) for arm in ARMS}
    dependencies = (source, anchor_path)
    if args.mode == "compare":
        compare(args, models, info, arms=ARMS, make_store=factory, extra_inputs=dependencies)
    else:
        if args.successor is None:
            parser.error("Publication needs the new directory")
        publish(args, models, json.loads((args.output / "metrics.json").read_text()),
                make_store=factory, extra_inputs=dependencies)


if __name__ == "__main__":
    main()
