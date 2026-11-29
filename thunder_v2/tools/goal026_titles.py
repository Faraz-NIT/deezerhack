"""Measure multilingual lexical title and catalog retrieval on the frozen Deezer ranker."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from time import monotonic
import unicodedata

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import sparse
import xgboost as xgb

from thunder_residual import Cache, dmatrix, margin, rank_metrics


VALID = 10_000
FIT_START, FIT_END, DEV_END = 60_000, 65_000, 70_000
HEAD, EXTRA = 300, 80
GROUPS = ("exact", "word", "phrase", "char")
TITLED = (0, 1, 4, 5)
MARKS = re.compile(r"[^\w]+", flags=re.UNICODE)
CHANNELS = tuple(f"lexical_{key}" for key in GROUPS)
META_FEATURES = tuple(f"{f}_{s}" for f in ("song_title", "artist_name", "album_title")
                      for s in ("exact", "token_overlap", "substring"))
FEATURES = (
    *CHANNELS, "lexical_sum", "lexical_rank", "base_margin", "xenc3_z",
    "base_rank", "track_pop", "same_seed_artist", "same_seed_album",
    "collab_mean", "collab_max", "seed_count", "scenario", "exact_support",
    *META_FEATURES,
)


def normalize(title):
    if not title:
        return ""
    decomposed = unicodedata.normalize("NFKD", title.casefold())
    clean = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    return " ".join(MARKS.sub(" ", clean.replace("_", " ")).split())[:96]


def terms(title):
    words = title.split()
    if not words:
        return ()
    chars = {
        word[i:i + n]
        for word in words
        for n in (4, 5)
        for i in range(len(word) + 1 - n)
    }
    return (("exact", title), *(("word", w) for w in set(words)),
            *(("phrase", f"{lo} {hi}") for lo, hi in zip(words, words[1:])),
            *(("char", char) for char in chars))


def mmap(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


class TitleIndex:
    def __init__(self, titles, wanted, masks, proc, started):
        self.documents = defaultdict(list)
        terms_seen = {token for title in set(wanted) if title for token in terms(title)}
        keep = np.ones(len(titles), dtype=bool)
        keep[masks["pl"]] = False
        if np.count_nonzero(~keep) != len(masks["pl"]):
            raise ValueError("Every holdout playlist must be distinct.")
        for row in np.flatnonzero(keep):
            for token in set(terms(titles[row])):
                if token in terms_seen:
                    self.documents[token].append(row)
        self.query_tokens = {}
        for title in sorted(set(wanted)):
            groups = {kind: [] for kind in GROUPS}
            for token in sorted(set(terms(title))):
                count = len(self.documents.get(token, ()))
                minimum = {"exact": 1, "word": 3, "phrase": 2, "char": 5}[token[0]]
                if count >= minimum:
                    groups[token[0]].append((count, token))
            groups["char"] = sorted(groups["char"], key=lambda row: (row[0], -len(row[1][1]), row[1]))[:10]
            self.query_tokens[title] = groups

        active = sorted({token for groups in self.query_tokens.values()
                         for group in groups.values() for _, token in group})
        self.lookup = {key: i for i, key in enumerate(active)}
        posting = []
        offsets = [0]
        for key in active:
            group = np.asarray(self.documents[key], dtype=np.int32)
            cap = 8000 if key[0] == "exact" else (3500 if key[0] == "char" else 5000)
            if len(group) > cap:
                group = group[np.linspace(0, len(group) - 1, cap, dtype=np.int64)]
            posting.append(group)
            offsets.append(offsets[-1] + len(group))
        del self.documents
        tracks, ptr = mmap(proc / "train_indices.npy"), mmap(proc / "train_indptr.npy")
        if len(ptr) != len(keep) + 1:
            raise ValueError("Training titles and membership rows must align.")
        self.catalog_size = len(mmap(proc / "track_artist.npy"))
        term_playlists = sparse.csr_matrix((np.ones(offsets[-1], dtype=np.float32), np.concatenate(posting),
                                           np.asarray(offsets)), shape=(len(active), len(keep)))
        playlists = sparse.csr_matrix((np.ones(len(tracks), dtype=np.float32), tracks, ptr),
                                      shape=(len(keep), self.catalog_size), copy=True)
        playlists.sum_duplicates()
        playlists.data.fill(1)
        nonhold_interactions = np.repeat(keep, np.diff(ptr))
        self.population = np.bincount(tracks[nonhold_interactions], minlength=self.catalog_size).astype(np.float32)
        print(f"Indexing {len(active):,} lexical terms from {keep.sum():,} playlists "
              f"({term_playlists.nnz:,} term occurrences) at {monotonic() - started:.0f}s", flush=True)
        self.counts = (term_playlists @ playlists).tocsr()
        self.counts.sort_indices()
        self.mass = np.asarray(self.counts.sum(axis=1)).ravel()
        self.top = []
        pop = self.population
        c = self.counts
        for i in range(c.shape[0]):
            lo, hi = c.indptr[i:i + 2]
            ids, frequency = c.indices[lo:hi], c.data[lo:hi]
            if len(ids) > 512:
                popular = frequency / (pop[ids] + 2) ** 0.27
                specific = frequency / (pop[ids] + 4) ** 0.62
                selection = np.unique(np.r_[np.argpartition(popular, -384)[-384:],
                                            np.argpartition(specific, -192)[-192:]])
                ids = ids[selection]
            self.top.append(ids)
        print(f"Prepared {self.counts.nnz:,} term-track associations in {monotonic() - started:.0f}s", flush=True)

    def channels(self, title, ids):
        values = np.zeros((len(ids), len(GROUPS)), dtype=np.float32)
        c = self.counts
        for j, (kind, tokens) in enumerate(self.query_tokens[title].items()):
            total_weight = 0.0
            for count, token in tokens:
                r = self.lookup[token]
                lo, hi = c.indptr[r:r + 2]
                found = np.searchsorted(c.indices[lo:hi], ids)
                in_bounds = found < hi - lo
                hit = np.flatnonzero(in_bounds)
                valid = hit[c.indices[lo + found[hit]] == ids[hit]]
                weight = np.log1p(890_000 / count) ** 0.55 * count / (count + 6)
                values[valid, j] += c.data[lo + found[valid]] * (weight / max(self.mass[r], 1.0))
                total_weight += weight
            values[:, j] /= max(1.0, total_weight)
        return values

    def shortlist(self, title, seeds, base):
        group_tokens = self.query_tokens[title]
        token_ids = [self.lookup[token] for tokens in group_tokens.values() for _, token in tokens]
        if not token_ids:
            return np.empty(0, dtype=np.int32)
        union = np.unique(np.concatenate([self.top[r] for r in token_ids]))
        union = union[~np.isin(union, np.r_[base, seeds])]
        scores = self.aggregate(self.channels(title, union), union)
        if len(union) > EXTRA:
            take = np.argpartition(scores, -EXTRA)[-EXTRA:]
            union, scores = union[take], scores[take]
        return union[np.lexsort((union, -scores))]

    def aggregate(self, components, ids):
        coefficients = np.asarray((1.5, 1.0, 1.35, 0.8), dtype=np.float32)
        return (components @ coefficients) / (self.population[np.maximum(ids, 0)] + 4) ** 0.35


class Catalog:
    def __init__(self, proc, ids):
        self.art = mmap(proc / "track_artist.npy")
        self.alb = mmap(proc / "track_album.npy")
        self.embeddings = mmap(proc / "collab_i8.npy")
        self.ids = np.unique(ids[ids >= 0])
        cols = ["song_title", "artist_name", "album_title"]
        parquet = pq.ParquetFile(proc / "track_text.parquet")
        values = [[], [], []]
        offset = 0
        lo = 0
        for batch in parquet.iter_batches(batch_size=65_536, columns=cols):
            hi = np.searchsorted(self.ids, offset + len(batch))
            if hi > lo:
                take = pa.array((self.ids[lo:hi] - offset).astype(np.int64))
                for j, entries in enumerate(values):
                    entries.extend(batch.column(j).take(take).to_pylist())
            if hi == len(self.ids):
                break
            lo, offset = hi, offset + len(batch)
        self.names = {}
        self.tokens = {}
        for field, entries in zip(cols, values, strict=True):
            entries.extend([""] * (len(self.ids) - len(entries)))
            normalized = [normalize(title) for title in entries]
            self.names[field] = normalized
            self.tokens[field] = [frozenset(title.split()) for title in normalized]

    def metadata(self, title, ids):
        locations = np.searchsorted(self.ids, ids)
        tokens = frozenset(title.split())
        result = np.zeros((len(ids), len(META_FEATURES)), dtype=np.float32)
        for j, (name, values) in enumerate(self.names.items()):
            row_tokens = self.tokens[name]
            result[:, 3 * j:3 * j + 3] = [
                ((title == values[k]), len(tokens & row_tokens[k]) / max(1, len(tokens | row_tokens[k])),
                 len(values[k]) >= 4 and (values[k] in title or title in values[k]))
                for k in locations
            ]
        return result

    def seed_features(self, ids, seeds):
        if not len(seeds):
            return np.zeros((len(ids), 4), dtype=np.float32)
        art, alb = self.art[seeds], self.alb[seeds]
        vectors = self.embeddings[ids].astype(np.float32)
        seed_vec = self.embeddings[seeds].astype(np.float32)
        d = np.linalg.norm(vectors, axis=1, keepdims=True)
        ds = np.linalg.norm(seed_vec, axis=1, keepdims=True)
        vectors /= np.maximum(d, 1)
        seed_vec /= np.maximum(ds, 1)
        similarities = vectors @ seed_vec.T
        return np.column_stack((np.isin(self.art[ids], art[art >= 0]), np.isin(self.alb[ids], alb[alb >= 0]),
                                similarities.mean(axis=1), similarities.max(axis=1)))


def base_scores(root, masks, rows, threads):
    residual = root / "experiment_parallel/residual-xenc3"
    if len(rows) == VALID and rows[0] == 0:
        return (mmap(residual / "validation_ids.npy"), mmap(residual / "validation_scores.npy"))
    recipe = json.loads((residual / "recipe.json").read_text(encoding="utf-8"))
    cache = Cache(root, recipe["extra"])
    checkpoint = xgb.Booster(model_file=str(root / recipe["checkpoint"]))
    checkpoint.set_param({"device": "cpu", "nthread": threads})
    model = xgb.Booster(model_file=str(residual / "residual.ubj"))
    model.set_param({"device": "cpu", "nthread": threads})
    out_ids = np.empty((len(rows), HEAD), dtype=np.int32)
    out_scores = np.empty((len(rows), HEAD), dtype=np.float32)
    for lo in range(0, len(rows), 500):
        idx = rows[lo:lo + 500]
        part = cache.make(idx, checkpoint, recipe["mode"], threads)
        base = margin(part, recipe["anchor"])
        mat = dmatrix(part, idx, masks, threads, base)
        pred = model.predict(mat, iteration_range=(0, recipe["trees"])).reshape(base.shape)
        out_ids[lo:lo + len(idx)], out_scores[lo:lo + len(idx)] = part[1], base + recipe["weight"] * (pred - base)
    return out_ids, out_scores


def prepare(root, masks, rows, titles, base, index, start):
    raw_candidate = mmap(root / "feat/v3_holdout_cand.npy")
    anchor = mmap(root / "xenc/v3_holdout_xenc3.npy")
    selected_titles = [titles[masks["pl"][row]] if masks["scenario"][row] in TITLED else "" for row in rows]
    base_ids, base_scores = base
    own = np.argsort(-np.where(base_ids >= 0, base_scores, -1e9), axis=1)
    base_ids = np.take_along_axis(base_ids, own, axis=1)
    base_scores = np.take_along_axis(base_scores, own, axis=1)
    width = HEAD + EXTRA
    combined = np.full((len(rows), width), -1, dtype=np.int32)
    combined[:, :HEAD] = base_ids
    for i, (row, title) in enumerate(zip(rows, selected_titles, strict=True)):
        if title:
            seed = masks["seed_idx"][masks["seed_ptr"][row]:masks["seed_ptr"][row + 1]]
            extra = index.shortlist(title, seed, base_ids[i])
            combined[i, HEAD:HEAD + len(extra)] = extra
    catalog = Catalog(root / "proc", combined)
    features = np.full((*combined.shape, len(FEATURES)), np.nan, dtype=np.float32)
    labels = np.zeros(combined.shape, dtype=np.uint8)
    prior = np.full(combined.shape, -4.5, dtype=np.float32)
    prior[:, :HEAD] = base_scores
    oracle = np.zeros((len(rows), 3), dtype=np.float32)
    for i, (row, title) in enumerate(zip(rows, selected_titles, strict=True)):
        item = combined[i]
        valid = item >= 0
        ids = item[valid]
        hidden = masks["hid_idx"][masks["hid_ptr"][row]:masks["hid_ptr"][row + 1]]
        labels[i, valid] = np.isin(ids, hidden)
        base_hits, union_hits = labels[i, :HEAD].sum(), labels[i].sum()
        new_hits = np.count_nonzero(labels[i, HEAD:] & ~np.isin(item[HEAD:], raw_candidate[row]))
        oracle[i] = np.asarray((base_hits, union_hits, new_hits)) / len(hidden)
        if not title:
            continue
        components = index.channels(title, ids)
        lexical = index.aggregate(components, ids)
        lexical_pos = np.argsort(np.argsort(-lexical, kind="stable"), kind="stable")
        lognames = np.log1p(components * 1e5)
        seeds = masks["seed_idx"][masks["seed_ptr"][row]:masks["seed_ptr"][row + 1]]
        raw = raw_candidate[row]
        order = np.argsort(raw)
        j = np.searchsorted(raw, ids, sorter=order).clip(0, len(raw) - 1)
        present = raw[order[j]] == ids
        xenc = np.where(present, anchor[row, order[j], 1], np.nan)
        current = np.flatnonzero(valid)
        is_current = current < HEAD
        quality = np.where(is_current, current, np.nan)
        text = catalog.metadata(title, ids)
        same = catalog.seed_features(ids, seeds)
        exact = index.query_tokens[title]["exact"]
        constant = np.ones(len(ids), dtype=np.float32)
        features[i, valid] = np.column_stack((
            lognames, np.log1p(1e5 * lexical), 1 / np.sqrt(1 + lexical_pos), prior[i, valid], xenc,
            quality, np.log1p(index.population[ids]), same, constant * len(seeds),
            constant * masks["scenario"][row], constant * np.log1p(exact[0][0] if exact else 0), text,
        ))
    prior[combined < 0] = -15.0
    print(f"Prepared {len(rows):,} queries, {len(catalog.ids):,} unique candidate tracks at "
          f"{monotonic() - start:.0f}s", flush=True)
    return combined, prior, labels, features, oracle


def matrix(panel, selected, threads, *, train=False):
    _, prior, labels, features, _ = panel
    width = features.shape[1]
    options = dict(data=features[selected].reshape(-1, features.shape[2]), base_margin=prior[selected].ravel(),
                   qid=np.repeat(np.arange(len(selected)), width), nthread=threads, feature_names=list(FEATURES))
    if train:
        return xgb.QuantileDMatrix(max_bin=64, label=labels[selected].ravel(), **options)
    return xgb.DMatrix(**options)


def metric(panel, hidden, rows, delta=None, weight=0.0):
    ids, prior, _, _, _ = panel
    if delta is None or not weight:
        ids, scores = ids[:, :HEAD], prior[:, :HEAD]
    else:
        scores = prior + weight * delta
    stable = np.argsort(-np.where(ids >= 0, scores, -1e9), axis=1, kind="stable")
    rank_order = np.take_along_axis(ids, stable[:, :50], axis=1)
    fake = np.broadcast_to(np.arange(50, 0, -1, dtype=np.float32), rank_order.shape)
    return rank_metrics(rank_order, fake, hidden, rows)


def oracle_metrics(panel, masks, rows):
    _, _, _, _, values = panel
    out = {}
    for scenario in range(6):
        part = values[masks["scenario"][rows] == scenario]
        out[scenario] = dict(zip(("base_recall", "union_recall", "novel_beyond_600"), map(float, part.mean(axis=0))))
    return out


def run(args):
    start = monotonic()
    root = args.root
    proc = root / "proc"
    with np.load(proc / "holdout.npz", allow_pickle=False) as archive:
        masks = {name: archive[name] for name in ("hid_ptr", "hid_idx", "seed_ptr", "seed_idx", "pl", "scenario")}
    titles = list(map(normalize, pq.read_table(proc / "train_meta.parquet", columns=["title"])["title"].to_pylist()))
    development = np.arange(FIT_START, DEV_END)
    validation = np.arange(VALID)
    names = [titles[masks["pl"][row]] for row in np.r_[development, validation] if masks["scenario"][row] in TITLED]
    index = TitleIndex(titles, names, masks, proc, start)
    b = base_scores(root, masks, development, args.threads)
    panel = prepare(root, masks, development, titles, b, index, start)
    titled = np.isin(masks["scenario"][development], TITLED)
    fit = np.flatnonzero(titled & (development < FIT_END))
    dev = np.flatnonzero(titled & (development >= FIT_END))
    fitmat = matrix(panel, fit, args.threads, train=True)
    devmat = matrix(panel, dev, args.threads)
    depth = 4
    options = dict(objective="rank:ndcg", tree_method="hist", max_depth=depth, eta=0.10,
                   min_child_weight=20, max_bin=64, subsample=0.9, colsample_bytree=0.9,
                   reg_lambda=8.0, nthread=args.threads, lambdarank_pair_method="topk",
                   lambdarank_num_pair_per_sample=28, seed=426)
    model = xgb.train(options, fitmat, num_boost_round=args.rounds)
    del fitmat
    print(f"Trained {args.rounds} CPU boosting rounds in {monotonic() - start:.0f}s", flush=True)
    sliced = tuple(p[FIT_END - FIT_START:] for p in panel)
    tune_rows = development[FIT_END - FIT_START:]
    scores = {"baseline": metric(sliced, masks, tune_rows)}
    best = (scores["baseline"]["overall"]["score"], 0, 0.0)
    for trees in sorted({args.rounds // 3, args.rounds * 2 // 3, args.rounds}):
        raw = model.predict(devmat, iteration_range=(0, trees)).reshape(len(dev), -1)
        residual = np.zeros(sliced[1].shape, dtype=np.float32)
        residual[dev - (FIT_END - FIT_START)] = raw - panel[1][dev]
        for weight in (0.33, 0.66, 1.0, 1.5):
            result = metric(sliced, masks, tune_rows, residual, weight)
            scores[f"{trees}_{weight:.2f}"] = result
            if result["overall"]["score"] > best[0]:
                best = (result["overall"]["score"], trees, weight)
    dev_oracle = oracle_metrics(sliced, masks, tune_rows)
    del panel, devmat, sliced, b
    print(f"Independent development chose {best[1]} trees at {best[2]:.2f}; score {best[0]:.8f}", flush=True)
    baseline = base_scores(root, masks, validation, args.threads)
    val = prepare(root, masks, validation, titles, baseline, index, start)
    true_base = rank_metrics(*baseline, masks, validation)
    reproduced = metric(val, masks, validation)
    expected = 0.22492408842021955
    if max(abs(true_base["overall"]["score"] - expected),
           abs(reproduced["overall"]["score"] - expected)) > 2e-6:
        raise ValueError("The winning frozen checkpoint did not reproduce on the original validation.")
    test_titled = np.flatnonzero(np.isin(masks["scenario"][validation], TITLED))
    delta = np.zeros(val[1].shape, dtype=np.float32)
    if best[1]:
        m = matrix(val, test_titled, args.threads)
        raw = model.predict(m, iteration_range=(0, best[1])).reshape(len(test_titled), -1)
        delta[test_titled] = raw - val[1][test_titled]
    chosen = metric(val, masks, validation, delta, best[2])
    result = {"fit_window": [FIT_START, FIT_END], "development_window": [FIT_END, DEV_END],
              "validation_window": [0, VALID], "trials": scores,
              "selection": {"trees": best[1], "weight": best[2]}, "validation_baseline": true_base,
              "validation_selected": chosen, "oracle_validation": oracle_metrics(val, masks, validation),
              "oracle_development": dev_oracle, "feature_names": FEATURES}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    model.save_model(args.output / "title_residual.ubj")
    np.savez_compressed(args.output / "validation_scores.npz", ids=val[0], scores=val[1] + best[2] * delta)
    print(json.dumps({"base": true_base["overall"], "selected": chosen["overall"],
                      "oracle_validation": result["oracle_validation"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=90)
    args = parser.parse_args()
    if args.rounds < 3 or args.threads < 1:
        parser.error("Use at least three boosting rounds and a positive thread count.")
    run(args)


if __name__ == "__main__":
    main()
