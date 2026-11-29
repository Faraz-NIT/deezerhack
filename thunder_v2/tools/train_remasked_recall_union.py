"""Train fresh-mask rankers with complementary playlist and title retrieval; audit once."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
import xgboost as xgb

from remask_recall_benchmark import CATALOG, COUNTS, TITLE


WIDTH = 400
DISCOUNT = 1 / np.log2(np.arange(2, 52))
IDEAL = np.r_[0.0, np.cumsum(DISCOUNT)]
FEATURES = (
    "native_dot",
    "native_relative",
    "native_rank",
    "neighbor_vote",
    "neighbor_rank",
    "title_vote",
    "title_rank",
    "popularity",
    "training_frequency",
    "seed_artist",
    "seed_album",
    "native_artist_count",
    "native_album_count",
    "scenario",
    "seed_count",
    "title_donors",
    "max_donor_similarity",
    "seed_donor_count",
)


def title_key(text):
    text = unicodedata.normalize("NFKC", text or "").casefold()
    return " ".join(re.findall(r"\w+|[^\w\s]", text))


def top(ids, scores, k):
    if len(ids) > k:
        threshold = np.partition(scores, -k)[-k]
        keep = scores >= threshold
        ids, scores = ids[keep], scores[keep]
    order = np.lexsort((ids, -scores))[:k]
    return ids[order], scores[order]


def positions(ids, source_ids, source_scores):
    loc = np.searchsorted(ids, source_ids)
    reciprocal = np.zeros(len(ids), np.float32)
    value = np.zeros(len(ids), np.float32)
    reciprocal[loc] = 1 / np.sqrt(1 + np.arange(len(loc)))
    value[loc] = source_scores
    return reciprocal, value


class Donors:
    def __init__(self, root):
        proc = root / "proc"
        self.names = (
            pq.read_table(proc / "train_meta.parquet", columns=["title"])
            .column(0)
            .to_pylist()
        )
        tgt = np.load(proc / "holdout.npz")["pl"]
        ptr = np.load(proc / "train_indptr.npy")
        tracks = np.load(proc / "train_indices.npy")
        active = np.ones(len(ptr) - 1, bool)
        active[tgt] = False
        self.rows = np.flatnonzero(active)
        source = sparse.csr_matrix(
            (np.ones(len(tracks), np.float32), tracks, ptr),
            shape=(len(active), int(tracks.max()) + 1),
        )
        self.train = source[active, :CATALOG].tocsr()
        self.train.sum_duplicates()
        self.train.data.fill(1.0)
        self.inverted = self.train.T.tocsr()
        self.df = np.diff(self.inverted.indptr)
        self.idf = np.log1p((len(self.rows) + 1) / (self.df + 1))
        self.norm = (12.0 + np.diff(self.train.indptr)) ** -0.35
        self.title_to_id = {}
        groups, local = [], []
        for i, row in enumerate(self.rows):
            title = title_key(self.names[row])
            if not title:
                continue
            group = self.title_to_id.setdefault(title, len(self.title_to_id))
            local.append(i)
            groups.append(group)
        self.title_count = np.bincount(groups, minlength=len(self.title_to_id))
        name_incidence = sparse.csr_matrix(
            (np.ones(len(local), np.float32), (groups, local)),
            shape=(len(self.title_count), len(self.rows)),
        )
        self.title_songs = (name_incidence @ self.train).tocsr()
        self.art = np.load(proc / "track_artist.npy", mmap_mode="r")
        self.alb = np.load(proc / "track_album.npy", mmap_mode="r")
        self.pop = np.load(proc / "track_poprank.npy", mmap_mode="r")
        self.embedding = np.load(root / "nn/out_v2/item_emb.npy", mmap_mode="r")
        self.bias = np.load(root / "nn/out_v2/item_bias.npy", mmap_mode="r")
        print(
            "Training-only donors, edges, titles",
            len(self.rows),
            self.train.nnz,
            len(self.title_count),
            flush=True,
        )

    @lru_cache(maxsize=40_000)
    def by_title(self, group):
        if group < 0:
            return np.empty(0, np.int32), np.empty(0, np.float32)
        a, b = self.title_songs.indptr[group : group + 2]
        ids = self.title_songs.indices[a:b]
        vals = self.title_songs.data[a:b] / (self.title_count[group] + 5)
        return top(ids, vals, 170)

    def neighbors(self, seed):
        empty = (np.empty(0, np.int32), np.empty(0, np.float32), 0.0, 0)
        if not len(seed):
            return empty
        chunks, weights = [], []
        for track in np.unique(seed[seed < CATALOG]):
            left, right = self.inverted.indptr[track : track + 2]
            if left != right:
                chunks.append(self.inverted.indices[left:right])
                weights.append(np.full(right - left, self.idf[track], np.float32))
        if not chunks:
            return empty
        donors, inverse = np.unique(np.concatenate(chunks), return_inverse=True)
        sims = np.bincount(inverse, weights=np.concatenate(weights)) * self.norm[donors]
        qmax, total = sims.max(), len(donors)
        donors, sims = top(donors, sims, 80)
        song_chunks, vote_chunks = [], []
        for donor, similarity in zip(donors, sims, strict=True):
            left, right = self.train.indptr[donor : donor + 2]
            songs = self.train.indices[left:right]
            song_chunks.append(songs)
            vote_chunks.append(
                np.full(
                    len(songs), (similarity / qmax) ** 3 * self.norm[donor], np.float32
                )
            )
        songs, inverse = np.unique(np.concatenate(song_chunks), return_inverse=True)
        vote = np.bincount(inverse, weights=np.concatenate(vote_chunks))
        eligible = ~np.isin(songs, seed)
        songs, vote = top(songs[eligible], vote[eligible], 250)
        if len(vote):
            vote = vote / max(vote[0], 1e-6)
        return songs, vote, qmax, total

    def row(
        self,
        scene,
        alias,
        seed,
        native,
        native_scores,
        query,
        official_title=None,
        extra_ids=(),
    ):
        seed = seed[seed >= 0]
        title = self.names[alias] if official_title is None else official_title
        group = self.title_to_id.get(title_key(title), -1) if TITLE[scene] else -1
        title_ids, title_vals = self.by_title(group)
        allowed = ~np.isin(title_ids, seed)
        title_ids, title_vals = title_ids[allowed], title_vals[allowed]
        knn, knn_values, max_sim, n_donors = self.neighbors(seed)
        ids = np.unique(
            np.concatenate(
                (native, knn, title_ids, np.asarray(extra_ids, dtype=np.int32))
            )
        ).astype(np.int32)
        nr, _ = positions(ids, native, native_scores)
        kr, kv = positions(ids, knn, knn_values)
        tr, tv = positions(ids, title_ids, title_vals)
        dot = np.empty(len(ids), np.float32)
        dot[np.searchsorted(ids, native)] = native_scores
        outside = nr == 0
        if outside.any():
            ext = ids[outside]
            dot[outside] = (
                self.embedding[ext].astype(np.float32) @ query + self.bias[ext]
            )
        a, b = self.art[ids], self.alb[ids]

        def matches(groups, reference):
            if not len(reference):
                return np.zeros(len(ids))
            ref, lenref = np.unique(reference[reference >= 0], return_counts=True)
            if not len(ref):
                return np.zeros(len(ids))
            pos = np.searchsorted(ref, groups).clip(max=len(ref) - 1)
            return np.where(ref[pos] == groups, lenref[pos], 0)

        span = max(float(native_scores[0] - native_scores[49]), 0.05)
        columns = (
            dot,
            (dot - native_scores[49]) / span,
            nr,
            kv,
            kr,
            tv,
            tr,
            np.log1p(np.maximum(self.pop[ids], 0)),
            np.log1p(self.df[ids]),
            matches(a, self.art[seed]),
            matches(b, self.alb[seed]),
            matches(a, self.art[native[:50]]),
            matches(b, self.alb[native[:50]]),
            np.full(len(ids), scene),
            np.full(len(ids), len(seed)),
            np.full(len(ids), np.log1p(self.title_count[group]) if group >= 0 else 0),
            np.full(len(ids), max_sim),
            np.full(len(ids), np.log1p(n_donors)),
        )
        return ids, np.column_stack(columns).astype(np.float32)


def prepare(root, fresh, out):
    with np.load(fresh / "panels.npz") as f:
        p = dict(f)
    with np.load(fresh / "native.npz") as f:
        native, scores = f["ids"], f["scores"]
    q = np.load(fresh / "queries.npy", mmap_mode="r")
    source = Donors(root)
    ids, features, labels, ptr = [], [], [], [0]
    for i, scene in enumerate(p["scenario"]):
        songs, x = source.row(
            scene, p["aliases"][i], p["seeds"][i], native[i], scores[i], q[i]
        )
        truth = p["hid_idx"][p["hid_ptr"][i] : p["hid_ptr"][i + 1]]
        features.append(x.astype(np.float16))
        ids.append(songs)
        labels.append(np.isin(songs, truth))
        ptr.append(ptr[-1] + len(songs))
        if (i + 1) % 3000 == 0:
            print("Candidate rows", i + 1, ptr[-1], flush=True)
    np.save(out / "features.npy", np.concatenate(features))
    np.save(out / "labels.npy", np.concatenate(labels))
    np.save(out / "ids.npy", np.concatenate(ids))
    np.save(out / "offsets.npy", np.asarray(ptr))


def metric(values):
    a, b = map(float, values[:2])
    return {"ndcg": a, "recall": b, "score": 2 * a * b / (a + b) if a + b else 0.0}


def outcome(p, index, top):
    out = np.empty((len(index), 3))
    for j, i in enumerate(index):
        truth = p["hid_idx"][p["hid_ptr"][i] : p["hid_ptr"][i + 1]]
        hits = np.isin(top[j], truth)
        if (
            len(set(top[j])) != 50
            or np.intersect1d(top[j], p["seeds"][i]).size
            or top[j].min() < 0
            or top[j].max() >= CATALOG
        ):
            raise ValueError(f"Invalid output at playlist {i}")
        out[j] = [
            hits @ DISCOUNT / IDEAL[min(len(truth), 50)],
            hits.sum() / len(truth),
            hits.sum(),
        ]
    return out


def summary(p, rows, outcome):
    scenes = p["scenario"][rows]
    lengths = np.diff(p["hid_ptr"])[rows]
    a = np.stack([outcome[scenes == s].mean(axis=0) for s in range(6)])
    return {
        "official_mix": metric((COUNTS / 7000) @ a),
        "plain": metric(outcome.mean(axis=0)),
        "long_over_50": metric(outcome[lengths > 50].mean(axis=0)),
        "short_at_most_10": metric(outcome[lengths <= 10].mean(axis=0)),
        "total_hidden_hits": int(outcome[:, 2].sum()),
        "long_playlists": int((lengths > 50).sum()),
    }


def fit(args):
    folder = args.out
    with np.load(args.fresh / "panels.npz") as f:
        p = dict(f)
    with np.load(args.fresh / "native.npz") as f:
        native = f["ids"]
    x, y, songs, ptr = (
        np.load(folder / (name + ".npy"), mmap_mode="r")
        for name in ("features", "labels", "ids", "offsets")
    )
    role = p["role"]
    fit_rows = np.flatnonzero(role == "fit")
    if not np.array_equal(fit_rows, np.arange(len(fit_rows))):
        raise ValueError("Unexpected fit layout")
    end = ptr[len(fit_rows)]
    length = np.diff(p["hid_ptr"])
    train = xgb.DMatrix(x[:end], label=y[:end], feature_names=list(FEATURES), nthread=3)
    others = xgb.DMatrix(x[end:], feature_names=list(FEATURES), nthread=3)
    # Three predeclared fits have identical features and capacity, changing only playlist weights.
    by_objective = {
        "ordinary": np.ones(len(fit_rows)),
        "recall": 1 / (8 + length[fit_rows]),
        "long_stress": 1 + 1.5 * (length[fit_rows] > 50),
    }
    fitted = {}
    for name, weights in by_objective.items():
        train.set_weight(
            np.repeat(weights / weights.mean(), np.diff(ptr)[: len(fit_rows)])
        )
        model = xgb.train(
            dict(
                objective="binary:logistic",
                max_depth=6,
                eta=0.09,
                subsample=0.9,
                colsample_bytree=0.9,
                max_bin=96,
                tree_method="hist",
                device="cuda",
                nthread=3,
                seed=21672,
            ),
            train,
            num_boost_round=130,
        )
        model.save_model(folder / (name + ".ubj"))
        fitted[name] = model.predict(others)
        print("Trained", name, flush=True)
    fixed_search = ["ordinary", "recall", "long_stress"]
    report = {
        "split": json.loads((args.fresh / "split.json").read_text()),
        "features": FEATURES,
        "configuration": {
            "native": 400,
            "neighbors": 250,
            "exact_title": 170,
            "trees": 130,
            "depth": 6,
        },
        "reference": "https://www.cs.toronto.edu/~mvolkovs/recsys2018_challenge.pdf",
        "training_candidates": int(end),
        "training_positives": int(y[:end].sum()),
    }
    for label in ("selection", "audit"):
        rows = np.flatnonzero(role == label)
        predictions = {"native": native[rows, :50]}
        generated = {
            k: []
            for k in [
                "rrf",
                *fixed_search,
                "same_candidates",
                "long_stress_same_candidates",
                "recall_same_candidates",
            ]
        }
        unique_outside_hits = 0
        for j, i in enumerate(rows):
            sl = slice(ptr[i], ptr[i + 1])
            ds = slice(ptr[i] - end, ptr[i + 1] - end)
            pool = songs[sl]
            feat = x[sl]
            in_native = feat[:, 2] > 0
            unique_outside_hits += int(y[sl][~in_native].sum())
            rrf = np.zeros(len(pool))
            for col in (2, 4, 6):
                nz = feat[:, col] > 0
                rrf[nz] += 1 / (60 + 1 / feat[nz, col].astype(np.float64) ** 2)
            generated["rrf"].append(top(pool, rrf, 50)[0])
            for method in fixed_search:
                actual = fitted[method][ds]
                generated[method].append(top(pool, actual, 50)[0])
                key = (
                    "same_candidates"
                    if method == "ordinary"
                    else method + "_same_candidates"
                )
                generated[key].append(top(pool[in_native], actual[in_native], 50)[0])
        predictions.update({k: np.asarray(v) for k, v in generated.items()})
        values = {k: outcome(p, rows, ranks) for k, ranks in predictions.items()}
        results = {k: summary(p, rows, v) for k, v in values.items()}
        if label == "selection":
            # Decide with ordinary (unweighted) macro recall, before reading audit outcomes.
            selected = max(fixed_search, key=lambda k: results[k]["plain"]["recall"])
            report["selected"] = selected
            (folder / "locked.json").write_text(
                json.dumps({"selected": selected, "selection": results}, indent=2)
            )
        comparison = (
            "same_candidates"
            if selected == "ordinary"
            else selected + "_same_candidates"
        )
        base = predictions[comparison]
        challenger = predictions[selected]
        added = removed = changed = members = 0
        long_added = long_removed = 0
        for j, i in enumerate(rows):
            truth = set(p["hid_idx"][p["hid_ptr"][i] : p["hid_ptr"][i + 1]])
            before, after = set(base[j]), set(challenger[j])
            a = len((after - before) & truth)
            b = len((before - after) & truth)
            added += a
            removed += b
            members += len(after - before)
            changed += after != before
            if len(truth) > 50:
                long_added += a
                long_removed += b
        rng = np.random.default_rng(6792)
        paired = []
        d = values[selected] - values[comparison]
        for _ in range(1000):
            paired.append(d[rng.integers(len(d), size=len(d)), 1].mean())
        results["candidate_expansion"] = {
            "comparison": comparison,
            "gained_hits": added,
            "lost_hits": removed,
            "long_gained_hits": long_added,
            "long_lost_hits": long_removed,
            "changed_playlists": changed,
            "new_members": members,
            "unique_hits_offered_outside_native_400": unique_outside_hits,
            "macro_recall_delta_ci95": np.quantile(paired, [0.025, 0.975]).tolist(),
        }
        report[label] = results
        np.savez_compressed(
            folder / (label + "_ranks.npz"),
            rows=p["rows"][rows],
            aliases=p["aliases"][rows],
            **predictions,
        )
        (folder / "metrics.json").write_text(json.dumps(report, indent=2))
        print(
            label,
            selected,
            results[selected]["plain"],
            results["candidate_expansion"],
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.home() / "dz")
    ap.add_argument("--fresh", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage", choices=("prepare", "fit", "all"), default="all")
    args = ap.parse_args()
    if args.stage != "fit":
        args.out.mkdir(parents=True, exist_ok=False)
        prepare(args.root, args.fresh, args.out)
    if args.stage != "prepare":
        fit(args)
