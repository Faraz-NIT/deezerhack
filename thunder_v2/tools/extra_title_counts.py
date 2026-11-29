"""Measure the marginal value of 80k extra title donors on the released R16."""

from collections import Counter
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
import xgboost as xgb

from train_remasked_recall_union import CATALOG, TITLE, title_key, top
from transfer_combined_recall import panel, write
from transfer_remasked_recall import measure


ROOT = Path.home() / "dz"
OUT = Path("/dev/shm/deezer_public_recall_resume/extra_title")
ARMS = ("old890", "plus970")
SPLITS = ("separate", "development", "fixed", "reserve", "test")
TAIL, OFFERS, FEATURES = 10, 12, 17
GATES = (None, 0.0, 0.015, 0.035, 0.075)


@lru_cache(maxsize=250000)
def words(title):
    return tuple(sorted({t for t in re.findall(r"[^\W_]+", title) if len(t) >= 2}))


class Counts:
    def __init__(self, names, needed, original, extra):
        self.name_ids = {name: i for i, name in enumerate(sorted(set(names) | needed))}
        title_ids = np.fromiter((self.name_ids[n] for n in names), dtype=np.int32)
        keys = list(self.name_ids)
        df = np.bincount(title_ids[original], minlength=len(keys))
        freq = Counter()
        for name, count in zip(keys, df, strict=True):
            if count:
                for token in words(name):
                    freq[token] += int(count)
        self.query_tokens = {
            n: sorted(
                (w for w in words(n) if 4 <= freq[w] <= 32000),
                key=lambda w: (freq[w], w),
            )[:2]
            for n in needed
        }
        exact = {n: i for i, n in enumerate(sorted(needed - {""}))}
        vocabulary = sorted({w for ws in self.query_tokens.values() for w in ws})
        tokens = {w: len(exact) + i for i, w in enumerate(vocabulary)}
        ng = len(exact) + len(tokens)
        pairs = [
            (g, i)
            for n, i in self.name_ids.items()
            for g in ([exact[n]] if n in exact else [])
            + [tokens[w] for w in words(n) if w in tokens]
        ]
        a, b = np.array(pairs, dtype=np.int32).T
        incidence = sparse.csr_matrix(
            (np.ones(len(a), np.float32), (a, b)), shape=(ng, len(keys))
        )
        self.groups = {
            n: ([exact[n]] if n else [-1]) + [tokens[w] for w in self.query_tokens[n]]
            for n in needed
        }
        self.weight = {
            tokens[w]: np.log(1 + len(original) / freq[w]) ** 2 for w in tokens
        }
        proc = ROOT / "proc"
        ptr = np.load(proc / "train_indptr.npy", mmap_mode="r")
        songs = np.load(proc / "train_indices.npy", mmap_mode="r")
        mat = sparse.csr_matrix(
            (np.ones(len(songs), np.float32), songs, ptr),
            shape=(len(ptr) - 1, max(CATALOG, int(songs.max()) + 1)),
        )

        def fit(rows):
            x = mat[rows, :CATALOG].tocsr()
            x.sum_duplicates()
            x.data.fill(1)
            inc = incidence[:, title_ids[rows]]
            counts = (inc @ x).tocsr()
            counts.sort_indices()
            return counts, np.asarray(inc.sum(axis=1)).ravel()

        old, old_n = fit(original)
        addon, extra_n = fit(extra)
        new = (old + addon).tocsr()
        new.sort_indices()
        self.mats, self.n = (old, new), (old_n, old_n + extra_n)
        self.meta = dict(
            original_playlists=len(original),
            extra_playlists=len(extra),
            queried_titles=len(needed),
            exact_groups=len(exact),
            token_groups=len(tokens),
            old_counts=old.nnz,
            expanded_counts=new.nnz,
        )

    @lru_cache(maxsize=40000)
    def shortlist(self, arm, group):
        m = self.mats[arm]
        a, b = m.indptr[group : group + 2]
        return top(m.indices[a:b], m.data[a:b], 140)[0]

    def get(self, arm, group, ids):
        m = self.mats[arm]
        a, b = m.indptr[group : group + 2]
        cols, vals = m.indices[a:b], m.data[a:b]
        if not len(cols):
            return np.zeros(len(ids), np.float32)
        loc = np.minimum(np.searchsorted(cols, ids), len(cols) - 1)
        return np.where(cols[loc] == ids, vals[loc], 0)

    def candidates(
        self, arm, name, seed, parent, native, logits, scene, artists, albums, pop
    ):
        exact, *tokens = self.groups[name]
        groups = [g for g in (exact, *tokens) if g >= 0 and self.n[arm][g] > 0]
        if not groups:
            return None
        ids = np.unique(
            np.concatenate([parent, *[self.shortlist(arm, g) for g in groups]])
        )
        ids = ids[~np.isin(ids, seed)]
        n = self.n[arm][exact] if exact >= 0 else 0
        exact_ct = self.get(arm, exact, ids) if n else np.zeros(len(ids))
        tok, tokenpeak, wsum, terms = np.zeros(len(ids)), np.zeros(len(ids)), 0.0, 0
        for g in tokens:
            dt = self.n[arm][g]
            if dt:
                probs = self.get(arm, g, ids) / (dt + 8)
                w = self.weight[g]
                tok += w * probs
                tokenpeak = np.maximum(tokenpeak, probs)
                wsum += w
                terms += 1
        tok /= max(wsum, 1e-8)
        ex = exact_ct / (n + 8)
        mix = ex + 8 / (n + 8) * tok
        if not np.any(mix > 0):
            return None
        hits = np.flatnonzero(mix > 0)
        by_count = hits[np.lexsort((ids[hits], -mix[hits]))]
        raw = ids[by_count[:100]]
        lookup = np.argsort(native, kind="stable")
        at = np.searchsorted(native[lookup], ids).clip(max=len(native) - 1)
        loc = lookup[at]
        found = native[loc] == ids
        rr = np.where(found, 1 / np.sqrt(loc + 1), 0.0)
        ndot = np.where(
            found, (logits[loc] - logits[49]) / max(logits[0] - logits[49], 0.05), -2.0
        )
        rel = np.zeros(len(ids))
        rel[by_count] = 1 / np.sqrt(1 + np.arange(len(by_count)))
        eligible = ~np.isin(ids, parent) & (mix > 0)
        ranked = by_count[eligible[by_count]]
        # Include six direct title offers plus six supported by the independent native score.
        consensus = np.flatnonzero(eligible)
        consensus = consensus[
            np.lexsort((ids[consensus], -(rel[consensus] + 2 * rr[consensus])))
        ]
        offers = np.asarray(
            list(dict.fromkeys([*ranked[:6], *consensus, *ranked]))[:OFFERS],
            dtype=np.int32,
        )
        idx = np.r_[np.searchsorted(ids, parent[-TAIL:]), offers]
        songs = ids[idx]

        def support(field, against):
            ref = field[against]
            return ((ref[None, :] == field[songs][:, None]) & (ref[None, :] >= 0)).sum(
                1
            )

        ranks = np.r_[np.arange(51 - TAIL, 51), np.zeros(len(offers))]
        features = np.column_stack(
            (
                np.log1p(exact_ct[idx]),
                ex[idx],
                tok[idx],
                tokenpeak[idx],
                mix[idx],
                rel[idx],
                np.full(len(idx), np.log1p(n)),
                np.full(len(idx), terms),
                rr[idx],
                ndot[idx],
                np.log1p(np.maximum(0, pop[songs])),
                support(artists, seed),
                support(albums, seed),
                support(artists, parent[:40]),
                support(albums, parent[:40]),
                np.full(len(idx), scene),
                ranks,
            )
        )
        return songs, features, raw


def render(p, split, names, counts, artists, albums, pop):
    cache = ROOT / "nn/out_v2"
    prefix = "test" if split == "test" else "holdout"
    native = np.load(cache / (prefix + "_ix.npy"), mmap_mode="r")
    logits = np.load(cache / (prefix + "_sc.npy"), mmap_mode="r")
    size = len(p["rows"])
    data = []
    for arm in range(2):
        ids = np.full((size, TAIL + OFFERS), -1, np.int32)
        x = np.zeros((*ids.shape, FEATURES), np.float32)
        raw = np.full((size, 100), -1, np.int32)
        for i, row in enumerate(p["rows"]):
            if not TITLE[p["scenario"][i]] or not names[i]:
                continue
            seed = p["seeds"][i]
            seed = seed[seed >= 0]
            bank = counts.candidates(
                arm,
                names[i],
                seed,
                p["parent"][i],
                native[row][:500],
                logits[row][:500],
                p["scenario"][i],
                artists,
                albums,
                pop,
            )
            if bank:
                songs, features, top100 = bank
                ids[i, : len(songs)] = songs
                x[i, : len(songs)] = features
                raw[i, : len(top100)] = top100
        data.append((ids, x, raw))
    print("rendered", split, size, flush=True)
    return data


def fit(p, data):
    xx, yy = [], []
    groups = np.flatnonzero((p["rows"] >= 70000) & (p["rows"] < 76000))
    for ids, x, raw in data:
        for i in groups:
            valid = ids[i] >= 0
            if not valid.any():
                continue
            a, b = p["hid_ptr"][i : i + 2]
            xx.append(x[i, valid])
            yy.append(np.isin(ids[i, valid], p["hid_idx"][a:b]))
    X, y = np.concatenate(xx), np.concatenate(yy)
    model = xgb.train(
        dict(
            objective="binary:logistic",
            tree_method="hist",
            eta=0.055,
            max_depth=4,
            min_child_weight=22,
            reg_lambda=12,
            max_bin=64,
            nthread=3,
            seed=49197,
        ),
        xgb.DMatrix(X, label=y, nthread=3),
        115,
    )
    model.save_model(OUT / "shared_admission.ubj")
    print("fitted", len(y), flush=True)
    return model, len(y)


def action(data, model):
    ids, x, raw = data
    v = model.inplace_predict(x.reshape(-1, FEATURES)).reshape(ids.shape)
    tails = np.where(ids[:, :TAIL] >= 0, v[:, :TAIL], np.inf).argmin(1)
    outs = np.where(ids[:, TAIL:] >= 0, v[:, TAIL:], -np.inf).argmax(1) + TAIL
    i = np.arange(len(v))
    margins = np.where(ids[i, outs] >= 0, v[i, outs] - v[i, tails], -np.inf)
    return tails + 50 - TAIL, ids[i, outs], margins


def apply(p, actions, scope, gate):
    ranks = p["parent"].copy()
    if gate is not None:
        tails, songs, margins = actions
        mask = np.isin(p["scenario"], (0, 1) if scope == "sparse" else (0, 1, 4, 5)) & (
            margins > gate
        )
        i = np.flatnonzero(mask)
        ranks[i, tails[i]] = songs[i]
    return ranks


def raw_stats(p, data, ix):
    report = {}
    for s in ((0, 1), (0, 1, 4, 5)):
        rows = ix[np.isin(p["scenario"][ix], s)]
        t = [[set(z[2][i]) - {-1} for i in rows] for z in data]
        truth = [set(p["hid_idx"][p["hid_ptr"][i] : p["hid_ptr"][i + 1]]) for i in rows]
        stats = {}
        for key, titles in zip(ARMS, t, strict=True):
            hit = np.array([len(a & b) for a, b in zip(titles, truth, strict=True)])
            stats[key] = dict(
                hits=int(hit.sum()),
                macro_recall=float(np.mean(hit / [len(b) for b in truth])),
                covered=sum(bool(a) for a in titles),
            )
        stats["changed_top100"] = sum(a != b for a, b in zip(*t, strict=True))
        stats["new_correct"] = sum(
            len((b - a) & y) for a, b, y in zip(*t, truth, strict=True)
        )
        stats["lost_correct"] = sum(
            len((a - b) & y) for a, b, y in zip(*t, truth, strict=True)
        )
        report[str(s)] = stats
    return report


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    proc = ROOT / "proc"
    names = [
        title_key(x)
        for x in pq.read_table(proc / "train_meta.parquet", columns=["title"])
        .column(0)
        .to_pylist()
    ]
    official = [
        title_key(x)
        for x in pq.read_table(proc / "test_meta.parquet", columns=["title"])
        .column(0)
        .to_pylist()
    ]
    roster = np.load(proc / "holdout.npz")["pl"]
    base = np.setdiff1d(np.arange(len(names)), roster)
    extra = roster[np.r_[10000:60000, 80000:110000]]
    panels = {k: panel(k) for k in SPLITS}
    examined = np.unique(
        np.concatenate([p["aliases"] for k, p in panels.items() if k != "test"])
    )
    if (len(base), len(extra), len(np.unique(roster))) != (
        890000,
        80000,
        110000,
    ) or np.intersect1d(np.r_[base, extra], examined).size:
        raise ValueError("Training leakage or wrong donor count")
    visible = {
        k: [
            (official[r] if k == "test" else names[a]) if TITLE[s] else ""
            for r, a, s in zip(p["rows"], p["aliases"], p["scenario"], strict=True)
        ]
        for k, p in panels.items()
    }
    counts = Counts(names, set().union(*map(set, visible.values())), base, extra)
    report = dict(
        counts=counts.meta,
        extra_holdout_slices=[[10000, 60000], [80000, 110000]],
        extra_ids_sha256=sha256(extra.astype("<i8").tobytes()).hexdigest(),
        leakage_overlap=0,
        primary="Official-scenario-weighted harmonic score. Choose sparse/all and probability margin on 62000:63500. Hold top 40 fixed. Old 890k uses identical learned scorer, gates and source functions.",
        sparse_scope=[0, 1],
        all_scope=[0, 1, 4, 5],
        shared_fit_rows=[70000, 76000],
        note="Local reports use historically evaluated playlists, all disjoint from both title counts and new admission fit except the dedicated 70-76k fit set.",
    )
    print("title counts", counts.meta, flush=True)
    art, alb, pop = (
        np.load(proc / (n + ".npy"), mmap_mode="r")
        for n in ("track_artist", "track_album", "track_poprank")
    )
    sep = render(
        panels["separate"], "separate", visible["separate"], counts, art, alb, pop
    )
    model, report["fit_candidate_examples"] = fit(panels["separate"], sep)
    dev = render(
        panels["development"],
        "development",
        visible["development"],
        counts,
        art,
        alb,
        pop,
    )
    p = panels["development"]
    sel = np.flatnonzero(p["rows"] < 63500)
    acts = [action(data, model) for data in dev]
    trials = []
    for scope in ("sparse", "all"):
        for gate in GATES:
            preds = apply(p, acts[1], scope, gate)[sel]
            m = measure(p, sel, preds, p["parent"][sel])
            trials.append(
                dict(
                    scope=scope,
                    gate=gate,
                    score=m["official_mix"]["score"],
                    recall=m["plain"]["recall"],
                    swaps=m["swaps"]["all"],
                )
            )
    best = max(
        trials, key=lambda t: (t["score"], t["gate"] is None, -t["swaps"]["slots"])
    )
    scope, gate = best["scope"], best["gate"]
    report["lock"] = dict(
        selection=[62000, 63500],
        selected=best,
        trials=trials,
        forced="One replacement per eligible sparse-title playlist with a non-empty title source.",
    )
    write(OUT / "lock.json", report)
    print("locked", best, flush=True)
    for part in ("development", "separate", "fixed", "reserve", "test"):
        p = panels[part]
        data = (
            dev
            if part == "development"
            else sep
            if part == "separate"
            else render(p, part, visible[part], counts, art, alb, pop)
        )
        act = [action(z, model) for z in data]
        ranked = {"parent": p["parent"]}
        for j, arm in enumerate(ARMS):
            ranked[arm] = apply(p, act[j], scope, gate)
            ranked[arm + "_forced"] = apply(p, act[j], "sparse", -np.inf)
        if part == "test":
            for k, v in ranked.items():
                if (
                    np.any(np.diff(np.sort(v, axis=1), axis=1) == 0)
                    or v.min() < 0
                    or v.max() >= CATALOG
                    or any(
                        np.isin(r, seed).any()
                        for r, seed in zip(v, p["seeds"], strict=True)
                    )
                ):
                    raise ValueError("Invalid official ranks")
            report["test"] = {
                k: int(np.any(v != ranked["parent"], axis=1).sum())
                for k, v in ranked.items()
            }
            np.savez_compressed(OUT / "test_ranks.npz", rows=p["rows"], **ranked)
        else:
            cuts = {
                "development": {
                    "selection": p["rows"] < 63500,
                    "confirmation": p["rows"] >= 63500,
                },
                "separate": {"holdback": p["rows"] >= 77000},
            }.get(part, {part: np.ones(len(p["rows"]), bool)})
            for phase, mask in cuts.items():
                ix = np.flatnonzero(mask)
                result = {
                    arm: measure(p, ix, rank[ix], p["parent"][ix])
                    for arm, rank in ranked.items()
                }
                result["retrieval_top100"] = raw_stats(p, data, ix)
                report[phase] = result
                np.savez_compressed(
                    OUT / (phase + "_ranks.npz"),
                    rows=p["rows"][ix],
                    **{k: v[ix] for k, v in ranked.items()},
                )
                print(
                    phase,
                    {k: round(result[k]["official_mix"]["score"], 8) for k in ranked},
                    flush=True,
                )
        write(OUT / "metrics.json", report)
    report["qualifies"] = gate is not None and all(
        report[k]["plus970"]["official_mix"]["score"]
        > max(report[k][arm]["official_mix"]["score"] for arm in ("parent", "old890"))
        for k in ("holdback", "confirmation", "fixed", "reserve")
    )
    write(OUT / "metrics.json", report)


if __name__ == "__main__":
    run()
