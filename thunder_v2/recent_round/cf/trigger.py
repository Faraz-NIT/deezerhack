"""Estimate downstream credit for seed/channel lookups at a shared proposal budget."""

import argparse
from collections import Counter
import ctypes
import json
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np
from xgboost import XGBRegressor

from expand import gallery
from experiment import measure


DEPTH = 176
LOOKUPS = 4
PER_LOOKUP = 16
LIMIT = 32
POLICIES = ("learned", "uniform", "cf", "audio")
THRESHOLDS = (-0.04, 0.0, 0.04, 0.08, 0.15, 1.1)


def unit(x):
    x = np.array(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-8)


def banks(unique, graph, root, out, threads):
    n, sp, sx, ip, ix = graph
    banks = np.full((len(unique), 2, DEPTH), -1, np.int32)
    cf = np.ascontiguousarray(banks[:, 0])
    source = Path(__file__).with_name("trigger_neighbors.cpp")
    so = out / "triggers.so"
    subprocess.run(
        [
            "g++",
            "-shared",
            "-std=c++17",
            "-O3",
            "-fopenmp",
            "-fPIC",
            str(source),
            "-o",
            str(so),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so.resolve()))
    lib.build(
        len(unique),
        DEPTH,
        *[ctypes.c_void_p(a.ctypes.data) for a in (unique, sp, sx, ip, ix)],
        threads,
        ctypes.c_void_p(cf.ctypes.data),
    )
    banks[:, 0] = cf
    proc = root / "proc"
    artist = np.load(proc / "track_artist.npy", mmap_mode="r")[:8249131]
    audio = np.load(proc / "audio_pca128.npy", mmap_mode="r")
    valid = np.asarray(
        np.load(proc / "audio_has.npy", mmap_mode="r")[:8249131], dtype=bool
    )
    gallery_ids = np.flatnonzero(valid & (artist >= 0)).astype(np.int32)
    gallery_ids = gallery_ids[np.argsort(artist[gallery_ids], kind="stable")]
    gallery_keys = artist[gallery_ids]
    artists, first = np.unique(gallery_keys, return_index=True)
    end = np.r_[first[1:], len(gallery_ids)]
    qa = artist[unique]
    order = np.argsort(qa, kind="stable")
    keys, start = np.unique(qa[order], return_index=True)
    for key, lo, hi in zip(keys, start, np.r_[start[1:], len(order)], strict=True):
        if key < 0:
            continue
        k = np.searchsorted(artists, key)
        if k == len(artists) or artists[k] != key:
            continue
        donors = gallery_ids[first[k] : end[k]]
        queries = order[lo:hi]
        queries = queries[valid[unique[queries]]]
        if not len(queries) or len(donors) < PER_LOOKUP + 1:
            continue
        view = unit(audio[donors])
        take = min(len(donors) - 1, DEPTH)
        for b in range(0, len(queries), 32):
            pick = queries[b : b + 32]
            dots = unit(audio[unique[pick]]) @ view.T
            own = np.searchsorted(donors, unique[pick])
            dots[np.arange(len(pick)), own] = -np.inf
            for row, z in zip(pick, dots, strict=True):
                threshold = np.partition(z, -take)[-take]
                ix0 = np.flatnonzero(z >= threshold)
                idx = ix0[np.lexsort((donors[ix0], -z[ix0]))[:take]]
                banks[row, 1, :take] = donors[idx]
    return banks, artist


def rows_for(path, h):
    with np.load(path) as z:
        f = {k: z[k] for k in ("rows", "broad_ids", "final_ids")}
    rows = f["rows"]
    f["scenario"] = h["scenario"][rows]
    f["truth"] = [h["hid_idx"][h["hid_ptr"][r] : h["hid_ptr"][r + 1]] for r in rows]
    f["seed"] = [h["seed_idx"][h["seed_ptr"][r] : h["seed_ptr"][r + 1]] for r in rows]
    assert np.array_equal(f["broad_ids"][:, :50], f["final_ids"])
    return f


def actions(f, i, unique, tables, artist, freq, collab):
    seeds = f["seed"][i]
    seeds = seeds[(seeds >= 0) & (seeds < 8249131)]
    seeds = seeds[np.sort(np.unique(seeds, return_index=True)[1])]
    if len(seeds) < 4:
        return None
    forbidden = set(seeds) | set(f["broad_ids"][i])
    logf = np.log1p(freq[seeds])
    avail = np.searchsorted(unique, seeds)
    agreement = unit(collab[seeds]) @ unit(collab[seeds]).T
    result = []
    feats = []
    for j, s in enumerate(seeds):
        for channel in (0, 1):
            # Return exactly 16 eligible items or surrender the lookup on all policies.
            top = []
            for k in tables[avail[j], channel]:
                if k >= 0 and k not in forbidden:
                    top.append(k)
                    if len(top) == PER_LOOKUP:
                        break
            if len(top) < PER_LOOKUP:
                continue
            result.append((j, channel, top))
            feats.append(
                [
                    channel,
                    j / (len(seeds) - 1),
                    len(seeds),
                    logf[j],
                    logf.mean(),
                    logf[j] - logf.mean(),
                    (artist[seeds] == artist[s]).mean() if artist[s] >= 0 else 0,
                    (agreement[j].sum() - agreement[j, j]) / (len(seeds) - 1),
                    np.quantile(np.delete(agreement[j], j), 0.75),
                    f["scenario"][i],
                ]
            )
    if min(sum(ch == c for _, ch, _ in result) for c in (0, 1)) < LOOKUPS:
        return None
    return result, np.array(feats, np.float32)


def fit_router(f, cache):
    xs = []
    ys = []
    weights = []
    for i, entry in enumerate(cache):
        if entry is None or f["rows"][i] >= 71500:
            continue
        arr, feat = entry
        truth = set(f["truth"][i])
        # Split credit equally among all triggers which would retrieve the same correct item.
        multiplicity = Counter(s for _, _, top in arr for s in top if s in truth)
        labels = [
            sum(1 / multiplicity[s] for s in top if s in truth) for _, _, top in arr
        ]
        xs.append(feat)
        ys.extend(labels)
        weights.extend([1 / len(labels)] * len(labels))
    weights = np.asarray(weights)
    reg = XGBRegressor(
        max_depth=3,
        n_estimators=70,
        learning_rate=0.065,
        min_child_weight=25,
        n_jobs=3,
        reg_lambda=10,
        random_state=639,
        objective="reg:squarederror",
        tree_method="hist",
    )
    reg.fit(np.vstack(xs), ys, sample_weight=weights / weights.mean())
    return reg, len(ys)


def route_actions(entry, score, policy):
    arr, feat = entry
    channels = np.asarray([ch for _, ch, _ in arr])
    if policy == "learned":
        return np.argsort(-score, kind="stable")[:LOOKUPS]
    if policy == "uniform":
        taken = []
        for ch, frac in ((0, 0.0), (1, 1 / 3), (0, 2 / 3), (1, 1.0)):
            valid = np.flatnonzero(channels == ch)
            best = min(
                (v for v in valid if v not in taken),
                key=lambda v: (abs(feat[v, 1] - frac), v),
            )
            taken.append(best)
        return taken
    ch = int(policy == "audio")
    valid = np.flatnonzero(channels == ch)
    return valid[np.round(np.linspace(0, len(valid) - 1, LOOKUPS)).astype(int)]


def pool(arr, taken):
    bag = {}
    for j in taken:
        _, ch, top = arr[j]
        for rank, s in enumerate(top):
            v = bag.setdefault(s, [0.0, 0.0, 0.0, 0.0])
            v[ch] += 1 / (8 + rank)
            v[2 + ch] += 1
    keys = np.array(sorted(bag, key=lambda s: (-sum(bag[s][:2]), s))[:LIMIT], np.int32)
    return keys, np.array([bag[s] for s in keys], np.float32)


def materialize(f, cache, router, stores):
    query, items, bias, artist, freq = stores
    eligible = [i for i, e in enumerate(cache) if e is not None]
    if not eligible:
        raise ValueError("No queries qualify for equal quotas")
    lengths = [len(cache[i][0]) for i in eligible]
    preds = np.split(
        router.predict(np.vstack([cache[i][1] for i in eligible])),
        np.cumsum(lengths)[:-1],
    )
    data = {p: {} for p in POLICIES}
    for i, z in zip(eligible, preds, strict=True):
        arr, _ = cache[i]
        policies = {p: pool(arr, route_actions(cache[i], z, p)) for p in POLICIES}
        limit = min(len(k) for k, _ in policies.values())
        outgoing = f["final_ids"][i, -1]
        seeds = f["seed"][i]
        sa = artist[seeds[(seeds >= 0) & (seeds < 8249131)]]
        q = query[f["rows"][i]].astype(np.float32)
        base = items[outgoing].astype(np.float32) @ q + bias[outgoing]
        for p, (ids, signals) in policies.items():
            ids = ids[:limit]
            signals = signals[:limit]
            native = items[ids].astype(np.float32) @ q + bias[ids]
            x = np.column_stack(
                (
                    native,
                    native - base,
                    np.log1p(freq[ids]),
                    np.log1p(freq[outgoing]) * np.ones(limit),
                    np.isin(artist[ids], sa[sa >= 0]),
                    np.full(limit, f["scenario"][i]),
                    signals,
                )
            )
            data[p][i] = (ids, x.astype(np.float32))
    return data


def ranking(data, f, reg):
    result = {}
    for p, d in data.items():
        lengths = [len(ids) for ids, _ in d.values()]
        predictions = np.split(
            reg.predict(np.vstack([x for _, x in d.values()])), np.cumsum(lengths)[:-1]
        )
        best = np.full(len(f["rows"]), -1, np.int32)
        value = np.full(len(best), -np.inf, np.float32)
        for (i, (ids, _)), v in zip(d.items(), predictions, strict=True):
            j = np.argmax(v)
            best[i] = ids[j]
            value[i] = v[j]
        result[p] = (best, value)
    return result


def run(args):
    start = monotonic()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    proc = args.root / "proc"
    with np.load(proc / "holdout.npz") as h0:
        h = dict(h0)
    graph = gallery(proc, h["pl"])
    panels = {
        p: rows_for(args.train if p == "train" else args.heads / (p + ".npz"), h)
        for p in ("train", "development", "fixed", "reserve")
    }
    np.testing.assert_array_equal(panels["train"]["rows"], np.arange(70000, 73000))
    unique = np.unique(
        np.concatenate([np.concatenate(p["seed"]) for p in panels.values()])
    )
    unique = np.ascontiguousarray(unique[(unique >= 0) & (unique < 8249131)], np.int32)
    tables, artist = banks(unique, graph, args.root, out, args.threads)
    freq = np.diff(graph[1])
    del graph
    print("lookup tables", len(unique), monotonic() - start, flush=True)
    collab = np.load(proc / "collab_i8.npy", mmap_mode="r")
    stores = [
        np.load(args.root / "nn/out_v2" / k, mmap_mode="r")
        for k in ("q_holdout.npy", "item_emb.npy", "item_bias.npy")
    ] + [artist, freq]
    report = dict(
        unique_seed_tracks=len(unique),
        lookup_budget=LOOKUPS,
        depth=PER_LOOKUP,
        limit=LIMIT,
        source="https://doi.org/10.1145/3773078.3831883",
    )
    for part, f in panels.items():
        cache = [
            actions(f, i, unique, tables, artist, freq, collab)
            for i in range(len(f["rows"]))
        ]
        if part == "train":
            router, count = fit_router(f, cache)
            router.save_model(out / "router.ubj")
            report["router_action_examples"] = count
        data = materialize(f, cache, router, stores)
        if part == "train":
            xs = []
            ys = []
            ws = []
            for d in data.values():
                for i, (ids, x) in d.items():
                    if f["rows"][i] < 71500:
                        continue
                    truth = f["truth"][i]
                    ys.extend(
                        np.isin(ids, truth).astype(float)
                        - int(f["final_ids"][i, -1] in truth)
                    )
                    xs.append(x)
                    ws.extend([1 / len(x)] * len(x))
            w = np.array(ws)
            rerank = XGBRegressor(
                n_estimators=80,
                max_depth=3,
                learning_rate=0.05,
                min_child_weight=35,
                reg_lambda=9,
                n_jobs=3,
                random_state=927,
                tree_method="hist",
                objective="reg:squarederror",
            )
            rerank.fit(np.vstack(xs), ys, sample_weight=w / w.mean())
            rerank.save_model(out / "boundary.ubj")
            report["boundary_examples"] = len(w)
            print("fit", report, flush=True)
            continue
        best = ranking(data, f, rerank)

        def apply(p, t):
            v = f["final_ids"].copy()
            k, s = best[p]
            yes = s > t
            v[yes, -1] = k[yes]
            return v

        if part == "development":
            ix = np.flatnonzero(f["rows"] < 63500)
            grid = {
                p: {t: measure(f, ix, apply(p, t)) for t in THRESHOLDS}
                for p in POLICIES
            }
            thresh = {
                p: max(g, key=lambda t: (g[t]["harmonic"], t)) for p, g in grid.items()
            }
            report["thresholds"] = thresh
            (out / "lock.json").write_text(
                json.dumps(dict(grid=grid, chosen=thresh), indent=2)
            )
        role = "confirmation" if part == "development" else part
        use = (
            np.flatnonzero(f["rows"] >= 63500)
            if part == "development"
            else np.arange(len(f["rows"]))
        )
        report[role] = {}
        arms = dict(parent=f["final_ids"], locked=apply("learned", thresh["learned"]))
        for p in POLICIES:
            arms[p + "_locked"] = apply(p, thresh[p])
            arms[p + "_forced"] = apply(p, -2)
        for name, r in arms.items():
            report[role][name] = measure(f, use, r)
        outdata = {}
        for p, d in data.items():
            ids = np.full((len(use), LIMIT), -1, np.int32)
            hits = 0
            recall = 0.0
            nonempty = 0
            for j, i in enumerate(use):
                if i not in d:
                    continue
                k = d[i][0]
                ids[j, : len(k)] = k
                nonempty += 1
                assert (
                    not np.isin(k, f["broad_ids"][i]).any()
                    and not np.isin(k, f["seed"][i]).any()
                )
                n = int(np.isin(k, f["truth"][i]).sum())
                hits += n
                recall += n / len(f["truth"][i])
            outdata[p] = ids
            report[role].setdefault("retrieval", {})[p] = dict(
                hits=hits,
                recall32=recall / len(use),
                eligible=nonempty,
                proposals=int((ids >= 0).sum()),
            )
        np.savez_compressed(
            out / (role + "_candidates.npz"), rows=f["rows"][use], **outdata
        )
        np.savez_compressed(
            out / (role + "_ranks.npz"),
            rows=f["rows"][use],
            **{k: v[use] for k, v in arms.items()},
        )
        report["elapsed"] = monotonic() - start
        (out / "metrics.json").write_text(json.dumps(report, indent=2))
        print(role, report[role]["locked"], report[role]["retrieval"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    p.add_argument(
        "--heads", type=Path, default=Path("/dev/shm/deezer_nonparam_gc/heads")
    )
    p.add_argument(
        "--train", type=Path, default=Path("/dev/shm/deezer_recent_round/cf/train.npz")
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=5)
    run(p.parse_args())
