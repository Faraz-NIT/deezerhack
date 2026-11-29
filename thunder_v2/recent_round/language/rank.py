"""Test lyric-language agreement over native ranking, topic, artist and coverage controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from lid import Detector


MIX = np.array([702, 682, 710, 722, 3500, 684]) / 7000
D = 1 / np.log2(np.arange(2, 52))
IDEAL = np.r_[0, D.cumsum()]
GRID = (0.0, 0.01, 0.03, 0.075, 0.15)
MODES = ("real", "shuffle", "direct")


def catalog(proc, path, hold):
    with np.load(path) as z:
        tag0, trust0, codes = z["tag"], z["confidence"], list(z["codes"])
        origin = str(z["origin"]) if "origin" in z else "lyric_excerpt_language"
        assert (
            str(z["catalog_hash"])
            == "73c8fa8ba8cfd2b080e9c9afee24714d40550aaf38e379b0993795becf4e69e3"
        )
    artist = np.load(proc / "track_artist.npy", mmap_mode="r")
    album = np.load(proc / "track_album.npy", mmap_mode="r")
    lyric = np.load(proc / "track_lyrics.npy", mmap_mode="r")
    n = len(artist)
    ptr = np.load(proc / "train_indptr.npy", mmap_mode="r")
    idx = np.load(proc / "train_indices.npy", mmap_mode="r")
    a = sparse.csr_matrix(
        (np.ones(len(idx), np.uint8), idx, ptr), shape=(len(ptr) - 1, n)
    )
    keep = np.ones(len(ptr) - 1, bool)
    keep[hold] = False
    freq = np.bincount(a[keep].indices, minlength=n)
    tags = np.zeros(n, np.int16)
    conf = np.zeros(n, np.float32)
    tags[: len(tag0)] = tag0
    conf[: len(trust0)] = trust0 * 0.01
    direct = tags > 0
    source = np.where(direct, 2, 0).astype(np.uint8)
    ids = np.flatnonzero(direct & (freq > 0) & (artist >= 0))
    # Distinct lyric identities within artist receive one vote across reissued releases.
    if origin == "lyric_excerpt_language":
        key = np.where(lyric[ids] >= 0, lyric[ids], int(lyric.max()) + 1 + ids)
        _, ix = np.unique(
            artist[ids].astype(np.int64) * (int(key.max()) + 1) + key, return_index=True
        )
        ids = ids[ix]
    L = len(codes)
    A = int(artist.max()) + 1
    bins, count = np.unique(
        artist[ids].astype(np.int64) * L + tags[ids], return_counts=True
    )
    aa, lg = bins // L, bins % L
    total = np.bincount(aa, weights=count, minlength=A)
    mx = np.zeros(A)
    np.maximum.at(mx, aa, count)
    best = np.zeros(A, np.int16)
    yes = (count == mx[aa]) & (total[aa] >= 4) & (count / total[aa] >= 0.8)
    best[aa[yes]] = lg[yes]
    impute = np.flatnonzero(~direct & (artist >= 0))
    inferred = best[artist[impute]]
    yes = inferred > 0
    impute = impute[yes]
    tags[impute] = inferred[yes]
    source[impute] = 1
    conf[impute] = 0.45 * mx[artist[impute]] / total[artist[impute]]
    # Preserve the coverage, provenance and popularity of each candidate in the placebo.
    shuffled = tags.copy()
    rng = np.random.default_rng(64319)
    bucket = (
        np.minimum(np.log2(freq + 1).astype(np.int32), 16)
        + source.astype(np.int32) * 17
    )
    for b in np.unique(bucket[source > 0]):
        take = np.flatnonzero(bucket == b)
        shuffled[take] = tags[rng.permutation(take)]
    return dict(
        tag=tags,
        shuffle=shuffled,
        conf=conf,
        src=source,
        artist=artist,
        album=album,
        freq=freq,
        codes=codes,
        origin=origin,
    )


def topics(path):
    with np.load(path) as z:
        ids = z["ids"]
        v = z["vectors"].astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True).clip(min=1e-8)
    return ids, v


def topic_block(seed, head, cache):
    ids, v = cache

    def get(q):
        pos = np.searchsorted(ids, q).clip(max=len(ids) - 1)
        yes = ids[pos] == q
        return v[pos] * yes[:, None], yes

    ss, ok = get(seed)
    x, has = get(head)
    if ok.any():
        average = ss.sum(0)
        average /= max(np.linalg.norm(average), 1e-8)
        sim = x @ average
    else:
        sim = np.zeros(len(head))
    return sim, has


def build_features(p, h, c, titles, detector, cache):
    tag, src, trust = c["tag"], c["src"], c["conf"]
    L = len(c["codes"])
    codeid = {v: i for i, v in enumerate(c["codes"])}
    base = []
    sides = {k: [] for k in MODES}
    ids = []
    coverage = {}
    for j, (row, head) in enumerate(zip(p["rows"], p["broad_ids"], strict=True)):
        seed = h["seed_idx"][h["seed_ptr"][row] : h["seed_ptr"][row + 1]]
        scene = h["scenario"][row]
        if scene in (0, 1, 4, 5):
            title, tc = detector.classify(titles[h["pl"][row]], title=True)
            tl = codeid.get(title, 0)
        else:
            tl = tc = 0
        seed_weight = np.bincount(tag[seed], weights=trust[seed], minlength=L)
        seed_weight[0] = 0
        direct_seed = int((src[seed] == 2).sum())
        total = seed_weight.sum()
        # An explicit, or reliably detected, visible title is weak evidence relative to several songs.
        profile = seed_weight.copy()
        if tl:
            profile[tl] += 0.8 * tc * 0.01
        mass = profile.sum()
        if not mass:
            continue
        mode = np.argmax(profile)
        purity = float(profile[mode] / mass)
        use = purity >= 0.8 and (
            (total >= 1.6 and direct_seed >= 1) or (tl and total <= 0.5)
        )
        if not use:
            continue
        coverage[j] = [
            direct_seed,
            int(tl > 0),
            round(purity, 5),
            int(mode == codeid.get("en", -1)),
        ]
        ids.append(j)
        sim, has = topic_block(seed, head, cache)
        art, alb = c["artist"][seed], c["album"][seed]
        base.append(
            np.column_stack(
                (
                    np.log1p(np.arange(len(head))),
                    np.log1p(c["freq"][head]),
                    np.isin(c["artist"][head], art[art >= 0]),
                    np.isin(c["album"][head], alb[alb >= 0]),
                    src[head] == 2,
                    src[head] == 1,
                    trust[head],
                    has,
                    sim,
                    np.full(len(head), scene),
                )
            )
        )
        for name in MODES:
            labels = c["shuffle"][head] if name == "shuffle" else tag[head]
            strength = trust[head].copy()
            if name == "direct":
                strength[src[head] != 2] = 0
            match = labels == mode
            sides[name].append(
                np.column_stack(
                    (
                        strength * profile[labels] / mass,
                        strength * match * purity,
                        strength * (~match) * purity,
                        strength * (tl > 0) * (labels == tl) * tc * 0.01,
                        strength * match * (src[head] == 2),
                        strength * match * (direct_seed >= 3),
                    )
                )
            )
    dim = p["broad_ids"].shape[1]
    return (
        np.array(ids, int),
        np.asarray(base, np.float32).reshape(-1, dim, 10),
        {k: np.asarray(v, np.float32).reshape(-1, dim, 6) for k, v in sides.items()},
        coverage,
    )


def measure(h, p, ranks, use):
    sums = np.zeros((6, 2))
    n = np.zeros(6)
    added = lost = slots = 0
    for j in use:
        row = p["rows"][j]
        scene = h["scenario"][row]
        truth = h["hid_idx"][h["hid_ptr"][row] : h["hid_ptr"][row + 1]]
        hits = np.isin(ranks[j], truth)
        base = p["final_ids"][j]
        n[scene] += 1
        sums[scene] += [hits @ D / IDEAL[min(50, len(truth))], hits.sum() / len(truth)]
        different = ~np.isin(ranks[j], base)
        if different.any():
            added += int(hits[different].sum())
            lost += int(np.isin(base[~np.isin(base, ranks[j])], truth).sum())
            slots += int(different.sum())
    dn, re = MIX @ (sums / n[:, None])
    return dict(
        harmonic=2 * dn * re / (dn + re),
        ndcg=dn,
        recall=re,
        gained=added,
        displaced=lost,
        slots=slots,
    )


def main(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    proc = args.root / "proc"
    with np.load(proc / "holdout.npz") as z:
        h = dict(z)
    c = catalog(proc, args.tags, h["pl"])
    cache = topics(args.topics)
    detector = Detector()
    titles = pq.read_table(proc / "train_meta.parquet", columns=["title"])[
        "title"
    ].to_pylist()
    report = dict(
        title_detector=detector.name,
        origin=c["origin"],
        direct_catalog=int((c["src"] == 2).sum()),
        backed_off=int((c["src"] == 1).sum()),
        languages=list(c["codes"]),
        grid=GRID,
    )
    models = {}
    for part in ("train", "development", "fixed", "reserve"):
        file = args.train if part == "train" else args.heads / (part + ".npz")
        with np.load(file) as z:
            p = {k: z[k] for k in ("rows", "broad_ids", "final_ids")}
            if part != "train":
                p["broad_scores"] = z["broad_scores"]
        assert np.array_equal(p["broad_ids"][:, :50], p["final_ids"])
        if part == "train":
            np.testing.assert_array_equal(p["rows"], np.arange(70000, 73000))
        sel, b, features, cover = build_features(p, h, c, titles, detector, cache)
        if not len(sel):
            raise ValueError(f"No language-eligible playlists on {part}")
        X = {"baseline": b.reshape(-1, b.shape[-1])}
        for name, v in features.items():
            X[name] = np.concatenate((b, v), axis=2).reshape(
                -1, b.shape[-1] + v.shape[-1]
            )
        if part == "train":
            y = np.concatenate(
                [
                    np.isin(
                        p["broad_ids"][j],
                        h["hid_idx"][h["hid_ptr"][r] : h["hid_ptr"][r + 1]],
                    )
                    for j, r in zip(sel, p["rows"][sel], strict=True)
                ]
            )
            for k, x in X.items():
                models[k] = LogisticRegression(
                    C=1.0, max_iter=200, random_state=628
                ).fit(x, y)
            np.savez_compressed(
                out / "coefficients.npz",
                **{k: np.r_[v.intercept_, v.coef_.ravel()] for k, v in models.items()},
            )
            report["training"] = dict(
                eligible=len(sel), rows=len(p["rows"]), candidates=len(y)
            )
            print("fitted", report["training"], flush=True)
            continue
        base = models["baseline"].decision_function(X["baseline"])
        corrections = {
            k: (models[k].decision_function(X[k]) - base)
            .reshape(len(sel), -1)
            .clip(-1.5, 1.5)
            for k in MODES
        }
        span = np.maximum(p["broad_scores"][sel, 0] - p["broad_scores"][sel, 49], 1e-6)[
            :, None
        ]

        def rank(arm, w):
            r = p["final_ids"].copy()
            if w:
                scores = p["broad_scores"][sel] + w * span * corrections[arm]
                order = np.argsort(-scores, axis=1, kind="stable")[:, :50]
                r[sel] = np.take_along_axis(p["broad_ids"][sel], order, axis=1)
            return r

        if part == "development":
            choose = np.flatnonzero(p["rows"] < 63500)
            grid = {
                a: {w: measure(h, p, rank(a, w), choose) for w in GRID} for a in MODES
            }
            weights = {
                a: max(g, key=lambda w: (g[w]["harmonic"], -w)) for a, g in grid.items()
            }
            report["weights"] = weights
            (out / "lock.json").write_text(
                json.dumps(dict(weights=weights, grid=grid), indent=2)
            )
        role = "confirmation" if part == "development" else part
        use = (
            np.flatnonzero(p["rows"] >= 63500)
            if part == "development"
            else np.arange(len(p["rows"]))
        )
        w = weights["real"] or 0.03
        results = dict(
            parent=p["final_ids"],
            locked=rank("real", weights["real"]),
            shuffle_locked=rank("shuffle", weights["shuffle"]),
            real=rank("real", w),
            shuffle=rank("shuffle", w),
            direct=rank("direct", w),
        )
        report[role] = {k: measure(h, p, r, use) for k, r in results.items()}
        eligible = [cover[j] for j in use if j in cover]
        report[role]["coverage"] = dict(
            eligible=len(eligible),
            all=len(use),
            title_support=sum(x[1] for x in eligible),
            english_modal=sum(x[3] for x in eligible),
        )
        np.savez_compressed(
            out / (role + "_ranks.npz"),
            rows=p["rows"][use],
            **{k: v[use] for k, v in results.items()},
        )
        (out / "metrics.json").write_text(json.dumps(report, indent=2))
        print(
            role, weights, report[role]["locked"], report[role]["coverage"], flush=True
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    p.add_argument("--tags", type=Path, required=True)
    p.add_argument(
        "--topics", type=Path, default=Path("/dev/shm/deezer_lyric_topics.npz")
    )
    p.add_argument(
        "--heads", type=Path, default=Path("/dev/shm/deezer_nonparam_gc/heads")
    )
    p.add_argument(
        "--train", type=Path, default=Path("/dev/shm/deezer_recent_round/cf/train.npz")
    )
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())
