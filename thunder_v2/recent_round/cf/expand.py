"""Retrieve songs outside R16 from paired and single-seed training playlists."""

import argparse
import ctypes
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy import sparse
from xgboost import XGBRegressor

from experiment import measure


WIDTH = 64
THRESHOLDS = (-0.04, 0.0, 0.04, 0.08, 0.15, 1.1)
MARGINAL = [0, 1, 2, 3, 4, 5, 6, 7, 8]
ALL = MARGINAL + [9, 10, 11, 12]


def gallery(proc, excluded):
    ptr = np.load(proc / "train_indptr.npy", mmap_mode="r")
    ix = np.load(proc / "train_indices.npy", mmap_mode="r")
    keep = np.ones(len(ptr) - 1, bool)
    keep[excluded] = False
    csr = sparse.csr_matrix(
        (np.ones(len(ix), np.uint8), ix, ptr), shape=(len(keep), int(ix.max()) + 1)
    )[keep]
    csr.sum_duplicates()
    csr.sort_indices()
    csc = csr.tocsc()
    return (
        csr.shape[0],
        np.ascontiguousarray(csc.indptr, np.int32),
        np.ascontiguousarray(csc.indices, np.int32),
        np.ascontiguousarray(csr.indptr, np.int32),
        np.ascontiguousarray(csr.indices, np.int32),
    )


def prepare(lib, f, graph, store, threads):
    n, sp, sx, ip, ix = graph
    rows = f["rows"]
    seed, base = [np.ascontiguousarray(f[k], np.int32) for k in ("seeds", "broad_ids")]
    b = len(rows)
    raw = np.full((b, 2, WIDTH), -1, np.int32)
    votes = np.zeros((b, 2, WIDTH, 2), np.float32)
    rowids = np.ascontiguousarray(rows, np.int32)

    def addr(x):
        return ctypes.c_void_p(x.ctypes.data)

    lib.retrieve(
        b,
        seed.shape[1],
        base.shape[1],
        WIDTH,
        len(sp) - 1,
        n,
        addr(sp),
        addr(sx),
        addr(ip),
        addr(ix),
        addr(seed),
        addr(base),
        addr(rowids),
        threads,
        addr(raw),
        addr(votes),
    )
    # Candidate zero on every query is the outgoing song at rank 50.
    ids = np.full((b, 1 + 2 * WIDTH), -1, np.int32)
    ids[:, 0] = f["final_ids"][:, -1]
    vr = np.zeros((b, 1 + 2 * WIDTH, 2), np.float32)
    for i in range(b):
        tracks = raw[i].reshape(-1)
        unique, first = np.unique(tracks, return_index=True)
        first = first[unique >= 0]
        ids[i, 1 : 1 + len(first)] = tracks[first]
        vr[i, 1 : 1 + len(first)] = votes[i].reshape(-1, 2)[first]
    actual = np.zeros(ids.shape, np.float32)
    expected = np.zeros_like(actual)
    seen_pairs = np.zeros(b, np.int32)
    lib.score(
        b,
        seed.shape[1],
        ids.shape[1],
        len(sp) - 1,
        n,
        addr(sp),
        addr(sx),
        addr(seed),
        addr(ids),
        threads,
        addr(actual),
        addr(expected),
        addr(seen_pairs),
    )
    q, item, bias = store
    dot = np.empty_like(actual)
    for i in range(0, b, 64):
        sl = slice(i, i + 64)
        k = ids[sl].clip(min=0)
        dot[sl] = (
            np.einsum(
                "bd,bkd->bk", q[rows[sl]].astype(np.float32), item[k].astype(np.float32)
            )
            + bias[k]
        )
    freq = np.log1p(np.diff(sp)[ids.clip(min=0)])
    f0 = actual - expected
    # Both arms see the true native pair-specific replacement and the same marginal evidence.
    # Joint donor votes and observed-minus-expected triple support are added only to the full arm.
    cols = [
        dot[:, 1:],
        dot[:, 1:] - dot[:, :1],
        freq[:, 1:],
        freq[:, 1:] - freq[:, :1],
        expected[:, 1:],
        expected[:, 1:] - expected[:, :1],
        np.log1p(100 * vr[:, 1:, 1]),
        np.broadcast_to(seen_pairs[:, None], ids[:, 1:].shape),
        np.broadcast_to(f["scenario"][:, None], ids[:, 1:].shape),
        actual[:, 1:],
        f0[:, 1:],
        f0[:, 1:] - f0[:, :1],
        np.log1p(100 * vr[:, 1:, 0]),
    ]
    feats = np.stack(cols, axis=-1).astype(np.float32)
    labels = np.zeros(ids.shape, np.int8)
    for i, truth in enumerate(f["truth"]):
        labels[i] = np.isin(ids[i], truth)
    return ids[:, 1:], feats, labels[:, 1:] - labels[:, :1], raw


def candidate_metrics(raw, f, subset):
    result = {}
    for side, name in enumerate(("both_seeds", "one_seed")):
        total = hits = oracle = length = active = 0
        recall = 0.0
        for i in subset:
            tracks = raw[i, side]
            tracks = tracks[tracks >= 0]
            truth = f["truth"][i]
            assert (
                not np.isin(tracks, f["broad_ids"][i]).any()
                and not np.isin(tracks, f["seeds"][i]).any()
            )
            correct = np.isin(tracks, truth)
            hits += correct.sum()
            recall += correct.sum() / len(truth)
            oracle += int(correct.any())
            length += len(tracks)
            active += int(bool(len(tracks)))
            total += 1
        result[name] = dict(
            correct=int(hits),
            recall64=recall / total,
            playlists_with_hit=oracle,
            proposals=length,
            active_playlists=active,
        )
    return result


def main(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).with_name("outside.cpp")
    so = out / "outside.so"
    subprocess.run(
        [
            "g++",
            "-shared",
            "-O3",
            "-std=c++17",
            "-fopenmp",
            "-fPIC",
            str(src),
            "-o",
            str(so),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so.resolve()))
    proc = args.root / "proc"
    with np.load(proc / "holdout.npz") as z:
        h = dict(z)
    graph = gallery(proc, h["pl"])
    print("gallery", graph[0], len(graph[2]), flush=True)
    store = [
        np.load(args.root / "nn/out_v2" / k, mmap_mode="r")
        for k in ("q_holdout.npy", "item_emb.npy", "item_bias.npy")
    ]
    report = dict(
        train_range=[70000, 73000],
        selection_range=[62000, 63500],
        thresholds=THRESHOLDS,
        donors=graph[0],
        tracks_seen_once_per_donor=len(graph[2]),
        candidate_width=WIDTH,
    )
    models = {}
    columns = {"marginal": MARGINAL, "joint": ALL}
    for part in ("train", "development", "fixed", "reserve"):
        path = args.training if part == "train" else args.heads / (part + ".npz")
        with np.load(path) as z:
            f = {k: z[k] for k in ("rows", "broad_ids", "final_ids")}
        rows = f["rows"]
        assert np.array_equal(f["broad_ids"][:, :50], f["final_ids"])
        if part == "train":
            np.testing.assert_array_equal(rows, np.arange(70000, 73000))
        f["scenario"] = h["scenario"][rows]
        f["truth"] = [h["hid_idx"][h["hid_ptr"][i] : h["hid_ptr"][i + 1]] for i in rows]
        f["seeds"] = np.full((len(rows), 25), -1, np.int32)
        for i, r in enumerate(rows):
            v = h["seed_idx"][h["seed_ptr"][r] : h["seed_ptr"][r + 1]]
            f["seeds"][i, : len(v)] = v
        ids, x, y, raw = prepare(lib, f, graph, store, args.threads)
        valid = ids >= 0
        if part == "train":
            w = np.broadcast_to(
                1 / valid.sum(1, keepdims=True).clip(min=1), valid.shape
            )[valid]
            w /= w.mean()
            for arm, cols in columns.items():
                reg = XGBRegressor(
                    n_estimators=75,
                    max_depth=3,
                    learning_rate=0.035,
                    min_child_weight=32,
                    reg_lambda=9,
                    subsample=1,
                    colsample_bytree=1,
                    n_jobs=3,
                    random_state=901,
                    tree_method="hist",
                    objective="reg:squarederror",
                )
                reg.fit(x[valid][:, cols], y[valid], sample_weight=w)
                reg.save_model(out / (arm + ".ubj"))
                models[arm] = reg
            print("trained", int(valid.sum()), flush=True)
            continue
        best = {}
        for arm, cols in columns.items():
            score = np.full(ids.shape, -np.inf, np.float32)
            score[valid] = models[arm].predict(x[valid][:, cols])
            j = score.argmax(1)
            use = np.arange(len(j))
            best[arm] = (ids[use, j], score[use, j])

        def apply(arm, t):
            ranked = f["final_ids"].copy()
            song, value = best[arm]
            yes = value > t
            ranked[yes, -1] = song[yes]
            return ranked

        if part == "development":
            sel = np.flatnonzero(rows < 63500)
            grid = {
                arm: {t: measure(f, sel, apply(arm, t)) for t in THRESHOLDS}
                for arm in columns
            }
            thr = {
                arm: max(v, key=lambda t: (v[t]["harmonic"], t))
                for arm, v in grid.items()
            }
            report.update(selected=thr)
            (out / "lock.json").write_text(
                json.dumps(dict(selected=thr, grid=grid), indent=2)
            )
        role = "confirmation" if part == "development" else part
        use = (
            np.flatnonzero(rows >= 63500)
            if part == "development"
            else np.arange(len(rows))
        )
        arms = dict(
            parent=f["final_ids"],
            locked=apply("joint", thr["joint"]),
            marginal=apply("marginal", thr["marginal"]),
            marginal_matched=apply("marginal", thr["joint"]),
            joint_forced=apply("joint", -2.0),
            marginal_forced=apply("marginal", -2.0),
        )
        report[role] = {name: measure(f, use, r) for name, r in arms.items()}
        report[role]["retrieval"] = candidate_metrics(raw, f, use)
        np.savez_compressed(
            out / (role + "_ranks.npz"),
            rows=rows[use],
            **{k: v[use] for k, v in arms.items()},
        )
        (out / "metrics.json").write_text(json.dumps(report, indent=2))
        print(role, thr, report[role]["locked"], report[role]["retrieval"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    p.add_argument(
        "--heads", type=Path, default=Path("/dev/shm/deezer_nonparam_gc/heads")
    )
    p.add_argument(
        "--training",
        type=Path,
        default=Path("/dev/shm/deezer_recent_round/cf/train.npz"),
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=5)
    main(p.parse_args())
