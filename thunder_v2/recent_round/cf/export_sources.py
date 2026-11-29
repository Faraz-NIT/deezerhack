"""Export frozen, truth-free song candidate sources for an independent ranker."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from xgboost import XGBRegressor

from expand import WIDTH, gallery
from trigger import LIMIT, POLICIES, actions, banks, pool, route_actions


def load_view(path, query_ids, history):
    with np.load(path) as raw:
        rows = raw["rows"]
        lookup = {int(r): j for j, r in enumerate(rows)}
        sub = np.array([lookup[int(r)] for r in query_ids], np.int32)
        f = {k: raw[k][sub] for k in ("rows", "broad_ids", "final_ids")}
    np.testing.assert_array_equal(f["rows"], query_ids)
    np.testing.assert_array_equal(f["broad_ids"][:, :50], f["final_ids"])
    assert f["broad_ids"].shape[1] == 120
    f["scenario"] = history["scenario"][query_ids]
    f["seed"] = [
        history["seed_idx"][history["seed_ptr"][r] : history["seed_ptr"][r + 1]]
        for r in query_ids
    ]
    return f


def export_pair(lib, f, graph, threads):
    n, sp, sx, ip, ix = graph
    rows = np.ascontiguousarray(f["rows"], np.int32)
    seeds = np.full((len(rows), 25), -1, np.int32)
    for j, s in enumerate(f["seed"]):
        seeds[j, : len(s)] = s
    head = np.ascontiguousarray(f["broad_ids"], np.int32)
    raw = np.full((len(rows), 2, WIDTH), -1, np.int32)
    votes = np.zeros((len(rows), 2, WIDTH, 2), np.float32)

    def addr(x):
        return ctypes.c_void_p(x.ctypes.data)

    lib.retrieve(
        len(rows),
        seeds.shape[1],
        head.shape[1],
        WIDTH,
        len(sp) - 1,
        n,
        addr(sp),
        addr(sx),
        addr(ip),
        addr(ix),
        addr(seeds),
        addr(head),
        addr(rows),
        threads,
        addr(raw),
        addr(votes),
    )
    return raw[:, 0, :], raw[:, 1, :]


def export_trigger(f, unique, tables, artist, freq, collab, router):
    results = {
        k: np.full((len(f["rows"]), LIMIT), -1, np.int32)
        for k in ("learned", "uniform")
    }
    for st in range(0, len(f["rows"]), 256):
        batch = {}
        for j in range(st, min(st + 256, len(f["rows"]))):
            entry = actions(f, j, unique, tables, artist, freq, collab)
            if entry is not None:
                batch[j] = entry
        if not batch:
            continue
        pred = router.predict(np.vstack([v[1] for v in batch.values()]))
        offsets = np.cumsum([len(v[0]) for v in batch.values()])[:-1]
        for (j, entry), credit in zip(
            batch.items(), np.split(pred, offsets), strict=True
        ):
            pools = {
                k: pool(entry[0], route_actions(entry, credit, k))[0] for k in POLICIES
            }
            depth = min(len(k) for k in pools.values())
            for k, result in results.items():
                result[j, :depth] = pools[k][:depth]
    return results


def run(args):
    folder = Path(__file__).resolve().parent
    report = dict(
        source="Frozen two-seed and single-seed donor pools plus trigger-credit and uniform routing",
        router_sha256=hashlib.sha256(
            (args.trigger_run / "router.ubj").read_bytes()
        ).hexdigest(),
        keys="rows contains original holdout index; each source row contains ranked integer song IDs with -1 padding",
        code_sha256={
            s: hashlib.sha256((folder / s).read_bytes()).hexdigest()
            for s in (
                "outside.cpp",
                "triplets.cpp",
                "trigger.py",
                "trigger_neighbors.cpp",
                "expand.py",
            )
        },
        panels={},
    )
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    proc = args.root / "proc"
    # Read visible inputs and holdout donor exclusion identities only.
    with np.load(proc / "holdout.npz") as h:
        history = {k: h[k] for k in ("pl", "scenario", "seed_idx", "seed_ptr")}
    layout = {
        "fit": (args.extra, np.r_[np.arange(60000, 62000), np.arange(73000, 76000)]),
        "select": (args.heads / "development.npz", np.arange(62000, 63500)),
        "confirmation": (args.heads / "development.npz", np.arange(63500, 65000)),
        "fixed": (args.heads / "fixed.npz", np.arange(10000)),
        "reserve": (args.heads / "reserve.npz", np.arange(65000, 70000)),
        "replication": (args.extra, np.arange(76000, 80000)),
    }
    all_ids = np.concatenate([r for _, r in layout.values()])
    assert len(np.unique(all_ids)) == len(all_ids) and not np.any(
        (all_ids >= 70000) & (all_ids < 73000)
    )
    frames = {k: load_view(fn, rows, history) for k, (fn, rows) in layout.items()}
    # Existing evaluation outputs preserve exactly the original routing calls and tie breaks.
    frozen = {"confirmation", "fixed", "reserve"}
    unique = np.unique(
        np.concatenate(
            [np.concatenate(f["seed"]) for k, f in frames.items() if k not in frozen]
        )
    )
    unique = np.ascontiguousarray(unique[(unique >= 0) & (unique < 8249131)], np.int32)
    graph = gallery(proc, history["pl"])
    tables, artist = banks(unique, graph, args.root, out, args.threads)
    freq = np.diff(graph[1])
    collab = np.load(proc / "collab_i8.npy", mmap_mode="r")
    router = XGBRegressor()
    router.load_model(args.trigger_run / "router.ubj")
    so = out / "donors.so"
    subprocess.run(
        [
            "g++",
            "-shared",
            "-std=c++17",
            "-O3",
            "-fopenmp",
            "-fPIC",
            str(folder / "outside.cpp"),
            "-o",
            str(so),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so.resolve()))
    for k, f in frames.items():
        pair, margin = export_pair(lib, f, graph, args.threads)
        if k in frozen:
            with np.load(args.trigger_run / (k + "_candidates.npz")) as d:
                np.testing.assert_array_equal(d["rows"], f["rows"])
                routed = {name: d[name] for name in ("learned", "uniform")}
        else:
            routed = export_trigger(f, unique, tables, artist, freq, collab, router)
        sources = dict(pair=pair, marginal=margin, **routed)
        for name, v in sources.items():
            assert v.shape == (
                len(f["rows"]),
                64 if name in ("pair", "marginal") else 32,
            )
            for j, arr in enumerate(v):
                valid = arr[arr >= 0]
                assert len(np.unique(valid)) == len(valid) and (valid < 8249131).all()
                assert (
                    not np.isin(valid, f["seed"][j]).any()
                    and not np.isin(valid, f["broad_ids"][j]).any()
                )
        dest = out / (k + ".npz")
        np.savez_compressed(dest, rows=f["rows"], **sources)
        report["panels"][k] = dict(
            rows=len(f["rows"]),
            proposals={n: int((v >= 0).sum()) for n, v in sources.items()},
            sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
        )
        (out / "manifest.json").write_text(json.dumps(report, indent=2))
        print(k, report["panels"][k], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    p.add_argument(
        "--heads", type=Path, default=Path("/dev/shm/deezer_nonparam_gc/heads")
    )
    p.add_argument(
        "--extra",
        type=Path,
        default=Path("/dev/shm/deezer_recent_round/cf/cascade_train.npz"),
    )
    p.add_argument(
        "--trigger-run",
        type=Path,
        default=Path(__file__).resolve().parent / "trigger_run",
    )
    p.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parent / "source_run"
    )
    p.add_argument("--threads", type=int, default=5)
    run(p.parse_args())
