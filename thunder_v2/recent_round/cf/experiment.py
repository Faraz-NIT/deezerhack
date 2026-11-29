"""Conditional track-triplet counts on exact frozen R16 candidates."""

import argparse
import ctypes
import json
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np
from scipy import sparse


WEIGHTS = (0.0, 0.005, 0.015, 0.04, 0.1)
MIX = np.array([702, 682, 710, 722, 3500, 684], dtype=float) / 7000
DISC = 1 / np.log2(np.arange(2, 52))
IDEAL = np.r_[0.0, DISC.cumsum()]


def postings(proc, excluded):
    ptr = np.load(proc / "train_indptr.npy", mmap_mode="r")
    idx = np.load(proc / "train_indices.npy", mmap_mode="r")
    keep = np.ones(len(ptr) - 1, dtype=bool)
    keep[excluded] = False
    # Duplicate playlist/song pairs constitute one observation.
    a = sparse.csr_matrix(
        (np.ones(len(idx), np.uint8), idx, ptr), shape=(len(keep), int(idx.max()) + 1)
    )
    a = a[keep]
    a.sum_duplicates()
    b = a.tocsc()
    return (
        b.shape[0],
        np.ascontiguousarray(b.indptr, np.int32),
        np.ascontiguousarray(b.indices, np.int32),
    )


def measure(f, selected, ranks):
    gains = lost = slots = 0
    vals = np.zeros((len(selected), 2))
    base = f["final_ids"]
    for j, i in enumerate(selected):
        hidden = f["truth"][i]
        hit = np.isin(ranks[i], hidden)
        vals[j, 0] = hit @ DISC / IDEAL[min(50, len(hidden))]
        vals[j, 1] = hit.sum() / len(hidden)
        old = np.isin(ranks[i], base[i])
        if not old.all():
            gains += hit[~old].sum()
            lost += np.isin(base[i, ~np.isin(base[i], ranks[i])], hidden).sum()
            slots += (~old).sum()
    scenes = f["scenario"][selected]
    n, r = MIX @ np.stack([vals[scenes == s].mean(axis=0) for s in range(6)])
    return dict(
        ndcg=n,
        recall=r,
        harmonic=2 * n * r / (n + r),
        gained=int(gains),
        displaced=int(lost),
        slots=int(slots),
    )


def render(lib, f, gallery, threads):
    row_count, depth = f["broad_ids"].shape
    donors, ptr, idx = gallery
    seeds = np.ascontiguousarray(f["seeds"], np.int32)
    heads = np.ascontiguousarray(f["broad_ids"], np.int32)
    actual = np.zeros((row_count, depth), np.float32)
    expected = np.zeros_like(actual)
    matched = np.zeros(row_count, np.int32)

    def address(x):
        return ctypes.c_void_p(x.ctypes.data)

    lib.score(
        row_count,
        seeds.shape[1],
        depth,
        len(ptr) - 1,
        donors,
        address(ptr),
        address(idx),
        address(seeds),
        address(heads),
        threads,
        address(actual),
        address(expected),
        address(matched),
    )
    # Use the same scale for observed and pairwise-null scores to isolate triple information.
    delta = np.maximum(
        np.quantile(expected, 0.9, axis=1) - np.quantile(expected, 0.1, axis=1), 0.75
    )[:, None]
    offset = np.median(expected, axis=1)[:, None]
    return {
        "residual": ((actual - expected) / delta).clip(-2, 2),
        "observed": ((actual - offset) / delta).clip(-2, 2),
        "margins": ((expected - offset) / delta).clip(-2, 2),
    }, matched


def run(args):
    start = monotonic()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_name("triplets.cpp")
    subprocess.run(
        [
            "g++",
            "-shared",
            "-O3",
            "-std=c++17",
            "-fopenmp",
            "-fPIC",
            str(source),
            "-o",
            str(out / "triplets.so"),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str((out / "triplets.so").resolve()))
    with np.load(args.root / "proc/holdout.npz") as h:
        excluded, hp, hidden = h["pl"], h["hid_ptr"], h["hid_idx"]
    gallery = postings(args.root / "proc", excluded)
    report = dict(
        donors=gallery[0],
        memberships=len(gallery[2]),
        excluded=len(excluded),
        grid=WEIGHTS,
        paper="https://doi.org/10.1080/18824889.2025.2547442",
    )
    print("postings ready", report, flush=True)
    for part in ("development", "fixed", "reserve"):
        with np.load(args.heads / (part + ".npz")) as d:
            f = {
                k: d[k]
                for k in (
                    "broad_ids",
                    "broad_scores",
                    "final_ids",
                    "rows",
                    "scenario",
                    "seeds",
                )
            }
        assert np.array_equal(f["final_ids"], f["broad_ids"][:, :50])
        ids = f["rows"]
        f["truth"] = [hidden[hp[i] : hp[i + 1]] for i in ids]
        signals, matched = render(lib, f, gallery, args.threads)
        spread = np.maximum(f["broad_scores"][:, 0] - f["broad_scores"][:, 49], 1e-6)[
            :, None
        ]

        def ranks(method, weight):
            if not weight:
                return f["final_ids"]
            pos = np.argsort(
                -(f["broad_scores"] + weight * spread * signals[method]),
                axis=1,
                kind="stable",
            )[:, :50]
            return np.take_along_axis(f["broad_ids"], pos, axis=1)

        if part == "development":
            use = np.flatnonzero(ids < 63500)
            grid = {w: measure(f, use, ranks("residual", w)) for w in WEIGHTS}
            weight = max(grid, key=lambda w: (grid[w]["harmonic"], -w))
            report.update(chosen=weight, selection=grid)
            (out / "lock.json").write_text(
                json.dumps(dict(chosen=weight, selection=grid), indent=2)
            )
        role = "confirmation" if part == "development" else part
        use = (
            np.flatnonzero(ids >= 63500)
            if part == "development"
            else np.arange(len(ids))
        )
        w = weight or 0.015
        arms = dict(
            parent=f["final_ids"],
            locked=ranks("residual", weight),
            residual=ranks("residual", w),
            actual=ranks("observed", w),
            margins=ranks("margins", w),
        )
        report[role] = {k: measure(f, use, v) for k, v in arms.items()}
        report[role].update(
            pair_supported=int((matched[use] > 0).sum()), elapsed=monotonic() - start
        )
        np.savez_compressed(
            out / (role + "_ranks.npz"),
            rows=ids[use],
            **{k: v[use] for k, v in arms.items()},
        )
        print(role, report[role]["locked"], report[role]["residual"], flush=True)
        (out / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    p.add_argument(
        "--heads", type=Path, default=Path("/dev/shm/deezer_nonparam_gc/heads")
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=5)
    run(p.parse_args())
