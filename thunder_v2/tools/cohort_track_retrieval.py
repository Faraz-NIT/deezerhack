"""Generate matched global and cohort-conditioned full-catalog co-occurrence candidates."""

import argparse
import ctypes
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq

from deep_native_union import DEV, FIT, VAL
from entity_collaboration_ranker import Catalog, distinct
from tail_ceiling import load


SOURCES = ("global_cooccurrence", "cohort_cooccurrence")
COHORTS = 8
EXPOSURE_CAP = 768
SHRINKAGE = 32.0
TEMPERATURE = .15


def routing(queries, centers):
    queries = np.asarray(queries, dtype=np.float32)
    centers = np.asarray(centers, dtype=np.float32)
    if (centers.shape != (COHORTS, queries.shape[1]) or np.any(~np.isfinite(queries))
            or np.any(~np.isfinite(centers))):
        raise ValueError("The cohort centers and playlist queries must share a finite embedding space.")
    queries = queries / np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-8)
    norms = np.linalg.norm(centers, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError("A training cohort center has an invalid norm.")
    similarity = queries @ (centers / norms).T
    routes = np.argsort(-similarity, axis=1, kind="stable")[:, :2]
    values = np.take_along_axis(similarity, routes, axis=1)
    weights = np.exp((values-values[:, :1])/TEMPERATURE)
    weights /= weights.sum(axis=1, keepdims=True)
    return np.ascontiguousarray(routes, dtype=np.int16), np.ascontiguousarray(weights, dtype=np.float32)


def retrieve(catalog, themes, seed_ptr, seed_idx, modes, weights, args):
    function = ctypes.CDLL(str(args.library.resolve())).cohort_track_candidates
    function.argtypes = [ctypes.c_int]*7 + [ctypes.c_float] + [
        np.ctypeslib.ndpointer(dtype=dtype, flags="C_CONTIGUOUS")
        for dtype in (np.int64, np.int32, np.int16, np.int64, np.int32, np.int16,
                      np.float32, np.int32, np.float32, np.int64)]
    function.restype = ctypes.c_int
    ids = np.full((2, len(modes), args.width), -1, dtype=np.int32)
    scores = np.zeros(ids.shape, dtype=np.float32)
    audit = np.zeros(3, dtype=np.int64)
    if not 0 < args.eligible_targets <= len(catalog.track_count):
        raise ValueError("The official metadata item count must fall within the internal catalog index.")
    rc = function(len(catalog.track_count), args.eligible_targets, len(themes), len(modes), args.threads, EXPOSURE_CAP, args.width,
                  SHRINKAGE, catalog.play_ptr, catalog.play_idx, themes, seed_ptr, seed_idx, modes, weights,
                  ids, scores, audit)
    if rc or audit[0] != int(catalog.keep.sum()) or audit[2] != len(np.unique(seed_idx)):
        raise ValueError(f"The training-graph index failed its holdout and visible-seed audit: {audit}.")
    found = ids >= 0
    if (np.any(ids[found] >= args.eligible_targets) or np.any(scores[found] <= 0)
            or np.any(~np.isfinite(scores)) or np.any(scores[~found] != 0.)
            or np.any(np.diff(scores, axis=2) > 0)):
        raise ValueError("The full-catalog candidate cache has an invalid rank, score, or track index.")
    for i in range(len(modes)):
        seen = seed_idx[seed_ptr[i]:seed_ptr[i+1]]
        for source in ids[:, i]:
            tracks = source[source >= 0]
            if len(tracks) != len(np.unique(tracks)) or np.isin(tracks, seen).any():
                raise ValueError(f"Candidate response {i} contains repeated or visible tracks.")
    return ids, scores, audit


def run(args):
    start = monotonic()
    catalog = Catalog(args.root)
    args.eligible_targets = pq.ParquetFile(args.root/"proc/track_text.parquet").metadata.num_rows
    with np.load(args.theme_cache, allow_pickle=False) as cache:
        themes = np.ascontiguousarray(cache["assignments"], dtype=np.int16)
        centers = cache["centroids"]
    if (themes.shape != catalog.keep.shape or np.any((themes < -1) | (themes >= COHORTS))
            or not np.array_equal(themes >= 0, catalog.keep > 0)):
        raise ValueError("Training cohort assignments must exclude every held-out playlist row.")
    rows = np.r_[FIT, DEV, VAL]
    with load(args.root, "proc/holdout.npz") as masks:
        ptr, idx = masks["seed_ptr"], masks["seed_idx"]
        seeds = [distinct(idx[ptr[row]:ptr[row+1]]) for row in rows]
    seed_ptr = np.r_[0, np.cumsum([len(s) for s in seeds])].astype(np.int64)
    seed_idx = np.concatenate(seeds)
    if np.any(seed_idx >= len(catalog.track_count)):
        raise ValueError("A visible seed does not resolve against the item catalog.")
    modes, weights = routing(load(args.root, "nn/out_v2/q_holdout.npy")[rows], centers)
    ids, scores, audit = retrieve(catalog, themes, seed_ptr, seed_idx, modes, weights, args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, rows=rows, candidates=ids, scores=scores, modes=modes,
                        weights=weights, source_names=np.asarray(SOURCES), audit=audit,
                        eligible_targets=args.eligible_targets,
                        exposure_cap=EXPOSURE_CAP, shrinkage=SHRINKAGE, temperature=TEMPERATURE)
    temporary.replace(args.output)
    print(f"Cached two full-catalog candidate lists for {len(rows):,} queries in {monotonic()-start:.1f}s; audit {audit.tolist()}",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home()/"dz")
    parser.add_argument("--theme-cache", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if args.width < 100:
        parser.error("Candidate lists need room for the 100-track matched budget.")
    run(args)


if __name__ == "__main__":
    main()
