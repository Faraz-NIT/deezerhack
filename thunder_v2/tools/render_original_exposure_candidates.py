"""Replay the frozen exposure ALS on original visible masks and cached B+C IDs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from exposure_weighted_remask_als import ARMS, CATALOG, DEPTH, RANK, WIDTH, load, render
from render_locked_exposure_candidates import digest


MODEL_SHA = "ed1cb05d1beaeb99369c00727916437899e8219154de63919ee754d8939b4449"
SPLITS = {
    "development": ("holdout", 62_000, 65_000),
    "fixed": ("holdout", 0, 10_000),
    "reserve": ("holdout", 65_000, 70_000),
    "test": ("test", 0, 7_000),
    "calibration": ("holdout", 70_000, 80_000),
}


def inputs(root, side, rows):
    proc = root / "proc"
    if side == "holdout":
        with np.load(proc / "holdout.npz", allow_pickle=False) as stored:
            ptr, idx = stored["seed_ptr"], stored["seed_idx"]
    else:
        ptr, idx = (np.load(proc / f"test_{field}.npy", mmap_mode="r", allow_pickle=False) for field in ("indptr", "indices"))
    archived = np.load(root / "nn/out_v2" / f"{side}_ix.npy", mmap_mode="r", allow_pickle=False)
    visible = np.full((len(rows), 25), -1, dtype=np.int32)
    native = np.empty((len(rows), 400), dtype=np.int32)
    for i, row in enumerate(rows):
        seeds = idx[ptr[row]:ptr[row + 1]]
        if len(seeds) > visible.shape[1]:
            raise ValueError("A visible seed list exceeds the original scenario budget.")
        visible[i, :len(seeds)] = seeds
        raw = archived[row]
        current = raw[(raw >= 0) & (raw < CATALOG) & ~np.isin(raw, seeds)][:400]
        if len(current) != 400 or len(np.unique(current)) != 400:
            raise ValueError(f"The cached {side}/{row} native list does not have 400 distinct eligible tracks.")
        native[i] = current
    return visible, native


@torch.inference_mode()
def run(args):
    start = monotonic()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.mem_get_info()[0] < 8 * 1024 ** 3:
        raise RuntimeError("Require 8 GiB free to replay the frozen ALS factors.")
    if digest(args.model) != MODEL_SHA:
        raise ValueError("The factor checkpoint changed after the remasked study was locked.")
    bank = load(args.model)
    factors = torch.as_tensor(bank["factors"], device="cuda")
    missing = torch.as_tensor(bank["missing_weight"], device="cuda")
    vocabulary = bank["track_ids"]
    if factors.shape != (WIDTH, RANK) or len(vocabulary) != WIDTH:
        raise ValueError("The factor checkpoint has unexpected width or rank.")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"model_sha256":MODEL_SHA, "source":ARMS[0], "proposal_width":DEPTH, "native_width":400,
              "native_order":"First 400 cached B+C IDs after eligibility and visible-seed filtering; original order retained.",
              "inputs":"Visible seed pointers/indices and cached native IDs.", "files":{}}
    for role, (side, lo, hi) in SPLITS.items():
        rows = np.arange(lo, hi)
        seeds, native = inputs(args.root, side, rows)
        tracks, scores, projection, support = render({"seeds":seeds}, native, vocabulary, factors, missing,
                typical=float(bank["median_donor_length"]), alpha=float(bank["alpha"]), regularization=float(bank["regularization"]))
        if (tracks.shape != (len(rows), DEPTH) or projection.shape != native.shape or np.any(tracks >= CATALOG)
                or not np.isfinite(scores).all() or np.isinf(projection).any()):
            raise ValueError("The original-mask candidate output violates the frozen score schema.")
        for i, found in enumerate(tracks):
            clean = found[found >= 0]
            if len(np.unique(clean)) != len(clean) or np.isin(clean, np.r_[seeds[i], native[i]]).any():
                raise ValueError(f"A novel proposal duplicated or exposed a recording at {role}/{i}.")
        destination = args.output / f"{role}.npz"
        pending = destination.with_suffix(".part.npz")
        np.savez_compressed(pending, rows=rows, names=np.asarray((ARMS[0],)), ids=tracks[None], scores=scores[None],
                            on_native=projection[None], support=support[None])
        pending.replace(destination)
        report["files"][role] = {"rows":[lo, hi], "side":side, "sha256":digest(destination),
            "native_400_id_sha256":sha256(native.astype("<i4", copy=False).tobytes()).hexdigest(),
            "proposal_shape":[1, len(rows), DEPTH], "native_shape":[1, len(rows), 400]}
        print(f"Rendered {role} [{lo}, {hi}) after {monotonic()-start:.1f}s", flush=True)
    report.update({"complete":True, "seconds":monotonic()-start})
    recipe = args.output / "manifest.part.json"
    recipe.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    recipe.replace(args.output / "manifest.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home()/"dz")
    for fld in ("model", "output"):
        p.add_argument("--"+fld, type=Path, required=True)
    run(p.parse_args())
