"""Materialize one common train-only candidate matrix for numerical-encoder comparisons."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from select_ranker_library import CatalogJoinedStore
from train_harmonic_lambdamart import FIT_WINDOWS
from train_tabm_interest import Anchor, training_slates


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    candidate_rows = np.concatenate([np.arange(a, b) for a, b in FIT_WINDOWS])
    rows = np.sort(np.random.default_rng(43187).choice(candidate_rows, args.count, replace=False))
    bank = CatalogJoinedStore(args.root, 8249131)
    arrays, knots = training_slates(bank, Anchor(args.root, 2), rows, args.width)
    for name, data in zip(("numeric", "labels", "anchor", "weights"), arrays, strict=True):
        np.save(args.out / (name + ".npy"), data)
    np.save(args.out / "quantiles.npy", knots)
    np.save(args.out / "rows.npy", rows)
    result = {"fit": len(rows), "allowed_ranges": FIT_WINDOWS, "seed": 43187, "width": args.width,
              "features": arrays[0].shape[-1], "positives": int(arrays[1].sum()),
              "rows_sha256": sha256(rows.astype("<i8").tobytes()).hexdigest()}
    (args.out / "ready.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=24000)
    p.add_argument("--width", type=int, default=160)
    main(p.parse_args())
