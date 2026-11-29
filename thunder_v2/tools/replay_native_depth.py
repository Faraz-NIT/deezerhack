"""Cache a deep native single-vector candidate control on the frozen split."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from adapt_neural_retrieval import retrieve, seed_matrix


DEV = np.arange(70_000, 80_000)
VAL = np.arange(10_000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--depth", type=int, default=1250)
    parser.add_argument("--batch", type=int, default=72)
    args = parser.parse_args()
    if not 700 <= args.depth <= 1600 or not 24 <= args.batch <= 128:
        parser.error("Use a depth between 700 and 1600 and a query batch between 24 and 128.")
    started = monotonic()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    rows = np.r_[DEV, VAL]
    folder = args.root / "nn/out_v2"
    q = np.load(folder / "q_holdout.npy", mmap_mode="r", allow_pickle=False)
    table = np.load(folder / "item_emb.npy", mmap_mode="c", allow_pickle=False)
    bias = np.load(folder / "item_bias.npy", allow_pickle=False)
    if q.shape != (110_000, table.shape[1]) or len(table) != len(bias):
        raise ValueError("The catalog and query arrays do not align.")
    with np.load(args.root / "proc/holdout.npz", allow_pickle=False) as h:
        seeds = seed_matrix(rows, h["seed_ptr"], h["seed_idx"])
    ids, _ = retrieve(torch.as_tensor(q[rows], device="cuda"), torch.as_tensor(table, device="cuda"),
                      torch.as_tensor(bias, device="cuda").half(), seeds, args.depth, args.batch)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staging = args.output.with_suffix(".pending")
    with staging.open("wb") as stream:
        np.savez_compressed(stream, rows=rows, ids=ids)
    staging.replace(args.output)
    print(f"Cached {len(rows):,} × {args.depth:,} exact native candidates in {monotonic()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
