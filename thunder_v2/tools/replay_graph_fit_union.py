"""Extend the frozen graph-candidate cache to an independent ranker fit window."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np

from higher_order_graph import DEV, GRAPH_MIXES, HEAD, VAL, retrieve


FIT = np.arange(50_000, 60_000)


def run(args):
    begin = monotonic()
    with np.load(args.archive, allow_pickle=False) as a:
        if not np.array_equal(a["rows"], np.r_[DEV, VAL]) or not np.array_equal(a["propagation_mixes"], GRAPH_MIXES):
            raise ValueError("The original graph archive uses mismatched development rows or hop configurations.")
        val_ids, val_scores = a["candidates"], a["graph_scores"]
    if val_ids.shape != (len(GRAPH_MIXES), len(DEV) + len(VAL), HEAD) or val_scores.shape != val_ids.shape:
        raise ValueError("Unexpected original graph candidate dimensions.")
    with np.load(args.root / "proc/holdout.npz", allow_pickle=False) as h:
        masks = {name: h[name] for name in ("pl", "seed_ptr", "seed_idx", "scenario")}
    fit_ids, fit_scores = retrieve(args.root, args.library, FIT, masks, args.threads)
    merged_ids = np.concatenate((fit_ids, val_ids), axis=1)
    merged_scores = np.concatenate((fit_scores, val_scores), axis=1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staging = args.output.with_suffix(".pending")
    with staging.open("wb") as stream:
        np.savez_compressed(stream, rows=np.r_[FIT, DEV, VAL], candidates=merged_ids, graph_scores=merged_scores,
                            propagation_mixes=np.asarray(GRAPH_MIXES))
    staging.replace(args.output)
    print(f"Saved clean graph candidate windows for {merged_ids.shape[1]:,} queries in {monotonic()-begin:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home()/"dz")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", choices=(1, 2), type=int, default=2)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
