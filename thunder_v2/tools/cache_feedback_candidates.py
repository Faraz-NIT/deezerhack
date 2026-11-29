"""Build aligned training and validation candidates for the selected dense-feedback recipe."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from adapt_neural_retrieval import retrieve, seed_matrix
from retrieve_dense_feedback import DEV, NEAR, VAL, adjusted_queries, evaluate


FIT = np.arange(50_000, 60_000)
RESULTS = "experiment_parallel/research_next"


def run(args):
    start = monotonic()
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    root = args.root
    device = torch.device("cuda")
    if torch.cuda.mem_get_info(device)[0] < 55 * 1024 ** 3:
        raise RuntimeError("Wait for 55 GiB free before loading the frozen catalog.")
    rows = np.r_[FIT, DEV, VAL]
    with np.load(root / RESULTS / "deep_native/deep_scores.npz", allow_pickle=False) as cache:
        if not np.array_equal(cache["rows"], rows):
            raise ValueError("Native candidates do not align with feedback train and evaluation queries.")
        depth = cache["ids"]
    with np.load(root / NEAR, allow_pickle=False) as cache:
        if not np.array_equal(cache["rows"], np.r_[DEV, VAL]):
            raise ValueError("Playlist match candidates are not aligned.")
        near = np.pad(cache["ids"], ((len(FIT), 0), (0, 0)), constant_values=-1)
    with np.load(root / "proc/holdout.npz", allow_pickle=False) as cache:
        h = {name: cache[name] for name in ("seed_ptr", "seed_idx", "hid_ptr", "hid_idx", "scenario")}

    def load(name):
        return np.load(root / name, mmap_mode="c", allow_pickle=False)

    base = "nn/out_v2"
    raw = load("feat/v3_holdout_cand.npy")
    logits = load("xenc/v3_holdout_xenc3.npy")[:, :, 0]
    ordinary = [raw, load(f"{base}/holdout_ix.npy"), load("nn/out_mm/holdout_ix.npy"), load("nn/out_mm/tail_holdout_ix.npy")]
    q = torch.as_tensor(load(f"{base}/q_holdout.npy")[rows], device=device)
    items = torch.as_tensor(load(f"{base}/item_emb.npy"), device=device)
    bias = torch.as_tensor(load(f"{base}/item_bias.npy"), device=device).half()
    strength = json.loads((root / RESULTS / "dense-feedback/metrics.json").read_text())["selected"]
    if strength is None:
        raise ValueError("Dense feedback did not select a recipe on independent development.")
    adapted = adjusted_queries(q, items, logits[rows], raw[rows], depth[:, :160], strength)
    seeds = seed_matrix(rows, h["seed_ptr"], h["seed_idx"])
    extra, _ = retrieve(adapted, items, bias, seeds, 700, args.batch)
    print(f"Retrieved all {len(rows):,} clean queries in {monotonic() - start:.1f}s", flush=True)
    fixed = np.column_stack([*(table[rows] for table in ordinary), near])
    _, _, native = evaluate(rows, fixed, depth, depth, h)
    _, _, feedback = evaluate(rows, fixed, extra, depth, h)
    np.savez_compressed(args.output, rows=rows, deep=native, feedback=feedback, queries=adapted.float().cpu().numpy(),
                        strengths=np.asarray(strength, dtype=np.float32))
    print(f"Saved aligned bounded lists and query corrections in {monotonic() - start:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch", type=int, default=72)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
