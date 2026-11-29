"""Build and rescore deep single-vector candidates for fit, development, and validation."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from adapt_neural_retrieval import retrieve, seed_matrix
from replay_native_depth import DEV, VAL


FIT = np.arange(50_000, 60_000)


@torch.no_grad()
def exact_scores(queries, catalog, bias, candidates):
    values = np.empty(candidates.shape, dtype=np.float32)
    ordered = np.empty(candidates.shape, dtype=np.int32)
    for start in range(0, len(candidates), 72):
        end = min(len(candidates), start + 72)
        ids = torch.as_tensor(candidates[start:end], device=queries.device, dtype=torch.int64)
        vectors = catalog[ids.clamp_min(0)].float()
        logits = (vectors @ queries[start:end, :, None]).squeeze(-1) + bias[ids.clamp_min(0)]
        logits = logits.masked_fill(ids < 0, -torch.inf)
        order = logits.argsort(dim=1, descending=True, stable=True)
        values[start:end] = logits.gather(1, order).cpu().numpy()
        ordered[start:end] = ids.gather(1, order).cpu().numpy()
    return ordered, values


def run(args):
    timer = monotonic()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda")
    if torch.cuda.mem_get_info(device)[0] < 55 * 1024 ** 3:
        raise RuntimeError("Wait for 55 GiB free before loading the frozen tower.")
    rows = np.r_[FIT, DEV, VAL]
    with np.load(args.reference, allow_pickle=False) as archive:
        if not np.array_equal(archive["rows"], np.r_[DEV, VAL]):
            raise ValueError("The deep native control uses different evaluation rows.")
        reference = archive["ids"]
    source = args.root / "nn/out_v2"
    raw = np.load(source / "q_holdout.npy", mmap_mode="r", allow_pickle=False)
    item = np.load(source / "item_emb.npy", mmap_mode="c", allow_pickle=False)
    saved_bias = np.load(source / "item_bias.npy", allow_pickle=False)
    if raw.shape != (110_000, item.shape[1]) or len(saved_bias) != len(item):
        raise ValueError("Frozen query and item arrays do not align.")
    with np.load(args.root / "proc/holdout.npz", allow_pickle=False) as archive:
        seeds = seed_matrix(FIT, archive["seed_ptr"], archive["seed_idx"])
    q = torch.as_tensor(raw[rows], device=device)
    catalog = torch.as_tensor(item, device=device)
    bias = torch.as_tensor(saved_bias, device=device)
    depth = reference.shape[1]
    new, _ = retrieve(q[:len(FIT)], catalog, bias.half(), seeds, depth, args.batch)
    print(f"Retrieved {len(FIT):,} clean fit playlists in {monotonic()-timer:.1f}s", flush=True)
    ids, scores = exact_scores(q, catalog, bias, np.concatenate((new, reference)))
    print(f"Rescored {len(rows):,} playlists against frozen B+C in {monotonic()-timer:.1f}s", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staging = args.output.with_suffix(".pending")
    with staging.open("wb") as stream:
        np.savez_compressed(stream, rows=rows, ids=ids, scores=scores)
    staging.replace(args.output)
    print(f"Saved {ids.shape} cache in {monotonic()-timer:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=72)
    args = parser.parse_args()
    if not 24 <= args.batch <= 128:
        parser.error("Use a query batch between 24 and 128.")
    run(args)


if __name__ == "__main__":
    main()
