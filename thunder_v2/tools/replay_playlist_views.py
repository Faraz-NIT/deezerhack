"""Replay the frozen playlist-view adapter on ranker fit and development queries."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from adapt_neural_retrieval import Adapter, retrieve, seed_matrix
from train_playlist_views import DEV as ADAPTER_SELECTION, FIT as ADAPTER_FIT


FIT = np.arange(50_000, 60_000)
DEV = np.arange(70_000, 80_000)
VAL = np.arange(10_000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=72)
    args = parser.parse_args()
    if not 24 <= args.batch <= 128:
        parser.error("Use a query batch between 24 and 128.")
    start = monotonic()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    rows = np.r_[FIT, DEV, VAL]
    if len(np.unique(rows)) != len(rows) or np.isin(rows, np.r_[ADAPTER_FIT, ADAPTER_SELECTION]).any():
        raise ValueError("Ranker rows intersect the adapter's training or selection windows.")
    metadata = json.loads((args.checkpoint / "metrics.json").read_text(encoding="utf-8"))
    state = torch.load(args.checkpoint / "playlist_views.pt", map_location="cpu", weights_only=True)
    weight = float(state["weight"])
    if weight != .5 or metadata["chosen_weight"] != weight or metadata["development_rows"] != [66000, 69000]:
        raise ValueError("Unexpected adapter checkpoint or selection policy.")
    with np.load(args.root / "proc/holdout.npz", allow_pickle=False) as h:
        masks = {key: h[key] for key in ("seed_ptr", "seed_idx", "scenario")}
    source = args.root / "nn/out_v2"
    lookup = np.load(source / "q_holdout.npy", mmap_mode="r", allow_pickle=False)
    emb_array = np.load(source / "item_emb.npy", mmap_mode="c", allow_pickle=False)
    bias_array = np.load(source / "item_bias.npy", allow_pickle=False)
    if lookup.shape != (110_000, emb_array.shape[1]) or len(emb_array) != len(bias_array):
        raise ValueError("The cached tower arrays do not align.")
    device = "cuda"
    adapter = Adapter(lookup.shape[1])
    adapter.load_state_dict(state["state"])
    adapter.to(device).eval()
    query = torch.as_tensor(lookup[rows], device=device)
    scenario = torch.as_tensor(masks["scenario"][rows], dtype=torch.int64, device=device)
    with torch.no_grad():
        adapted = query + weight * adapter(query, scenario)
    train_rows = rows[:len(FIT) + len(DEV)]
    embedding = torch.as_tensor(emb_array, device=device)
    bias = torch.as_tensor(bias_array, device=device).half()
    ids, scores = retrieve(adapted[:len(train_rows)], embedding, bias,
                          seed_matrix(train_rows, masks["seed_ptr"], masks["seed_idx"]), 500, args.batch)
    with np.load(args.checkpoint / "validation_candidates.npz", allow_pickle=False) as saved:
        if not np.array_equal(saved["rows"], VAL) or saved["ids"].shape != (len(VAL), 500):
            raise ValueError("Saved adapter validation does not align with the fixed window.")
        ids = np.concatenate((ids, saved["ids"]))
        scores = np.concatenate((scores, saved["scores"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staging = args.output.with_suffix(".pending")
    with staging.open("wb") as stream:
        np.savez_compressed(stream, rows=rows, ids=ids, scores=scores, adapted_queries=adapted.cpu().numpy(), weight=weight)
    staging.replace(args.output)
    print(f"Saved {len(rows):,} playlists with 500 candidates and exact adapted queries in {monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
