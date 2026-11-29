"""Cache deep native proposals on the cutoff-model fitting and calibration rows."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from adapt_neural_retrieval import retrieve, seed_matrix
from entity_collaboration_ranker import FIT
from replay_deep_native_fit import exact_scores


DEPTH = 1250


def run(args):
    start = monotonic()
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda")
    if torch.cuda.mem_get_info(device)[0] < 55*1024**3:
        raise RuntimeError("Wait for at least 55 GiB of GPU memory before native cutoff retrieval.")
    tower = args.root/"nn/out_v2"
    holdout = np.load(tower/"q_holdout.npy", mmap_mode="r", allow_pickle=False)
    embeddings = np.load(tower/"item_emb.npy", mmap_mode="c", allow_pickle=False)
    bias = np.load(tower/"item_bias.npy", allow_pickle=False)
    if holdout.shape != (110_000, embeddings.shape[1]) or len(bias) != len(embeddings):
        raise ValueError("The native tower is inconsistent with the frozen query partition.")
    with np.load(args.root/"proc/holdout.npz", allow_pickle=False) as masks:
        seeds = seed_matrix(FIT, masks["seed_ptr"], masks["seed_idx"])
    q = torch.as_tensor(holdout[FIT], device=device)
    gallery = torch.as_tensor(embeddings, device=device)
    b = torch.as_tensor(bias, device=device)
    raw, _ = retrieve(q,gallery,b.half(),seeds,DEPTH,args.batch)
    ids, scores = exact_scores(q,gallery,b,raw)
    if (ids.shape != (len(FIT),DEPTH) or np.any(~np.isfinite(scores)) or np.any(np.diff(scores,axis=1)>0)
            or np.any(np.diff(np.sort(ids,axis=1),axis=1)==0)):
        raise ValueError("Incomplete deep native prediction grid for cutoff training.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pending = args.output.with_suffix(".part.npz")
    np.savez_compressed(pending,rows=FIT,ids=ids,scores=scores)
    pending.replace(args.output)
    print(f"Cached native depth {DEPTH} for {len(FIT):,} clean fitting/calibration rows in {monotonic()-start:.1f}s",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.home()/"dz")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--threads",type=int,choices=(1,2),default=2)
    parser.add_argument("--batch",type=int,choices=(48,72,96),default=72)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
