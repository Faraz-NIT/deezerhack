"""Cache a common train-only dense donor playlist pool for matched vote experiments."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from entity_collaboration_ranker import DEV, FIT, VAL
from tail_ceiling import load


WIDTH = 64


@torch.inference_mode()
def neighbors(queries, gallery, playlist_rows, width, batch, device):
    if (gallery.ndim != 2 or queries.ndim != 2 or queries.shape[1] != gallery.shape[1]
            or len(playlist_rows) != len(gallery) or not 0 < width <= len(gallery)):
        raise ValueError("The training-only donor gallery and the query vectors do not align.")
    embedding = torch.as_tensor(gallery, device=device, dtype=torch.float32)
    embedding = torch.nn.functional.normalize(embedding)
    if not torch.isfinite(embedding).all():
        raise ValueError("The donor embedding gallery contains a nonfinite value.")
    found = np.empty((len(queries), width), dtype=np.int32)
    cosine = np.empty(found.shape, dtype=np.float32)
    for start in range(0, len(queries), batch):
        last = min(start+batch, len(queries))
        query = torch.as_tensor(queries[start:last], device=device, dtype=torch.float32)
        query = torch.nn.functional.normalize(query)
        scores, locations = torch.topk(query @ embedding.T, width)
        found[start:last] = playlist_rows[locations.cpu().numpy()]
        cosine[start:last] = scores.cpu().numpy()
    if (np.any(~np.isfinite(cosine)) or np.any(np.diff(cosine, axis=1) > 0)
            or np.any(np.diff(np.sort(found, axis=1), axis=1) == 0)):
        raise ValueError("The fixed donor search returned nonfinite, unsorted, or repeated donors.")
    return found, cosine


def run(args):
    start = monotonic()
    root = args.root
    metadata = root/"proc/holdout.npz"
    with np.load(metadata, allow_pickle=False) as holdout:
        excluded = holdout["pl"]
    ptr = load(root, "proc/train_indptr.npy")
    gallery = load(root, "nn/out_v2/p_train_pref10.npy")
    if len(gallery)+1 != len(ptr) or np.any((excluded < 0) | (excluded >= len(gallery))):
        raise ValueError("The training mask, playlist embedding gallery, and item CSR differ.")
    ready = np.diff(ptr) > 0
    ready[excluded] = False
    keep = np.flatnonzero(ready).astype(np.int32)
    queries = load(root, f"nn/out_v2/q_{'test' if args.official else 'holdout'}.npy")
    rows = np.arange(len(queries)) if args.official else np.r_[FIT, DEV, VAL]
    if args.official and len(rows) != 7_000:
        raise ValueError("Official donor retrieval needs all 7,000 official playlists.")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda" and torch.cuda.mem_get_info(device)[0] < 55*1024**3:
        raise RuntimeError("Wait for at least 55 GiB of GPU memory before the shared donor scan.")
    torch.set_float32_matmul_precision("highest")
    donors, similarity = neighbors(queries[rows], gallery[keep], keep, WIDTH, args.batch, device)
    if np.any(~ready[donors]):
        raise ValueError("A held-out or empty playlist entered the donor pool.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp.npz")
    elapsed = monotonic()-start
    np.savez_compressed(temporary, rows=rows, donors=donors, cosine=similarity, gallery_size=len(keep),
                        excluded_size=len(excluded), seconds=elapsed, official=args.official)
    temporary.replace(args.output)
    print(f"Retrieved {WIDTH} donors for {len(rows):,} queries from {len(keep):,} train-only playlists in {elapsed:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home()/"dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--batch", type=int, choices=(32, 64, 96, 128), default=96)
    parser.add_argument("--official", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
