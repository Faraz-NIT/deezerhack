"""Capture the original NumPy ranking order on the Thunder host."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq


TAG = "v3+cooc+nn+ver+seqsc+xenc+xenc2+prf+nn2+nn2s+dnn+dhy_t3"
ORIGINAL_SHA = "d4987315d24ebbdd8809e989393d0543ee519badf939d7a7a72a59627f41cf7c"


def orders(root):
    feat = root / "feat"
    raw = np.load(feat / "v3_test_cand.npy", mmap_mode="r", allow_pickle=False)
    block = np.load(feat / "v3_test_xenc2.npy", mmap_mode="r", allow_pickle=False)
    columns = json.loads((feat / "v3_xenc2_features.json").read_text(encoding="utf-8"))
    z_score = block[:, :, columns.index("xenc2_z")].astype(np.float32)
    z_score[np.isinf(z_score)] = np.nan
    prior = np.nan_to_num(z_score, nan=-1e9)
    selection = np.argsort(-prior, axis=1)[:, :300]
    candidates = np.load(feat / f"{TAG}_test_cand.npy", mmap_mode="r", allow_pickle=False)
    scores = np.load(feat / f"{TAG}_test_pred.npy", mmap_mode="r", allow_pickle=False)
    validation = np.load(feat / f"{TAG}_val_pred.npy", mmap_mode="r", allow_pickle=False)
    if raw.shape != (7000, 600) or scores.shape != (7000, 300) or validation.shape != (10000, 300):
        raise ValueError("Unexpected v3t3 candidate or prediction dimensions.")
    if not np.array_equal(np.take_along_axis(raw, selection, axis=1), candidates):
        raise ValueError("The original top-300 selection is not reproducible on this host.")
    test_order = np.argsort(-scores, axis=1)
    validation_order = np.argsort(-validation, axis=1)
    top = np.take_along_axis(candidates, test_order[:, :50], axis=1)
    if np.any(top < 0):
        raise ValueError("The archived replay unexpectedly needs popularity fills.")
    ids = pq.read_table(root / "proc/track_ids.parquet", columns=["song_id"])["song_id"].to_numpy(zero_copy_only=False)
    playlists = pq.read_table(root / "proc/test_meta.parquet", columns=["playlist_id"])["playlist_id"].to_pylist()
    digest = hashlib.sha256(b"playlist_id,rank,track_id\n")
    for pid, row in zip(playlists, top, strict=True):
        for rank, track in enumerate(row, start=1):
            digest.update(f"{pid},{rank},{ids[track]}\n".encode("utf-8"))
    if digest.hexdigest() != ORIGINAL_SHA:
        raise ValueError("The preserved score order does not reproduce the archived CSV.")
    return {"test_selection": selection.astype(np.int16), "test_order": test_order.astype(np.int16),
            "validation_order": validation_order.astype(np.int16)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, help="NPZ destination. The default is binary stdout.")
    args = parser.parse_args()
    result = orders(args.root)
    if args.output:
        np.savez_compressed(args.output, **result)
    else:
        np.savez_compressed(sys.stdout.buffer, **result)


if __name__ == "__main__":
    main()
