"""Render scored artist top 100 using only original query IDs and visible tracks."""

from hashlib import sha256
import json
import numpy as np
import pyarrow.parquet as pq
import xgboost as xgb

from artist_album_recall import Data, ROOT, WORK
from artist_fresh_candidates import render


def main():
    out = WORK / "original"
    out.mkdir(exist_ok=True)
    data = Data(catalog_only=True)
    path = WORK / "artist_album.ubj"
    study = json.loads((WORK / "metrics.json").read_text())
    if sha256(path.read_bytes()).hexdigest() != study["model_sha256"]:
        raise ValueError("Unexpected artist checkpoint")
    model = xgb.Booster(model_file=str(path), params={"device": "cpu", "nthread": 2})
    with np.load(ROOT / "proc/holdout.npz") as z:
        ptr, track = z["seed_ptr"], z["seed_idx"]
    for file, a, b in (
        ("development", 62000, 65000),
        ("separate", 70000, 80000),
        ("fixed", 0, 10000),
        ("reserve", 65000, 70000),
        ("test", 0, 7000),
    ):
        rows = np.arange(a, b, dtype=np.int64)
        metadata = {}
        if file == "test":
            ptr = np.load(ROOT / "proc/test_indptr.npy")
            track = np.load(ROOT / "proc/test_indices.npy")
            playlists = np.asarray(
                pq.read_table(ROOT / "proc/test_meta.parquet", columns=["playlist_id"])[
                    "playlist_id"
                ].to_pylist(),
                dtype=str,
            )
            if len(ptr) != 7001 or len(np.unique(playlists)) != 7000:
                raise ValueError("Wrong official seed roster")
            metadata["playlist_ids"] = playlists
        seeds = [track[ptr[r] : ptr[r + 1]] for r in rows]
        ids, scores = render(data, model, seeds)
        if file in ("fixed", "reserve"):
            with np.load(WORK / (file + ".npz")) as old:
                if not np.array_equal(ids, old["trees_128"]) or not np.array_equal(
                    rows, old["rows"]
                ):
                    raise ValueError("Historical rank replay mismatch")
        if any(np.isin(id[id >= 0], s).any() for id, s in zip(ids, seeds, strict=True)):
            raise ValueError("Visible song in top100")
        temp = out / (file + ".partial.npz")
        np.savez_compressed(temp, rows=rows, ids=ids, scores=scores, **metadata)
        temp.replace(out / (file + ".npz"))
        print(file, a, b, int((ids >= 0).sum()), flush=True)


if __name__ == "__main__":
    main()
