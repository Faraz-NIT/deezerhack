"""Publish ordered artist-specialist candidates from visible fresh queries only."""

import argparse
from pathlib import Path
import numpy as np
import xgboost as xgb

from artist_album_recall import Data, WORK


def main(panel, out, count):
    data = Data(catalog_only=True)
    model = xgb.Booster(
        model_file=str(WORK / "artist_album.ubj"),
        params={"device": "cpu", "nthread": 1},
    )
    with np.load(panel) as baseline:
        rows, aliases, roles, seeds = (
            baseline[k] for k in ("rows", "aliases", "role", "seeds")
        )
    if not np.array_equal(data.h["pl"][rows], aliases) or len(rows) != count:
        raise ValueError("Bad roster")
    ids, values = render(data, model, seeds)
    tmp = out.with_suffix(".partial.npz")
    np.savez_compressed(
        tmp, rows=rows, aliases=aliases, role=roles, ids=ids, scores=values
    )
    tmp.replace(out)
    print(out, ids.shape, int((ids >= 0).sum()), flush=True)


def render(data, model, seeds):
    ids = np.full((len(seeds), 100), -1, np.int32)
    values = np.full(ids.shape, -np.inf, np.float32)
    for start in range(0, len(seeds), 256):
        raw = [data.candidates(seed[seed >= 0]) for seed in seeds[start : start + 256]]
        size = sum(len(x) for _, x in raw)
        if not size:
            continue
        margins = model.inplace_predict(
            np.concatenate([x for _, x in raw]), iteration_range=(0, 128)
        )
        i = 0
        for j, (tracks, x) in enumerate(raw):
            v = margins[i : i + len(tracks)]
            i += len(tracks)
            order = np.lexsort((tracks, -v))[:100]
            n = len(order)
            ids[start + j, :n] = tracks[order]
            values[start + j, :n] = v[order]
    return ids, values


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--panel",
        type=Path,
        default="/dev/shm/deezer_public_recall_resume/fresh/panels.npz",
    )
    p.add_argument("--output", type=Path, default=WORK / "fresh_14700_top100.npz")
    p.add_argument("--count", type=int, default=14700)
    args = p.parse_args()
    main(args.panel, args.output, args.count)
