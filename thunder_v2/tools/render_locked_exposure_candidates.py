"""Render the frozen ALS model against visible lockbox inputs only."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np
import torch

from exposure_weighted_remask_als import ARMS, CATALOG, DEPTH, RANK, WIDTH, load, render


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.mem_get_info()[0] < 8 * 1024 ** 3:
        raise RuntimeError("Require 8 GiB free for the frozen candidate-only ALS replay.")
    with np.load(args.lockbox / "panels.npz", allow_pickle=False) as source:
        panel = {k:source[k] for k in ("rows", "aliases", "seeds")}
    rows, aliases, seeds = (panel[k] for k in ("rows", "aliases", "seeds"))
    with np.load(args.root / "proc/holdout.npz", allow_pickle=False) as source:
        reserved_identities = source["pl"]
    if (len(rows) != args.count or len(np.unique(rows)) != len(rows) or np.any((rows < args.row_start) | (rows >= args.row_stop))
            or len(reserved_identities) != 110000 or not np.array_equal(reserved_identities[rows], aliases)):
        raise ValueError("The observable roster differs from the assigned new masks and identities.")
    with np.load(args.lockbox / "native.npz", allow_pickle=False) as native_file:
        native = native_file["ids"]
    if native.shape != (len(rows), 400) or np.any((native < 0) | (native >= CATALOG)):
        raise ValueError("Lockbox native candidate rows are incomplete or outside the metadata catalog.")
    state = load(args.model)
    factors = torch.as_tensor(state["factors"], device="cuda")
    vocabulary = state["track_ids"]
    if factors.shape != (WIDTH, RANK) or len(vocabulary) != WIDTH or np.any(vocabulary >= CATALOG):
        raise ValueError("The supplied model differs from the frozen broad exposure ALS checkpoint.")
    tracks, scores, projection, support = render(panel, native, vocabulary, factors, torch.as_tensor(state["missing_weight"], device="cuda"),
                                                  typical=float(state["median_donor_length"]), alpha=float(state["alpha"]),
                                                  regularization=float(state["regularization"]))
    if tracks.shape != (len(rows), DEPTH) or len(projection) != len(rows) or np.any(tracks >= CATALOG):
        raise ValueError("The candidate-only ALS panel did not produce the expected fixed-width arrays.")
    for i, offer in enumerate(tracks):
        legit = offer[offer >= 0]
        if len(np.unique(legit)) != len(legit) or np.isin(legit, np.r_[seeds[i], native[i]]).any():
            raise ValueError("An ALS candidate is duplicate, visible, or already found by the native roster.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stage = args.output.with_suffix(".part.npz")
    np.savez_compressed(stage, rows=rows, names=np.asarray((ARMS[0],)), ids=tracks[None], scores=scores[None],
                        on_native=projection[None], support=support[None])
    stage.replace(args.output)
    print(json.dumps({"output":str(args.output), "sha256":digest(args.output), "row_roster_sha256":sha256(rows.astype("<i8").tobytes()).hexdigest(),
                      "model_sha256":digest(args.model), "ids_shape":[1,*tracks.shape], "on_native_shape":[1,*projection.shape],
                      "fields_decoded_from_lockbox":["rows","aliases","seeds","native.ids"]}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home()/"dz")
    p.add_argument("--count", type=int, default=2100)
    p.add_argument("--row-start", type=int, default=80000)
    p.add_argument("--row-stop", type=int, default=90000)
    for key in ("lockbox", "model", "output"):
        p.add_argument("--"+key,type=Path,required=True)
    run(p.parse_args())
