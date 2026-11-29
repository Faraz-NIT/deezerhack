"""Train matched stochastic LambdaMART models on archived out-of-fold full slates."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import xgboost as xgb


SEEDS = (3117, 7793)
CUTS = (72, 144)
FIT = np.arange(20_000, 31_000)
ORDINARY = dict(
    eta=0.065,
    max_depth=6,
    min_child_weight=40,
    reg_lambda=7.0,
    subsample=0.88,
    colsample_bytree=1.0,
)
REGULARIZED = dict(
    eta=0.055,
    max_depth=5,
    min_child_weight=72,
    reg_lambda=22.0,
    subsample=0.70,
    colsample_bytree=0.74,
)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument(
        "--pack", type=Path, default=Path("/dev/shm/dz-wide-spectral-round11")
    )
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def train(args):
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.pack / "packed.npz") as pack:
        rows = pack["groups"][: len(FIT)]
        counts = pack["sizes"][: len(FIT)]
    if not np.array_equal(rows, FIT) or (counts < 50).any():
        raise ValueError("Unexpected out-of-fold training groups")
    n = int(counts.sum())
    groups = np.repeat(np.arange(len(rows), dtype=np.int32), counts)
    with np.load(args.root / "proc/holdout.npz") as z:
        hidden = np.diff(z["hid_ptr"])[rows]
    weights = np.clip((35 / hidden) ** 0.38, 0.35, 2.7)
    labels = np.load(args.pack / "labels.npy", mmap_mode="r")[:n]
    ordinary = np.load(args.pack / "wide52.npy", mmap_mode="r")[:n]
    shared = dict(
        tree_method="hist",
        device="cuda",
        objective="rank:ndcg",
        max_bin=64,
        lambdarank_pair_method="topk",
        lambdarank_num_pair_per_sample=30,
        nthread=2,
    )
    report = dict(
        rows=[int(rows[0]), int(rows[-1] + 1)],
        fit_groups=len(rows),
        candidates=n,
        positives=int(labels.sum()),
        shared=shared,
        cuts=CUTS,
        models={},
        ordinary=ORDINARY,
        regularized=REGULARIZED,
        seeds=SEEDS,
        reference="https://doi.org/10.1016/S0167-9473(01)00065-2",
    )
    for variant, name in (
        ("plain", None),
        ("shuffled", "permuted"),
        ("graph", "spectral"),
    ):
        start = monotonic()
        features = (
            ordinary
            if name is None
            else np.column_stack(
                (ordinary, np.load(args.pack / (name + ".npy"), mmap_mode="r")[:n])
            )
        )
        dm = xgb.QuantileDMatrix(
            features, label=labels, qid=groups, weight=weights, max_bin=64, nthread=2
        )
        del features
        gc.collect()
        for mode, seed, settings in (
            [("baseline", SEEDS[0], ORDINARY)] if name is None else []
        ) + [(variant, seed, REGULARIZED) for seed in SEEDS]:
            key = f"{mode}_{seed}"
            path = args.out / (key + ".ubj")
            model = xgb.train(
                dict(shared, **settings, seed=seed), dm, num_boost_round=max(CUTS)
            )
            model.save_model(path)
            report["models"][key] = dict(
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                columns=model.num_features(),
                fit_seconds=monotonic() - start,
            )
            (args.out / "training.json").write_text(json.dumps(report, indent=2))
            print("trained", key, n, "candidate rows", flush=True)
            del model
        del dm
        gc.collect()


if __name__ == "__main__":
    train(arguments())
