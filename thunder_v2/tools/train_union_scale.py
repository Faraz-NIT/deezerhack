"""Train the dense candidate union ranker on a larger out-of-fold sample."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import xgboost as xgb

from interest_union import InterestStore
from train_neural_union import Store, build, canonical, evaluate


FIT = np.r_[10_000:60_000, 80_000:110_000]
DEV = np.arange(70_000, 80_000)
VAL = np.arange(10_000)
BASE = 0.22492408842021955
WIDE_WIDTHS = (250, 400, 350, 120)


class WideStore(Store):
    def ranked(self, row, seeds):
        return [canonical(ids[row], scores[row], seeds, width)
                for (ids, scores), width in zip(self.sources, WIDE_WIDTHS, strict=True)]


class WideInterestStore(InterestStore):
    def ranked(self, row, seeds):
        return WideStore.ranked(self, row, seeds)


def training_arrays(store, rows):
    frames, targets, sizes = [], [], []
    started = monotonic()
    for start in range(0, len(rows), 600):
        block = rows[start:start + 600]
        frame, _, truth, ptr = build(store, block, targets=True)
        frames.append(frame)
        targets.append(truth)
        sizes.append(np.diff(ptr))
        if start and start % 6000 == 0:
            print(f"Prepared {start + len(block):,}/{len(rows):,} train queries in {monotonic() - started:.0f}s", flush=True)
    return np.concatenate(frames), np.concatenate(targets), np.concatenate(sizes)


def key(case):
    return f"{case[0]}_{case[1]:.2f}"


def run(args):
    start = monotonic()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    if args.interest:
        store = WideInterestStore(args.root) if args.wide else InterestStore(args.root)
    else:
        store = (WideStore if args.wide else Store)(args.root, dense=True)
    rows = np.random.default_rng(3117).choice(FIT, args.fit, replace=False)
    rows.sort()
    counts = store.masks["hid_ptr"][rows + 1] - store.masks["hid_ptr"][rows]
    weights = np.clip((35 / counts) ** 0.38, 0.35, 2.7)
    frame, labels, sizes = training_arrays(store, rows)
    matrix = xgb.QuantileDMatrix(frame, label=labels, qid=np.repeat(np.arange(len(rows), dtype=np.int32), sizes),
                                weight=weights, max_bin=96, nthread=args.threads)
    del frame, labels, sizes
    print(f"Created ranking data with {matrix.num_row():,} candidates in {monotonic() - start:.0f}s", flush=True)
    params = dict(tree_method="hist", objective="rank:ndcg", device=args.device, eta=.065, max_depth=6,
                  min_child_weight=40, max_bin=96, nthread=args.threads, reg_lambda=7.0, subsample=.88,
                  colsample_bytree=.84, lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=30, seed=3117)
    model = xgb.train(params, matrix, num_boost_round=args.rounds)
    model.save_model(out / "model.ubj")
    del matrix
    model.set_param({"device": "cpu", "nthread": args.threads})
    incumbent = xgb.Booster(model_file=str(args.root / "experiment_parallel/goal026/neural/dense-union/model.ubj"),
                           params={"device": "cpu", "nthread": args.threads})
    print(f"Trained {args.rounds} trees, calibrating on {len(DEV):,} queries | {monotonic() - start:.0f}s", flush=True)
    develop = evaluate(store, DEV, model, (args.rounds // 3, args.rounds * 2 // 3, args.rounds), (.35, .50, .70, .85, 1.0))
    reference_store = Store(args.root, dense=True) if args.wide or args.interest else store
    control_dev = evaluate(reference_store, DEV, incumbent, (96,), (.70,))[(96, .70)]
    choice = max(develop, key=lambda item: (develop[item]["overall"]["score"], -item[1], -item[0]))
    print(f"Development selected {key(choice)} at {develop[choice]['overall']['score']:.8f} | incumbent {control_dev['overall']['score']:.8f}", flush=True)
    control = evaluate(reference_store, VAL, incumbent, (96,), (0, .70), original=True)
    if not np.isclose(control[(96, 0)]["overall"]["score"], BASE, rtol=0, atol=1e-8):
        raise ValueError("The frozen 0.224924 experiment no longer replays under these inputs.")
    validation = evaluate(store, VAL, model, (choice[0],), (choice[1],), original=True)
    report = {"fit_playlists": len(rows), "fit_windows": [[10000, 60000], [80000, 110000]], "wide": args.wide,
              "interest": args.interest,
              "development_window": [70000, 80000], "development": {key(k): v for k, v in develop.items()},
              "incumbent_development": control_dev, "selected": key(choice),
              "validation": {"incumbent": control[(96, .70)], "larger": validation[choice]},
              "seconds": monotonic() - start}
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v["overall"] for k, v in report["validation"].items()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit", type=int, default=48_000)
    parser.add_argument("--rounds", type=int, default=180)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--wide", action="store_true", help="Train on deeper v3 and two-tower lists per query")
    parser.add_argument("--interest", action="store_true", help="Add the frozen seed-cluster features")
    parser.add_argument("--threads", type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    if not (0 < args.fit <= len(FIT) and args.rounds >= 3):
        parser.error("Use an available fit size and at least three rounds.")
    run(args)


if __name__ == "__main__":
    main()
