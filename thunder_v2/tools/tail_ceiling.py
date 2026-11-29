"""Measure source coverage and rank headroom for the fixed Deezer splits."""

import argparse
import json
from pathlib import Path

import numpy as np


SCENARIOS = ("title_only", "title_first_1", "first_5", "first_10", "title_first_10", "title_random_25")
WEIGHTS = np.array([702, 682, 710, 722, 3500, 684], dtype=np.float64) / 7000
DISCOUNT = 1 / np.log2(np.arange(2, 52))
IDEAL = np.r_[0.0, DISCOUNT.cumsum()]


def load(root, path):
    return np.load(root / path, mmap_mode="r", allow_pickle=False)


def summarize(values, scenarios):
    report = {}
    means = []
    for code, name in enumerate(SCENARIOS):
        mean = values[scenarios == code].mean(axis=0)
        report[name] = score(mean)
        means.append(mean)
    report["overall"] = score(WEIGHTS @ np.array(means))
    return report


def score(values):
    ndcg, recall = map(float, values)
    value = 2 * ndcg * recall / (ndcg + recall) if ndcg + recall else 0.0
    return {"ndcg": ndcg, "recall": recall, "score": value}


def get_ranks(root):
    folder = "experiment_parallel/residual-xenc3"
    ids = load(root, f"{folder}/validation_ids.npy")
    scores = np.array(load(root, f"{folder}/validation_scores.npy"))
    scores[ids < 0] = -np.inf
    return np.take_along_axis(ids, np.argsort(-scores, axis=1)[:, :50], axis=1)


def measure(rows, masks, items, collab, audio, raw, sources, actual=None):
    index, ptr = masks["hid_idx"], masks["hid_ptr"]
    source_names = tuple(sources)
    hist = {name: np.zeros(4, dtype=np.int64) for name in ("truth", "has_collab", "has_audio", "v3", "winner", *source_names)}
    metrics = {name: np.zeros((len(rows), 2)) for name in ("v3_oracle", *source_names)}
    if actual is not None:
        metrics["winner"] = np.zeros((len(rows), 2))

    for slot, row in enumerate(rows):
        truth = np.unique(index[ptr[row]:ptr[row + 1]])
        if not len(truth):
            raise ValueError(f"No hidden tracks for row {row}.")
        bands = np.searchsorted([1, 10, 100], items[truth], side="right")
        basematch = np.isin(truth, raw[row])
        for name, matching in (("truth", np.ones(len(truth), bool)), ("has_collab", collab[truth] > 0),
                               ("has_audio", audio[truth]), ("v3", basematch)):
            hist[name] += np.bincount(bands[matching], minlength=4)
        n = len(truth)
        size = min(50, basematch.sum())
        metrics["v3_oracle"][slot] = (IDEAL[size] / IDEAL[min(n, 50)], size / n)
        for name, source in sources.items():
            matched = np.isin(truth, source[slot])
            hist[name] += np.bincount(bands[matched & ~basematch], minlength=4)
            size = min(50, (matched | basematch).sum())
            metrics[name][slot] = (IDEAL[size] / IDEAL[min(n, 50)], size / n)
        if actual is not None:
            hits = np.isin(actual[slot], truth)
            hist["winner"] += np.bincount(bands[np.isin(truth, actual[slot])], minlength=4)
            metrics["winner"][slot] = (DISCOUNT @ hits / IDEAL[min(n, 50)], hits.sum() / n)
    return {"bands": {name: arr.tolist() for name, arr in hist.items()},
            "metrics": {name: summarize(array, masks["scenario"][rows]) for name, array in metrics.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extra-development", type=Path, help="New candidate rows aligned to rows 50000:60000")
    parser.add_argument("--extra-validation", type=Path, help="New candidate rows aligned to rows 0:10000")
    args = parser.parse_args()
    with load(args.root, "proc/holdout.npz") as mask:
        masks = {key: mask[key] for key in ("hid_idx", "hid_ptr", "scenario")}
    with load(args.root, "feat/item_stats.npz") as stats:
        items = stats["cnt"]
    collab = load(args.root, "proc/collab_scale.npy")
    audio = load(args.root, "proc/audio_has.npy")
    raw = load(args.root, "feat/v3_holdout_cand.npy")
    models = {"nn2_500": load(args.root, "nn/out_v2/holdout_ix.npy"),
              "mm_500": load(args.root, "nn/out_mm/holdout_ix.npy"),
              "mm_tail_300": load(args.root, "nn/out_mm/tail_holdout_ix.npy")}
    report = {"bands_order": ["cold", "1-9", "10-99", "100+"],
              "coverage_note": "Each source's band counts measure hidden tracks absent from the v3 slate."}
    configs = (("development", 50_000, args.extra_development, None),
               ("validation", 0, args.extra_validation, get_ranks(args.root)))
    for split, start, extra, ranks in configs:
        rows = np.arange(start, start + 10_000)
        sources = {name: array[start:start + len(rows)] for name, array in models.items()}
        if extra is not None:
            sources["new_projection"] = np.load(extra, mmap_mode="r", allow_pickle=False)
        if any(len(array) != len(rows) for array in sources.values()):
            raise ValueError("A source does not align with the designated evaluation rows.")
        report[split] = measure(rows, masks, items, collab, audio, raw, sources, ranks)
    if not np.isclose(report["validation"]["metrics"]["winner"]["overall"]["score"],
                      0.22492408842021955, atol=2e-7, rtol=0):
        raise ValueError("Winning checkpoint score did not replay.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({split: {name: values["overall"] for name, values in report[split]["metrics"].items()}
                      for split, *_ in configs}, indent=2), flush=True)


if __name__ == "__main__":
    main()
