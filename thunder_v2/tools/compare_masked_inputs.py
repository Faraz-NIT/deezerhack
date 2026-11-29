"""Compare observable official queries with scenario-matched development masks."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits


SCENARIOS = ("title_only", "title_first_1", "first_5", "first_10", "title_first_10", "title_random_25")
FIELDS = ("title_length", "title_words", "title_train_frequency", "log_seed_frequency_mean",
          "log_seed_frequency_min", "log_seed_frequency_max", "log_seed_frequency_first", "artist_diversity",
          "album_diversity", "neighbor_artist_match", "neighbor_album_match", "mean_collab_similarity",
          "consecutive_collab_similarity", "collab_coverage", "audio_coverage")


def values(root, masks, rows, names, counts, item):
    pop, artist, album, collab, present, audio = item
    out = np.full((len(rows), len(FIELDS)), np.nan)
    for k, r in enumerate(rows):
        code = masks["scenario"][r]
        if code in (0, 1, 4, 5):
            name = names[r] or ""
            out[k, :3] = len(name), len(name.split()), np.log1p(counts[name])
        a, b = masks["seed_ptr"][r:r + 2]
        seeds = masks["seed_idx"][a:b]
        if not len(seeds):
            continue
        logs = np.log1p(pop[seeds].astype(np.float64))
        out[k, 3:7] = logs.mean(), logs.min(), logs.max(), logs[0]
        for col, group in enumerate((artist[seeds], album[seeds])):
            keep = group >= 0
            if keep.any():
                out[k, 7 + col] = len(np.unique(group[keep])) / keep.sum()
            both = keep[:-1] & keep[1:]
            if both.any():
                out[k, 9 + col] = (group[:-1][both] == group[1:][both]).mean()
        has = present[seeds]
        out[k, 13:] = has.mean(), audio[seeds].mean()
        if has.sum() > 1:
            v = collab[seeds[has]].astype(np.float32)
            v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
            sim = v @ v.T
            out[k, 11] = sim[np.triu_indices(len(v), 1)].mean()
            # Count only pairs that were adjacent in the visible input.
            adjacent = np.diff(np.flatnonzero(has)) == 1
            if adjacent.any():
                out[k, 12] = np.diag(sim, k=1)[adjacent].mean()
    return out


def run(args):
    def title_file(path):
        return pq.read_table(path, columns=["title"])["title"].to_pylist()
    raw_train = title_file(args.root / "proc/train_meta.parquet")
    test_titles = title_file(args.root / "proc/test_meta.parquet")
    with np.load(args.root / "proc/holdout.npz", allow_pickle=False) as data:
        masked = {k: data[k] for k in ("pl", "scenario", "seed_ptr", "seed_idx")}
    hold_titles = [raw_train[i] for i in masked["pl"]]
    omit = np.ones(len(raw_train), dtype=bool)
    omit[masked["pl"]] = False
    counts = Counter(raw_train[i] for i in np.flatnonzero(omit))
    with np.load(args.panels / "test.npz", allow_pickle=False) as data:
        official = {k: data[k] for k in ("rows", "scenario", "seed_ptr", "seed_idx")}
    proc = args.root / "proc"
    def arr(name):
        return np.load(proc / f"{name}.npy", mmap_mode="r", allow_pickle=False)
    with np.load(args.root / "feat/item_stats.npz") as data:
        item = (data["cnt"], arr("track_artist"), arr("track_album"), arr("collab_i8"),
                arr("collab_scale") > 0, arr("audio_has"))
    rng = np.random.default_rng(29725)
    pool = np.arange(10000, len(masked["scenario"]))
    rows = np.concatenate([rng.choice(pool[masked["scenario"][pool] == s],
                                      (official["scenario"] == s).sum(), replace=False) for s in range(6)])
    src = values(args.root, masked, rows, hold_titles, counts, item)
    dst = values(args.root, official, official["rows"], test_titles, counts, item)
    report = {"note": "Only visible features are compared. Each scenario contains the same number of "
                      "masked training and official playlists. Source labels are used only for this diagnostic.",
              "scenarios": {}}
    for s, name in enumerate(SCENARIOS):
        a, b = src[masked["scenario"][rows] == s], dst[official["scenario"] == s]
        available = np.isfinite(a).any(0) & np.isfinite(b).any(0)
        features = np.vstack((a, b))[:, available]
        target = np.repeat([0, 1], len(a))
        estimate = np.zeros(len(target))
        for tr, val in StratifiedKFold(5, shuffle=True, random_state=718).split(features, target):
            clf = HistGradientBoostingClassifier(max_iter=50, max_leaf_nodes=7, min_samples_leaf=50,
                                                  l2_regularization=5., random_state=112)
            clf.fit(features[tr], target[tr])
            estimate[val] = clf.predict_proba(features[val])[:, 1]
        am, bm = np.nanmean(a[:, available], axis=0), np.nanmean(b[:, available], axis=0)
        std = np.sqrt((np.nanvar(a[:, available], axis=0) + np.nanvar(b[:, available], axis=0)) / 2)
        table = {field: {"masked_mean": float(x), "official_mean": float(y),
                         "standardized_difference": float((y-x) / max(z, 1e-9))}
                 for field, x, y, z in zip(np.asarray(FIELDS)[available], am, bm, std, strict=True)}
        report["scenarios"][name] = dict(n_each=len(a), cross_validated_auc=roc_auc_score(target, estimate),
                                        visible_features=table)
    args.out.write_text(json.dumps(report, indent=2))
    print({k: round(v["cross_validated_auc"], 4) for k, v in report["scenarios"].items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    p.add_argument("--panels", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(p.parse_args())
