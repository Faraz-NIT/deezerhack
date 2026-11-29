"""Prospective frozen retrieval comparison on 6,000 previously unused playlist identities."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import xgboost as xgb

from artist_fresh_candidates import main as render_artist
from combine_fresh_recall_sources import FEATURES, models, paired, prepare
from remask_recall_benchmark import COUNTS, build_masks, native
from render_locked_exposure_candidates import run as render_als
from train_remasked_recall_union import outcome, summary, top


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def score_intervals(p, values, parent_values):
    rng = np.random.default_rng(88361)
    samples = np.zeros((1500, 2, 2))
    for scene, weight in enumerate(COUNTS / COUNTS.sum()):
        rows = np.flatnonzero(p["scenario"] == scene)
        draw = rng.choice(rows, size=(len(samples), len(rows)))
        for j, x in enumerate((values, parent_values)):
            samples[:, j] += weight * x[draw, :2].mean(axis=1)
    score = 2 * samples.prod(axis=2) / samples.sum(axis=2)
    return np.quantile(score[:, 0] - score[:, 1], [0.025, 0.975]).tolist()


def run(args):
    out, work = args.out, args.work
    out.mkdir(exist_ok=False, parents=True)
    recipe = {
        "primary": "combined",
        "reference": "ordinary playlist/title/native ranker",
        "metric": "Official-scenario-weighted harmonic score at 50; also report plain Recall@50",
        "secondary": "Equal probability average on shared candidates; combined score for new candidates",
        "splits": [["replication", 50000, 60000, 6000]],
        "model_sha256": {
            k: sha(work / name)
            for k, name in (
                ("ordinary", "union/ordinary.ubj"),
                ("combined", "combined/combined.ubj"),
            )
        },
    }
    (out / "recipe.json").write_text(json.dumps(recipe, indent=2))
    _, names, seeds, h, titles = build_masks(args.root, out, recipe["splits"])
    with np.load(out / "panels.npz") as f:
        identities = f["aliases"]
    for previous in ("fresh", "lockbox"):
        with np.load(work / previous / "panels.npz") as f:
            if np.intersect1d(identities, f["aliases"]).size:
                raise ValueError("Previous cohort shares identities with replication")
    native(
        SimpleNamespace(root=args.root, out=out, queries_only=False),
        seeds,
        names,
        h,
        titles,
    )
    art = out / "artist.npz"
    als = out / "als.npz"
    render_als(
        SimpleNamespace(
            root=args.root,
            lockbox=out,
            model=args.als_model,
            output=als,
            count=6000,
            row_start=50000,
            row_stop=60000,
        )
    )
    render_artist(out / "panels.npz", art, 6000)
    prepare(SimpleNamespace(root=args.root, fresh=out, out=out, artist=art, als=als))
    old, combined = models(work / "combined", work / "union", None)
    if any(
        sha(work / location) != recipe["model_sha256"][key]
        for key, location in (
            ("ordinary", "union/ordinary.ubj"),
            ("combined", "combined/combined.ubj"),
        )
    ):
        raise ValueError("A frozen checkpoint changed")
    x, ids, ptr = (
        np.load(out / (k + ".npy"), mmap_mode="r")
        for k in ("features", "ids", "offsets")
    )
    with np.load(out / "panels.npz") as f:
        p = dict(f)
    ranks = {k: [] for k in ("ordinary", "combined", "equal_blend")}
    for start in range(0, len(identities), 128):
        end = min(len(identities), start + 128)
        block = x[ptr[start] : ptr[end]]
        base = old.predict(
            xgb.DMatrix(
                np.ascontiguousarray(block[:, : len(FEATURES)]),
                feature_names=list(FEATURES),
                nthread=3,
            )
        )
        boost = combined.inplace_predict(block, validate_features=False)
        for i in range(start, end):
            sl = slice(ptr[i] - ptr[start], ptr[i + 1] - ptr[start])
            visible = block[sl]
            known = np.any(visible[:, (2, 4, 6)] > 0, axis=1)
            songs = ids[ptr[i] : ptr[i + 1]]
            mix = np.where(known, 0.5 * (base[sl] + boost[sl]), boost[sl])
            ranks["ordinary"].append(top(songs[known], base[sl][known], 50)[0])
            ranks["combined"].append(top(songs, boost[sl], 50)[0])
            ranks["equal_blend"].append(top(songs, mix, 50)[0])
    ranks = {k: np.stack(v) for k, v in ranks.items()}
    rows = np.arange(len(identities))
    vals = {k: outcome(p, rows, v) for k, v in ranks.items()}
    report = {k: summary(p, rows, v) for k, v in vals.items()}
    for k in ("combined", "equal_blend"):
        s = paired(p, rows, ranks[k], ranks["ordinary"], vals[k], vals["ordinary"])
        s["harmonic_delta_95"] = score_intervals(p, vals[k], vals["ordinary"])
        report[k]["vs_ordinary"] = s
    np.savez_compressed(out / "ranks.npz", rows=p["rows"], aliases=identities, **ranks)
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print({k: r["official_mix"] for k, r in report.items()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path.home() / "dz")
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--als-model", type=Path, required=True)
    run(cli.parse_args())
