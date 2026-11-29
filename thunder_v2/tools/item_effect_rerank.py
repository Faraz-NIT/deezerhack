"""Estimate regularized track-level logit corrections for an existing playlist ranker."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from near_duplicate_retrieval import rank_candidates
from tail_ceiling import DISCOUNT, IDEAL, summarize


GRID = (0., .025, .05, .10, .20, .35)
CUTS = np.array([1, 2, 4, 8, 15, 25, 38, 50, 70, 100, 140, 180])


def panel(folder, name):
    with np.load(folder / f"{name}.npz", allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def truth(frame, i):
    lo, hi = frame["hid_ptr"][i:i + 2]
    return np.unique(frame["hid_idx"][lo:hi])


def fit(frame):
    ids = frame["ids"]
    eligible = ids >= 0
    labels = np.zeros(ids.shape, dtype=np.float32)
    for i in range(len(ids)):
        labels[i] = np.isin(ids[i], truth(frame, i))
    # Different scenario and rank strata have different hit rates; compare each
    # track to other songs recommended in comparable positions on held-out playlists.
    rank_band = np.searchsorted(CUTS, np.arange(ids.shape[1]), side="right")
    group = ((len(CUTS) + 1) * frame["scenario"][:, None].astype(np.int64) + rank_band)[eligible]
    count = np.bincount(group)
    hits = np.bincount(group, weights=labels[eligible])
    prior = (hits + 2.) / (count + 20.)
    expected = prior[group]
    items, ix, freq = np.unique(ids[eligible], return_inverse=True, return_counts=True)
    residual = np.bincount(ix, weights=labels[eligible] - expected)
    information = np.bincount(ix, weights=expected * (1. - expected))
    effect = np.clip(residual / (information + 2.), -2.5, 2.5)
    # Permute only within exposure-frequency bins. The control preserves the scale
    # of the corrections for popular and rare songs but breaks the ID association.
    buckets = np.floor(2. * np.log2(freq)).astype(np.int32)
    control = effect.copy()
    rng = np.random.default_rng(7913)
    for band in np.unique(buckets):
        members = np.flatnonzero(buckets == band)
        control[members] = effect[rng.permutation(members)]
    return items, effect, control


def adjustments(ids, catalog, effect):
    slot = catalog.searchsorted(ids)
    idx = np.minimum(slot, len(catalog) - 1)
    return np.where((slot < len(catalog)) & (ids == catalog[idx]), effect[idx], 0.)


def rerank(frame, delta, weight):
    if not weight:
        return frame["final_ids"].copy()
    top = np.empty_like(frame["final_ids"])
    for i, length in enumerate(frame["lengths"]):
        ids = frame["ids"][i, :length]
        scores = frame["scores"][i, :length]
        span = max(1e-5, scores[0] - scores[49])
        values = scores + weight * span * delta[i, :length]
        order = np.argsort(-values, kind="stable")
        ids = ids[order]
        if frame["near_weights"][i]:
            valid = frame["near_ids"][i] >= 0
            ids = rank_candidates(ids, values[order], frame["near_ids"][i, valid], frame["near_scores"][i, valid],
                                  [frame["near_weights"][i]])[0]
        top[i] = ids[:50]
    return top


def quality(frame, predictions, rows):
    outcome = np.empty((len(rows), 2))
    for k, i in enumerate(rows):
        hidden = truth(frame, i)
        hit = np.isin(predictions[i], hidden)
        outcome[k] = hit @ DISCOUNT / IDEAL[min(50, len(hidden))], hit.sum() / len(hidden)
    return summarize(outcome, frame["scenario"][rows])


def score_scope(frame, catalog, effect, control, weights, sections):
    results = {}
    for arm, values in (("track", effect), ("shuffled", control)):
        delta = adjustments(frame["ids"], catalog, values)
        results[arm] = {}
        for weight in weights:
            ranked = rerank(frame, delta, weight)
            results[arm][weight] = {name: quality(frame, ranked, rows) for name, rows in sections.items()}
    return results


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    training = panel(args.panels, "development_70000_80000")
    if not np.array_equal(training["rows"], np.arange(70000, 80000)):
        raise ValueError("The item-effect fit requires the predeclared 10,000 training queries")
    catalog, effect, control = fit(training)
    np.savez_compressed(args.out / "effects.npz", ids=catalog, effect=effect, control=control)
    dev = panel(args.panels, "development_60000_65000")
    if not np.array_equal(dev["rows"], np.arange(60000, 65000)):
        raise ValueError("Development rows changed")
    # The preceding confidence gate trained on 60–62k. Leave these rows out of all
    # child selection. These two ranges contain no item-effect or gate training labels.
    sections = {"selection": np.arange(2000, 3500), "confirmation": np.arange(3500, 5000)}
    screen = score_scope(dev, catalog, effect, control, GRID, sections)
    get = lambda name, weight, split: screen[name][weight][split]["overall"]["score"]
    weight = max(GRID, key=lambda w: (get("track", w, "selection"), -w))
    accepted = weight > 0 and all(get("track", weight, s) > max(get("track", 0., s), get("shuffled", weight, s))
                                  for s in sections)
    frozen = weight if accepted else 0.
    valid = panel(args.panels, "validation")
    scored = score_scope(valid, catalog, effect, control, sorted({0., weight}), {"fixed": np.arange(len(valid["rows"]))})
    parent = scored["track"][0.]["fixed"]["overall"]["score"]
    if abs(parent - args.parent_score) > 1e-10:
        raise ValueError(f"Expected {args.parent_score}, replayed {parent}")
    actual = scored["track"][frozen]["fixed"]
    promote = accepted and actual["overall"]["score"] > max(parent, scored["shuffled"][weight]["fixed"]["overall"]["score"])
    reserve = panel(args.panels, "reserve_65000_70000")
    extra = score_scope(reserve, catalog, effect, control, sorted({0., frozen}), {"reserve": np.arange(len(reserve["rows"]))})
    ranked = rerank(valid, adjustments(valid["ids"], catalog, effect), frozen)
    np.savez_compressed(args.out / "validation_top50.npz", rows=valid["rows"], top50=ranked)
    report = {"source": "https://doi.org/10.1145/2939672.2939684", "fit_rows": [70000, 80000],
              "selection_rows": [62000, 63500], "confirmation_rows": [63500, 65000],
              "screen": screen, "proposed_weight": weight, "frozen_weight": frozen, "fixed": scored,
              "selected": actual, "parent_score": parent, "promoted": bool(promote), "reserve": extra}
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2))
    if promote and args.export:
        import pyarrow.parquet as pq
        from scenario_union import write_submission
        test = panel(args.panels, "test")
        ranked = rerank(test, adjustments(test["ids"], catalog, effect), frozen)
        proc = args.root / "proc"
        report["submission_sha256"] = write_submission(args.root, args.out / "submission.csv", SimpleNamespace(masks=test),
                    pq.ParquetFile(proc / "track_ids.parquet"), test["playlist_ids"].tolist(), ranked)
        (args.out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"parent": parent, "selection_weight": weight, "effective_weight": frozen,
                      "validation": actual["overall"], "promoted": bool(promote)}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panels", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    p.add_argument("--parent-score", type=float, required=True)
    p.add_argument("--export", action="store_true")
    run(p.parse_args())
