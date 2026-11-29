"""Compare fixed album-completion gates on a saved two-slate ranking."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .__main__ import K, scores_for, summarize
from .boosted_search import write_json
from .ranker_search import CachedSplit
from .union_head_ranker import UnionPlan, joined_labels


POLICIES = {
    "album_majority_weak": (3, 0.60, 0.14, 0.0),
    "album_majority_medium": (3, 0.60, 0.30, 0.0),
    "album_majority_strong": (3, 0.60, 0.65, 0.0),
    "album_two_soft": (2, 0.40, 0.16, 0.0),
    "album_concentrated": (4, 0.80, 0.75, 0.0),
    "album_or_artist": (3, 0.60, 0.25, 0.13),
}


def count_columns(names):
    fields = ("known_seed_count", "same_album_count", "same_artist_count")
    return tuple(names.index(name) if name in names else None for name in fields)


@dataclass(frozen=True)
class CandidateContext:
    seed_count: int
    album: np.ndarray
    artist: np.ndarray
    album_max: float
    artist_max: float


def prompt_context(left, right, left_rows, right_rows, left_columns, right_columns):
    sides = ((left, left_rows, left_columns), (right, right_rows, right_columns))
    known = [int(values[0, columns[0]]) for values, _, columns in sides if columns[0] is not None]
    if len(set(known)) > 1:
        raise ValueError("The two slates disagree on the observed seed count.")
    seed_count = known[0] if known else 0
    matches, best = [], []
    for field in (1, 2):
        observed = np.full(len(left_rows), np.nan, dtype=np.float32)
        maximum = 0.0
        for values, rows, columns in sides:
            if columns[field] is None:
                continue
            counts = values[:, columns[field]]
            valid = rows >= 0
            common = valid & np.isfinite(observed)
            if not np.array_equal(observed[common], counts[rows[common]]):
                raise ValueError("The two slates disagree on known album or artist matches.")
            observed[valid] = counts[rows[valid]]
            maximum = max(maximum, float(counts.max(initial=0)))
        matches.append(observed)
        best.append(maximum)
    return CandidateContext(seed_count, matches[0], matches[1], best[0], best[1])


def adjust_scores(ids, scores, context, policy, order=None):
    """Boost the observed dominant album, or use a smaller concentrated-artist fallback."""
    bounds, fraction, album_boost, artist_boost = policy
    prior = context.seed_count
    if not prior:
        return scores, None
    if context.album_max >= bounds and context.album_max / prior >= fraction:
        match = context.album == context.album_max
        amount, gate = album_boost * context.album_max / prior, "album"
    elif artist_boost and context.artist_max >= 4 and context.artist_max / prior >= 0.75:
        match = context.artist == context.artist_max
        amount, gate = artist_boost * context.artist_max / prior, "artist"
    else:
        return scores, None
    if not match.any():
        return scores, None
    if order is None:
        order = np.lexsort((ids, -scores))
    spread = scores[order[0]] - scores[order[min(K, len(order)) - 1]]
    if spread <= 1e-8:
        return scores, None
    revised = np.array(scores, dtype=np.float64, copy=True)
    revised[match] += amount * spread
    return revised, gate


def evaluate(left, right, left_columns, right_columns, scores, top, expected_top=None):
    if not np.array_equal(left.scenario, right.scenario) or not np.array_equal(left.target_count, right.target_count):
        raise ValueError("Validation slates must preserve the same scenario and hidden-track order.")
    measures = defaultdict(lambda: defaultdict(list))
    cursor = 0
    for row, (scenario, hidden) in enumerate(zip(left.scenario, left.target_count, strict=True)):
        lo, hi = left.offsets[row:row + 2]
        r_lo, r_hi = right.offsets[row:row + 2]
        left_ids, right_ids = left.ids[lo:hi], right.ids[r_lo:r_hi]
        l_prior, r_prior = left.reference[lo:hi], right.reference[r_lo:r_hi]
        left_head = np.lexsort((left_ids, -l_prior))[:top]
        right_head = np.lexsort((right_ids, -r_prior))[:top]
        ids = np.union1d(left_ids[left_head], right_ids[right_head])
        left_rows = UnionPlan.lookup(left_ids, ids)
        right_rows = UnionPlan.lookup(right_ids, ids)
        labels = joined_labels(left.labels[lo:hi], left_rows, right.labels[r_lo:r_hi], right_rows)
        values = scores[cursor:cursor + len(ids)]
        if len(values) != len(ids) or not np.isfinite(values).all():
            raise ValueError("The saved score array does not match the reconstructed union head.")
        cursor += len(ids)
        order = np.lexsort((ids, -values))
        before = order[:K]
        if expected_top is not None and not np.array_equal(expected_top[row], ids[before]):
            raise ValueError(f"The saved union top-50 differs from the reconstructed ranking on row {row}.")
        context = prompt_context(left.features[lo:hi], right.features[r_lo:r_hi], left_rows, right_rows,
                                 left_columns, right_columns)
        candidate_recall = labels.sum() / hidden
        original = (*scores_for(labels[before], int(hidden)), candidate_recall, False, False, 0)
        modes = {"original": original}
        for name, policy in POLICIES.items():
            revised, gate = adjust_scores(ids, values, context, policy, order)
            after = np.lexsort((ids, -revised))[:K] if gate else before
            swaps = len(before) - np.intersect1d(before, after, assume_unique=True).size if gate else 0
            modes[name] = (*scores_for(labels[after], int(hidden)), candidate_recall,
                           gate == "album", gate == "artist", swaps)
        for key in ("overall", str(scenario)):
            for name, measure in modes.items():
                measures[name][key].append(measure)
    if cursor != len(scores):
        raise ValueError("The saved score array has rows outside the reconstructed validation union.")

    report = {}
    for name, groups in measures.items():
        report[name] = {}
        for scenario, records in groups.items():
            values = np.asarray(records)
            report[name][scenario] = {**summarize(values[:, :3]),
                                      "album_gate_playlists": int(values[:, 3].sum()),
                                      "artist_gate_playlists": int(values[:, 4].sum()),
                                      "changed_top50_playlists": int(np.count_nonzero(values[:, 5])),
                                      "mean_top50_swaps": float(values[:, 5].mean())}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left-cache", type=Path, default=Path("artifacts/highscore/cache"))
    parser.add_argument("--right-cache", type=Path, default=Path("artifacts/highscore-metadata/cache"))
    parser.add_argument("--anchor", type=Path, default=Path("artifacts/highscore/union-head-extended"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore/album_completion.json"))
    args = parser.parse_args()

    recipe = json.loads((args.anchor / "recipe.json").read_text(encoding="utf-8"))
    caches = args.left_cache, args.right_cache
    names = [json.loads((folder / "meta.json").read_text(encoding="utf-8"))["feature_names"] for folder in caches]
    if names != [recipe["left_names"], recipe["right_names"]]:
        raise ValueError("The two cache schemas must match the saved union ranker.")
    left, right = [CachedSplit.read(folder, "validation") for folder in caches]
    scores = np.load(args.anchor / "validation_scores.npy", mmap_mode="r", allow_pickle=False)
    path_top = args.anchor / "validation_top50.npy"
    saved_top = np.load(path_top, mmap_mode="r", allow_pickle=False) if path_top.is_file() else None
    report = evaluate(left, right, count_columns(names[0]), count_columns(names[1]), scores, recipe["top"], saved_top)
    original = report["original"]["overall"]["score"]
    if not np.isclose(original, recipe["validation_score"], atol=1e-8, rtol=0):
        raise ValueError("The reconstructed baseline does not match the union recipe's saved score.")
    best = max(POLICIES, key=lambda name: report[name]["overall"]["score"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {"best_fixed_policy": best, "policies": POLICIES, "validation": report})
    for name, metrics in report.items():
        overall = metrics["overall"]
        print(f"{name} score={overall['score']:.8f} recall={overall['recall_at_50']:.8f} "
              f"album={overall['album_gate_playlists']} artist={overall['artist_gate_playlists']} "
              f"changed={overall['changed_top50_playlists']}", flush=True)


if __name__ == "__main__":
    main()
