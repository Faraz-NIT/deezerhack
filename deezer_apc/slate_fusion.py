"""Evaluate fixed top-100 ranker blends across two aligned validation caches."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .__main__ import K, scores_for, summarize
from .boosted_search import write_json


HEAD = 100
RECIPROCAL_OFFSET = 20
RIGHT_WEIGHTS = (0.25, 0.50, 0.75)
METHODS = ("reciprocal_rank", "boundary_score")


@dataclass(frozen=True)
class Slate:
    ids: np.ndarray
    labels: np.ndarray
    offsets: np.ndarray
    target_count: np.ndarray
    scenario: np.ndarray
    scores: np.ndarray

    @classmethod
    def read(cls, cache, score_path):
        names = ("ids", "labels", "offsets", "target_count", "scenario")
        fields = (np.load(cache / f"validation_{name}.npy", mmap_mode="r", allow_pickle=False) for name in names)
        scores = np.load(score_path, mmap_mode="r", allow_pickle=False)
        slate = cls(*fields, scores)
        if slate.ids.ndim != 1 or slate.labels.shape != slate.ids.shape or slate.scores.shape != slate.ids.shape:
            raise ValueError(f"Candidate and score shapes do not match in {cache}.")
        if (slate.scenario.ndim != 1 or not len(slate.scenario) or slate.target_count.shape != slate.scenario.shape
                or slate.offsets.shape != (len(slate.scenario) + 1,)
                or slate.offsets[0] != 0 or slate.offsets[-1] != len(slate.ids)
                or np.any(np.diff(slate.offsets) <= 0) or np.any(slate.target_count <= 0)):
            raise ValueError(f"Invalid playlist boundaries or hidden-track counts in {cache}.")
        if any(not np.issubdtype(values.dtype, np.integer) for values in (slate.ids, slate.offsets, slate.target_count)):
            raise ValueError(f"Candidate IDs, playlist boundaries and hidden-track counts must be integers in {cache}.")
        if np.any(slate.ids < 0) or np.any(~np.isfinite(slate.scores)) or np.any((slate.labels != 0) & (slate.labels != 1)):
            raise ValueError(f"Invalid candidate IDs, labels or scores in {cache}.")
        return slate

    def playlist(self, row):
        lo, hi = self.offsets[row:row + 2]
        return self.ids[lo:hi], self.labels[lo:hi], self.scores[lo:hi]


def order_by_score(ids, values, limit):
    return np.lexsort((ids, -values))[:limit]


def head_values(scores):
    ranks = np.arange(1, len(scores) + 1, dtype=np.float64)
    boundary = float(scores[min(K, len(scores)) - 1])
    span = float(scores[0]) - boundary
    if span <= 1e-8:
        span = float(scores[0] - scores[-1])
    normalized = (scores - scores[-1]) / span if span > 1e-8 else (len(scores) + 1 - ranks) / len(scores)
    return (1 / (RECIPROCAL_OFFSET + ranks), normalized)


def head_contributions(left_ids, left_scores, right_ids, right_scores):
    left_top = order_by_score(left_ids, left_scores, HEAD)
    right_top = order_by_score(right_ids, right_scores, HEAD)
    union, positions = np.unique(np.r_[left_ids[left_top], right_ids[right_top]], return_inverse=True)
    left_at, right_at = np.split(positions, [len(left_top)])
    left_values = np.zeros((len(METHODS), len(union)), dtype=np.float64)
    right_values = np.zeros_like(left_values)
    left_values[:, left_at] = head_values(left_scores[left_top])
    right_values[:, right_at] = head_values(right_scores[right_top])
    return union, left_values, right_values, left_top, right_top


def fuse(left_ids, left_scores, right_ids, right_scores, method, right_weight):
    """Return aligned IDs and scores on the union of both top-100 lists."""
    union, left, right, _, _ = head_contributions(left_ids, left_scores, right_ids, right_scores)
    row = METHODS.index(method)
    return union, (1 - right_weight) * left[row] + right_weight * right[row]


def joint_labels(left_ids, left_labels, right_ids, right_labels, row):
    union, positions = np.unique(np.r_[left_ids, right_ids], return_inverse=True)
    left_at, right_at = np.split(positions, [len(left_ids)])
    labels = np.full(len(union), -1, dtype=np.int8)
    labels[left_at] = left_labels
    common = labels[right_at] >= 0
    if np.any(labels[right_at[common]] != right_labels[common]):
        raise ValueError(f"Candidate relevance differs across caches on playlist row {row}.")
    labels[right_at] = right_labels
    if len(np.unique(left_at)) != len(left_at) or len(np.unique(right_at)) != len(right_at):
        raise ValueError(f"A cache contains duplicate track IDs on playlist row {row}.")
    return union, labels, int(common.sum()), int(right_labels[common].sum())


def evaluate(left, right):
    if not np.array_equal(left.target_count, right.target_count) or not np.array_equal(left.scenario, right.scenario):
        raise ValueError("Validation caches do not share ordered scenarios and hidden-track counts.")
    policies = {f"{method}_right_{weight:.2f}": {"method": method, "right_weight": weight,
                                                "head": HEAD, "reciprocal_offset": RECIPROCAL_OFFSET}
                for method in METHODS for weight in RIGHT_WEIGHTS}
    groups, coverages = defaultdict(lambda: defaultdict(list)), defaultdict(list)

    for row, (scenario, hidden) in enumerate(zip(left.scenario, left.target_count, strict=True)):
        left_ids, left_labels, left_scores = left.playlist(row)
        right_ids, right_labels, right_scores = right.playlist(row)
        all_ids, all_labels, overlap, common_hits = joint_labels(left_ids, left_labels, right_ids, right_labels, row)
        union, left_values, right_values, left_top, right_top = head_contributions(left_ids, left_scores, right_ids, right_scores)
        head_labels = all_labels[np.searchsorted(all_ids, union)]
        left_hits, right_hits = left_labels.sum(), right_labels.sum()
        all_hits, head_hits = all_labels.sum(), head_labels.sum()
        if all_hits > hidden:
            raise ValueError(f"Candidate union contains more positives than hidden tracks on playlist row {row}.")
        coverage = (len(left_ids), len(right_ids), overlap, len(all_ids), len(union), common_hits,
                    left_hits, right_hits, all_hits, head_hits)
        selected = {
            "left": (left_labels[left_top[:K]], left_hits),
            "right": (right_labels[right_top[:K]], right_hits),
            "full_union_oracle": (np.ones(min(K, all_hits), dtype=np.uint8), all_hits),
            "head_union_oracle": (np.ones(min(K, head_hits), dtype=np.uint8), head_hits),
        }
        for index, method in enumerate(METHODS):
            for weight in RIGHT_WEIGHTS:
                scores = (1 - weight) * left_values[index] + weight * right_values[index]
                top = order_by_score(union, scores, K)
                selected[f"{method}_right_{weight:.2f}"] = (head_labels[top], head_hits)
        for group in ("overall", str(scenario)):
            coverages[group].append(coverage)
            for name, (hits, candidates) in selected.items():
                groups[name][group].append((*scores_for(hits, int(hidden)), candidates / hidden))

    fields = ("left_candidates", "right_candidates", "shared_candidates", "full_union_candidates",
              "head_union_candidates", "shared_relevant", "left_relevant", "right_relevant",
              "full_union_relevant", "head_union_relevant")
    metrics = {name: {key: summarize(rows) for key, rows in by_scenario.items()} for name, by_scenario in groups.items()}
    coverage = {key: dict(zip(fields, np.mean(rows, axis=0).tolist(), strict=True)) for key, rows in coverages.items()}
    return metrics, coverage, policies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left-cache", type=Path, required=True)
    parser.add_argument("--left-scores", type=Path, required=True)
    parser.add_argument("--right-cache", type=Path, required=True)
    parser.add_argument("--right-scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore/slate_fusion.json"))
    args = parser.parse_args()
    left = Slate.read(args.left_cache, args.left_scores)
    right = Slate.read(args.right_cache, args.right_scores)
    metrics, coverage, policies = evaluate(left, right)
    best = max(policies, key=lambda name: metrics[name]["overall"]["score"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {"best_fixed_blend": best, "policies": policies, "validation": metrics, "coverage_means": coverage})
    for name, groups in metrics.items():
        overall = groups["overall"]
        print(f"{name} score={overall['score']:.6f} recall={overall['recall_at_50']:.6f}", flush=True)


if __name__ == "__main__":
    main()
