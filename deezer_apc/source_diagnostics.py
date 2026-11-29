"""Measure candidate coverage and fixed source priors on saved validation slates."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .__main__ import K, scores_for, summarize
from .boosted_search import write_json
from .ranker_search import CachedSplit, validation_metrics


PRIOR_WEIGHTS = (0.10, 0.25)
SOURCE_PREFIXES = ("exact", "ease", "metadata", "alias")


def candidate_metrics(old, wide, names):
    if not np.array_equal(old.target_count, wide.target_count) or not np.array_equal(old.scenario, wide.scenario):
        raise ValueError("The caches must contain the same ordered validation playlists.")
    source_indexes = {source: [i for i, name in enumerate(names) if name.startswith(f"{source}_")]
                      for source in SOURCE_PREFIXES}
    source_indexes = {source: columns for source, columns in source_indexes.items() if columns}
    priors = {source: np.zeros(len(wide.ids), dtype=np.float32) for source in source_indexes}
    groups = defaultdict(list)

    for q, scenario in enumerate(wide.scenario):
        old_lo, old_hi = old.offsets[q:q + 2]
        lo, hi = wide.offsets[q:q + 2]
        old_ids, old_labels = old.ids[old_lo:old_hi], old.labels[old_lo:old_hi]
        ids, labels = wide.ids[lo:hi], wide.labels[lo:hi]
        old_sort = np.argsort(old_ids)
        old_ix = np.searchsorted(old_ids[old_sort], ids)
        shared = old_ix < len(old_ids)
        shared[shared] = old_ids[old_sort[old_ix[shared]]] == ids[shared]
        if not np.array_equal(old_labels[old_sort[old_ix[shared]]], labels[shared]):
            raise ValueError(f"Candidate relevance differs between caches on playlist {q}.")

        old_hits = int(old_labels.sum())
        wide_hits = int(labels.sum())
        new_hits = int(labels[~shared].sum())
        common_hits = wide_hits - new_hits
        target_count = int(wide.target_count[q])
        placed = np.lexsort((ids, -wide.reference[lo:hi]))[:K]
        measurements = {"old_candidates": len(old_ids), "wide_candidates": len(ids),
                        "new_candidates": int((~shared).sum()), "dropped_candidates": len(old_ids) - int(shared.sum()),
                        "hidden_tracks": target_count, "old_relevant": old_hits, "wide_relevant": wide_hits,
                        "novel_relevant": new_hits, "dropped_relevant": old_hits - common_hits,
                        "relevant_outside_wide": target_count - wide_hits,
                        "relevant_in_wide_below_50": wide_hits - int(labels[placed].sum())}
        ceilings = {}
        for label, total in (("old", old_hits), ("wide", wide_hits), ("union", old_hits + new_hits)):
            top = np.ones(min(total, K), dtype=np.float32)
            ceilings[label] = (*scores_for(top, target_count), total / target_count)

        source_support = {}
        covered = {}
        for source, columns in source_indexes.items():
            values = np.maximum(wide.features[lo:hi, columns], 0.0)
            supported = np.any(values > 0, axis=1)
            covered[source] = supported
            active = values.max(axis=0) > 0
            if active.any():
                values = values[:, active]
                values /= values.max(axis=0)
                prior = values.mean(axis=1)
                priors[source][lo:hi] = prior
                top = np.lexsort((ids, -prior))[:100]
                top_novel_relevant = int(labels[top][(~shared[top]) & supported[top]].sum())
            else:
                top_novel_relevant = 0
            source_support[source] = {
                "positive_score_candidates": int(supported.sum()),
                "positive_score_novel_relevant": int(labels[supported & ~shared].sum()),
                "top100_prior_novel_relevant": top_novel_relevant,
            }
        if len(covered) > 1:
            source_count = np.sum(list(covered.values()), axis=0)
            for source, support in covered.items():
                source_support[source]["exclusive_score_novel_relevant"] = int(labels[support & (source_count == 1) & ~shared].sum())
        row = measurements, ceilings, source_support
        groups["overall"].append(row)
        groups[str(scenario)].append(row)

    report = {}
    for scenario, rows in groups.items():
        measurements, ceilings, source_support = zip(*rows, strict=True)
        report[scenario] = {
            "playlists": len(rows),
            "means_per_playlist": {name: float(np.mean([q[name] for q in measurements])) for name in measurements[0]},
            "oracle": {name: summarize([q[name] for q in ceilings]) for name in ceilings[0]},
            "source_support_means": {
                source: {name: float(np.mean([q[source][name] for q in source_support]))
                         for name in source_support[0][source]}
                for source in source_indexes},
        }
    return report, priors


def blend_prior(reference, prior, offsets, weight):
    scores = np.empty(len(reference), dtype=np.float64)
    for lo, hi in zip(offsets[:-1], offsets[1:], strict=True):
        base = reference[lo:hi]
        source = prior[lo:hi]
        boundary_ix = len(base) - min(K, len(base))
        boundary = np.partition(base, boundary_ix)[boundary_ix]
        scale = max(float(base.max() - boundary), 1e-8)
        scores[lo:hi] = (base - boundary) / scale + weight * source
    return scores


def run(args):
    metadata = json.loads((args.wide / "screen.json").read_text(encoding="utf-8"))
    old = CachedSplit.read(args.old_cache, "validation")
    wide = CachedSplit.read(args.wide / "cache", "validation")
    original_scores = np.load(args.old_scores, mmap_mode="r", allow_pickle=False)
    names = metadata["feature_names"]
    if len(names) != wide.features.shape[1] or original_scores.shape != old.ids.shape:
        raise ValueError("The saved features or original winner scores do not match the cache schema.")

    coverage, priors = candidate_metrics(old, wide, names)
    metrics = {"original_winner": validation_metrics(old, original_scores),
               "wide_reference": validation_metrics(wide, wide.reference)}
    if len(priors) > 1:
        priors["mean_sources"] = np.mean(list(priors.values()), axis=0)
    for source, prior in priors.items():
        for weight in PRIOR_WEIGHTS:
            scores = blend_prior(wide.reference, prior, wide.offsets, weight)
            metrics[f"wide_plus_{source}_{weight:.2f}"] = validation_metrics(wide, scores)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {"ranking": metrics, "coverage": coverage})
    for name, result in metrics.items():
        overall = result["overall"]
        print(f"{name} score={overall['score']:.6f} recall={overall['recall_at_50']:.6f}", flush=True)
    for scenario, result in coverage.items():
        candidate = result["means_per_playlist"]
        ceilings = result["oracle"]
        print(f"{scenario} novel-hits={candidate['novel_relevant']:.2f} dropped-hits={candidate['dropped_relevant']:.2f} "
              f"oracle={ceilings['wide']['score']:.4f} old-oracle={ceilings['old']['score']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wide", type=Path, default=Path("artifacts/highscore"))
    parser.add_argument("--old-cache", type=Path, default=Path("artifacts/parallel/boosted"))
    parser.add_argument("--old-scores", type=Path, default=Path("artifacts/parallel/boosted-full/validation_scores.npy"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore/source_diagnostics.json"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
