"""Measure a fixed candidate-head blend against the saved dual-slate ranker."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .__main__ import K, scores_for, summarize
from .slate_fusion import METHODS, Slate, fuse, head_contributions, joint_labels


def compare(args):
    left = Slate.read(args.left, args.left / "validation_reference.npy")
    right = Slate.read(args.right, args.right / "validation_reference.npy")
    challenger = Slate.read(args.challenger, args.scores)
    leader = Slate.read(args.leader_cache, args.leader_scores) if args.leader_cache else None
    extension = Slate.read(args.leader_extension_cache, args.leader_extension_scores) if args.leader_extension_cache else None
    leader_heads = [(slate, weight, None) for slate, weight in ((leader, args.leader_weight),
                                                               (extension, args.leader_extension_weight)) if slate is not None]
    leader_heads.extend((Slate.read(cache, scores), weight, scenario)
                        for cache, scores, weight, scenario in args.leader_extra)
    scenarios_present = set(left.scenario.tolist())
    challenger_scenarios = set(args.challenger_scenario or ())
    restricted = challenger_scenarios | {scenario for _, _, scenario in leader_heads if scenario is not None}
    if not restricted.issubset(scenarios_present):
        raise ValueError(f"Unknown playlist scenarios: {sorted(restricted - scenarios_present)}")
    for other in (right, challenger, *(slate for slate, _, _ in leader_heads)):
        if not np.array_equal(left.scenario, other.scenario) or not np.array_equal(left.target_count, other.target_count):
            raise ValueError("The candidate caches do not share the same ordered validation holdout.")
    anchor_recipe = json.loads((args.anchor / "recipe.json").read_text(encoding="utf-8"))
    width = anchor_recipe["top"]
    anchor = np.load(args.anchor / "validation_scores.npy", mmap_mode="r", allow_pickle=False)
    anchor_top = np.load(args.anchor / "validation_top50.npy", mmap_mode="r", allow_pickle=False)
    trials = defaultdict(list)
    scenarios = defaultdict(lambda: defaultdict(list))
    offset = 0
    for row, target_count in enumerate(left.target_count):
        scenario = str(left.scenario[row])
        left_ids, left_labels, left_reference = left.playlist(row)
        right_ids, right_labels, right_reference = right.playlist(row)
        other_ids, other_labels, other_scores = challenger.playlist(row)
        first = left_ids[np.lexsort((left_ids, -left_reference))[:width]]
        second = right_ids[np.lexsort((right_ids, -right_reference))[:width]]
        original_ids = np.union1d(first, second)
        original_scores = anchor[offset:offset + len(original_ids)]
        offset += len(original_ids)
        original_top = original_ids[np.lexsort((original_ids, -original_scores))[:K]]
        if not np.array_equal(original_top, anchor_top[row]):
            raise ValueError(f"Could not reproduce the stored anchor ranking for playlist row {row}.")
        joint_ids, joint_targets, _, _ = joint_labels(left_ids, left_labels, right_ids, right_labels, row)
        for leader_head, weight, condition in leader_heads:
            if condition is not None and scenario != condition:
                continue
            leader_ids, leader_labels, leader_scores = leader_head.playlist(row)
            joint_ids, joint_targets, _, _ = joint_labels(joint_ids, joint_targets, leader_ids, leader_labels, row)
            original_ids, original_scores = fuse(original_ids, original_scores, leader_ids, leader_scores,
                                                 "boundary_score", weight)
            original_top = original_ids[np.lexsort((original_ids, -original_scores))[:K]]
        all_ids, labels, _, _ = joint_labels(joint_ids, joint_targets, other_ids, other_labels, row)
        head, prior, candidate, _, _ = head_contributions(original_ids, original_scores, other_ids, other_scores)
        outcomes = labels[np.searchsorted(all_ids, head)]
        head_recall = outcomes.sum() / target_count
        old = labels[np.searchsorted(all_ids, original_top)]
        solo = other_labels[np.lexsort((other_ids, -other_scores))[:K]]
        def record(name, relevance):
            result = (*scores_for(relevance, int(target_count)), head_recall)
            trials[name].append(result)
            scenarios[name][scenario].append(result)

        record("anchor", old)
        record("challenger", solo)
        for method, left_values, right_values in zip(METHODS, prior, candidate, strict=True):
            for weight in (0.20, 0.35, 0.50):
                hits = old
                if not challenger_scenarios or scenario in challenger_scenarios:
                    scores = (1 - weight) * left_values + weight * right_values
                    order = np.lexsort((head, -scores))[:K]
                    hits = outcomes[order]
                record(f"{method}_{weight:.2f}", hits)
    if offset != len(anchor):
        raise ValueError("The saved anchor scores do not cover exactly the validation queries.")
    results = {name: summarize(rows) for name, rows in trials.items()}
    best = max(results, key=lambda name: results[name]["score"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"selected": best, "validation": results, "challenger_scenario": args.challenger_scenario,
              "anchor_leader_weight": args.leader_weight if leader is not None else None,
              "anchor_extension_weight": args.leader_extension_weight if extension is not None else None,
              "anchor_extra": [[str(cache), str(scores), weight, scenario]
                               for cache, scores, weight, scenario in args.leader_extra],
              "scenarios": {name: {mode: summarize(rows) for mode, rows in groups.items()}
                            for name, groups in scenarios.items()}}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, metrics in results.items():
        print(f"{name}: {metrics['score']:.8f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, default=Path("artifacts/highscore/cache"))
    parser.add_argument("--right", type=Path, default=Path("artifacts/highscore-metadata/cache"))
    parser.add_argument("--anchor", type=Path, default=Path("artifacts/highscore/union-head-extended"))
    parser.add_argument("--challenger", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--leader-cache", type=Path)
    parser.add_argument("--leader-scores", type=Path)
    parser.add_argument("--leader-weight", type=float, default=0.35)
    parser.add_argument("--leader-extension-cache", type=Path)
    parser.add_argument("--leader-extension-scores", type=Path)
    parser.add_argument("--leader-extension-weight", type=float, default=0.50)
    parser.add_argument("--leader-extra", action="append", nargs=4, default=[],
                        metavar=("CACHE", "SCORES", "WEIGHT", "SCENARIO"),
                        help="Extend the frozen anchor again. Use 'all' to apply to every scenario.")
    parser.add_argument("--challenger-scenario", action="append",
                        help="Apply the challenger only to the specified playlists. Repeat for multiple scenarios.")
    args = parser.parse_args()
    if bool(args.leader_cache) != bool(args.leader_scores) or not 0 <= args.leader_weight <= 1:
        parser.error("Supply both leader paths and a weight from zero to one to compose the anchor.")
    if (bool(args.leader_extension_cache) != bool(args.leader_extension_scores)
            or (args.leader_extension_cache is not None and args.leader_cache is None)
            or not 0 <= args.leader_extension_weight <= 1):
        parser.error("Supply an initial leader, both extension paths and a weight from zero to one to extend the anchor.")
    extras = []
    for cache, scores, raw_weight, scenario in args.leader_extra:
        try:
            weight = float(raw_weight)
        except ValueError:
            parser.error("Additional anchor weights must be numbers from zero to one.")
        if not 0 <= weight <= 1:
            parser.error("Additional anchor weights must be numbers from zero to one.")
        extras.append((Path(cache), Path(scores), weight, None if scenario == "all" else scenario))
    args.leader_extra = extras
    compare(args)


if __name__ == "__main__":
    main()
