"""Screen fixed aligned C-score blends before the frozen A+B head fusion."""

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from .__main__ import K, scores_for, summarize
from .ranker_search import evaluate_blend
from .slate_fusion import Slate, fuse, joint_labels, order_by_score


CALIBRATIONS = ("cutoff", "central_range")
PAIR_WEIGHTS = (0.25, 0.50, 0.75)
SEED_SCENARIO = "title_first_10"
SEED_WEIGHT = 0.20
C_WEIGHT = 0.50


@dataclass(frozen=True)
class Blend:
    calibration: str
    pair_weight: float
    seed_weight: float = 0.0

    @property
    def name(self):
        base = f"{self.calibration}_pair_{self.pair_weight:.2f}"
        return f"{base}_seed10_{self.seed_weight:.2f}" if self.seed_weight else base

    def scores(self, models, scenario):
        seed_weight = self.seed_weight if scenario == SEED_SCENARIO else 0.0
        mixture = [("joint", (1 - seed_weight) * (1 - self.pair_weight)),
                   ("pair", (1 - seed_weight) * self.pair_weight)]
        if seed_weight:
            mixture.append(("seed", seed_weight))
        return evaluate_blend(models, mixture, (0, len(models["joint"])), self.calibration)


def verify_alignment(reference, other, name):
    for field in ("offsets", "target_count", "scenario", "ids", "labels"):
        if not np.array_equal(getattr(reference, field), getattr(other, field)):
            raise ValueError(f"The independently loaded {name} C cache differs in {field}.")


def verify_holdout(reference, other, name):
    if not all(np.array_equal(getattr(reference, field), getattr(other, field))
               for field in ("scenario", "target_count")):
        raise ValueError(f"{name} does not use the same ordered validation playlists as C.")


def anchor_rows(left, right, width, saved, top):
    offset = 0
    for row in range(len(left.scenario)):
        left_ids, left_labels, left_prior = left.playlist(row)
        right_ids, right_labels, right_prior = right.playlist(row)
        ids = np.union1d(left_ids[order_by_score(left_ids, left_prior, width)],
                         right_ids[order_by_score(right_ids, right_prior, width)])
        scores = saved[offset:offset + len(ids)]
        offset += len(ids)
        if len(scores) != len(ids) or not np.array_equal(ids[order_by_score(ids, scores, K)], top[row]):
            raise ValueError(f"The saved A+B ranking did not reproduce for validation playlist row {row}.")
        all_ids, labels, _, _ = joint_labels(left_ids, left_labels, right_ids, right_labels, row)
        yield ids, scores, all_ids, labels
    if offset != len(saved):
        raise ValueError("The saved A+B score vector has unmatched candidate rows.")


def measure(left, right, joint, pair, seed, anchor_width, anchor_scores, anchor_top):
    verify_alignment(joint, pair, "pair")
    if seed is not None:
        verify_alignment(joint, seed, "seed-interaction")
    verify_holdout(joint, left, "A")
    verify_holdout(joint, right, "B")
    if (anchor_width < K or anchor_scores.ndim != 1 or not np.isfinite(anchor_scores).all()
            or anchor_top.shape != (len(joint.scenario), K)):
        raise ValueError("Invalid frozen A+B score or top-50 arrays.")
    policies = [Blend(calibration, weight, amount) for calibration in CALIBRATIONS for weight in PAIR_WEIGHTS
                for amount in ((0.0, SEED_WEIGHT) if seed is not None else (0.0,))]
    results = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    frozen = anchor_rows(left, right, anchor_width, anchor_scores, anchor_top)
    for row, (ab_ids, ab_scores, background_ids, background_labels) in enumerate(frozen):
        c_ids, c_labels, base = joint.playlist(row)
        scenario, hidden = str(joint.scenario[row]), int(joint.target_count[row])
        models = {"joint": base, "pair": pair.playlist(row)[2]}
        if seed is not None and scenario == SEED_SCENARIO:
            models["seed"] = seed.playlist(row)[2]
        known, labels, _, _ = joint_labels(background_ids, background_labels, c_ids, c_labels, row)
        if int(labels.sum()) > hidden:
            raise ValueError(f"The candidate caches contain too many relevant tracks on validation row {row}.")

        def record(name, stage, ids, scores, relevant):
            hits = relevant[order_by_score(ids, scores, K)]
            observation = (*scores_for(hits, hidden), int(relevant.sum()) / hidden)
            results[name][stage]["overall"].append(observation)
            results[name][stage][scenario].append(observation)

        def record_final(name, ids, scores):
            record(name, "final", ids, scores, labels[np.searchsorted(known, ids)])

        def save_trial(name, scores):
            record(name, "C", c_ids, scores, c_labels)
            record_final(name, *fuse(ab_ids, ab_scores, c_ids, scores, "boundary_score", C_WEIGHT))

        record_final("A+B", ab_ids, ab_scores)
        save_trial("joint", models["joint"])
        save_trial("pair", models["pair"])
        old_ids, old_scores = fuse(ab_ids, ab_scores, c_ids, models["joint"], "boundary_score", C_WEIGHT)
        record_final("nested_joint_pair", *fuse(old_ids, old_scores, c_ids, models["pair"], "boundary_score", 0.50))
        if seed is not None:
            next_head = (fuse(old_ids, old_scores, c_ids, models["seed"], "boundary_score", 0.50)
                         if "seed" in models else (old_ids, old_scores))
            record_final("nested_joint_seed10", *next_head)
        for policy in policies:
            save_trial(policy.name, policy.scores(models, scenario))
    metrics = {name: {stage: {scenario: summarize(rows) for scenario, rows in groups.items()}
                      for stage, groups in stages.items()} for name, stages in results.items()}
    return policies, metrics


def aligned_scores(policy, joint, pair, seed):
    output = np.empty(len(joint.ids), dtype=np.float64)
    for row, (lo, hi) in enumerate(zip(joint.offsets[:-1], joint.offsets[1:], strict=True)):
        scenario = str(joint.scenario[row])
        models = {"joint": joint.scores[lo:hi], "pair": pair.scores[lo:hi]}
        if policy.seed_weight and scenario == SEED_SCENARIO:
            if seed is None:
                raise ValueError("The recipe requires scores from seed interaction.")
            models["seed"] = seed.scores[lo:hi]
        output[lo:hi] = policy.scores(models, scenario)
    return output


def run(args):
    left = Slate.read(args.a_cache, args.a_cache / "validation_reference.npy")
    right = Slate.read(args.b_cache, args.b_cache / "validation_reference.npy")
    joint = Slate.read(args.joint_cache, args.joint_scores)
    pair = Slate.read(args.pair_cache, args.pair_scores)
    seed = Slate.read(args.seed_cache, args.seed_scores) if args.seed_cache else None
    anchor = json.loads((args.anchor / "recipe.json").read_text(encoding="utf-8"))
    anchor_scores = np.load(args.anchor / "validation_scores.npy", mmap_mode="r", allow_pickle=False)
    anchor_top = np.load(args.anchor / "validation_top50.npy", mmap_mode="r", allow_pickle=False)
    policies, metrics = measure(left, right, joint, pair, seed, anchor["top"], anchor_scores, anchor_top)
    best = max(policies, key=lambda policy: metrics[policy.name]["final"]["overall"]["score"])
    best_metrics = metrics[best.name]["final"]["overall"]
    recipe = {"name": best.name, "C_blend": asdict(best), "seed_scenario": SEED_SCENARIO,
              "A_B_head_fusion": {"method": "boundary_score", "C_weight": C_WEIGHT},
              "inputs": {key: str(value) for key, value in vars(args).items()
                         if key.endswith(("_cache", "_scores")) and value is not None},
              "anchor": str(args.anchor), "validation": best_metrics,
              "incumbent_score": args.incumbent_score,
              "beats_incumbent": best_metrics["score"] > args.incumbent_score + 1e-8}
    report = {"best_screened_blend": best.name, "policies": {policy.name: asdict(policy) for policy in policies},
              "fixed_holdout_comparisons": metrics}
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "validation_scores.npy", aligned_scores(best, joint, pair, seed), allow_pickle=False)
    for filename, content in (("recipe.json", recipe), ("metrics.json", report)):
        (args.output / filename).write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    for name, stages in metrics.items():
        print(f"{name}: {stages['final']['overall']['score']:.8f}", flush=True)
    print(f"Best screened blend: {best.name} at {best_metrics['score']:.8f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a-cache", type=Path, default=Path("artifacts/highscore/cache"))
    parser.add_argument("--b-cache", type=Path, default=Path("artifacts/highscore-metadata/cache"))
    parser.add_argument("--anchor", type=Path, default=Path("artifacts/highscore/union-head-extended"))
    parser.add_argument("--joint-cache", type=Path, default=Path("artifacts/highscore-large-joint/cache"))
    parser.add_argument("--joint-scores", type=Path, default=Path("artifacts/highscore-large-joint/ranker/validation_scores.npy"))
    parser.add_argument("--pair-cache", type=Path, default=Path("artifacts/highscore-large-joint-pairs/cache"))
    parser.add_argument("--pair-scores", type=Path, default=Path("artifacts/highscore-large-joint-pairs/ranker/validation_scores.npy"))
    parser.add_argument("--seed-cache", type=Path)
    parser.add_argument("--seed-scores", type=Path)
    parser.add_argument("--incumbent-score", type=float, required=True, help="Score of the local incumbent ranking.")
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore/c-raw-fusion"))
    args = parser.parse_args()
    if bool(args.seed_cache) != bool(args.seed_scores) or not 0 <= args.incumbent_score <= 1:
        parser.error("Supply both optional seed paths and an incumbent score between zero and one.")
    run(args)


if __name__ == "__main__":
    main()
