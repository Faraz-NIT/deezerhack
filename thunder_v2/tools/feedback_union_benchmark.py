"""Test dense pseudo-relevance feedback at matched budget on a frozen parent ranker."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import xgboost as xgb

from deep_native_union import BASE_FEATURES, DEV, FIT, VAL, DeepStore
from export_interest_union import load_near
from graph_union_benchmark import PARENT, TREES, WEIGHTS, FrozenHead, evaluate, find, fit, matching_slots, shared_candidates
from tail_ceiling import summarize


ARMS = ("neural_depth", "dense_feedback")
BUDGET = 100


class FeedbackStore(DeepStore):
    def __init__(self, root, native, cache):
        super().__init__(root, native)
        with np.load(cache, allow_pickle=False) as a:
            rows = a["rows"]
            if not np.array_equal(rows, np.r_[FIT, DEV, VAL]):
                raise ValueError("Dense-feedback candidates have different fit or evaluation rows.")
            self.control, self.feedback, self.adjusted = a["deep"], a["feedback"], a["queries"]
            self.strengths = a["strengths"].tolist()
        if (self.control.shape != (len(rows), BUDGET) or self.feedback.shape != self.control.shape
                or self.adjusted.shape != (len(rows), self.towers[0][0].shape[1])):
            raise ValueError("Dense-feedback candidate or query shapes are invalid.")

    def feedback_query(self, row):
        position = self.lookup[row]
        if position < 0:
            raise ValueError(f"No held-out feedback candidate on row {row}.")
        seeds = self.seeds(row)
        common, original = self.features(self.ranked(row, seeds), seeds, row)
        if original.shape[1] != BASE_FEATURES:
            raise ValueError("The archived shared ranker feature schema changed.")
        depth, scores = self.deep_ids[position], self.deep_logits[position]
        known = (depth >= 0) & np.isfinite(scores)
        depth, scores = depth[known], scores[known]
        if len(depth) < 500:
            raise ValueError(f"The frozen native catalog returned a short slate on row {row}.")
        blocked = np.r_[common, self.sources[1][0][row], seeds]
        control = self.control[position]
        native = control[(control >= 0) & ~np.isin(control, blocked)]
        feedback = matching_slots(self.feedback[position], native, blocked)
        ids, features, arms = shared_candidates(self, row, seeds, common, original, (native, feedback))
        queries, item, _ = self.towers[0]
        shift = self.adjusted[position] - queries[row]
        correction = item[ids].astype(np.float32) @ shift
        corrected = features[:, 32] + correction
        rank = np.argsort(np.argsort(-corrected, kind="stable"), kind="stable")
        tracker = np.full((len(ids), 8), np.nan, dtype=np.float32)
        tracker[:, 0] = corrected
        tracker[:, 1] = correction
        tracker[:, 2] = (corrected-corrected.mean())/max(corrected.std(), 1e-6)
        tracker[:, 3] = np.log1p(rank)
        tracker[:, 4] = np.linalg.norm(shift) / max(np.linalg.norm(queries[row]), 1e-6)
        tracker[:, 7] = np.isin(ids, feedback) & ~np.isin(ids, native)
        if len(feedback):
            member, matched = find(ids, feedback)
            tracker[member, 5] = np.log1p(matched[member])
            tracker[member, 6] = 1 / np.sqrt(matched[member]+1)
        features = np.column_stack((features, self.depth_columns(ids, depth, scores, len(common)), tracker))
        return ids, features, seeds, arms, len(common), (0, int(np.count_nonzero(~np.isin(feedback, native))))


def key(option):
    arm, trees, weight = option
    return f"{ARMS[arm]}_{trees}_{weight:.2f}"


def run(args):
    start = monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    store = FeedbackStore(args.root, args.native, args.feedback)
    path = args.output / "feedback_ranker.ubj"
    if args.reuse and path.is_file():
        model = xgb.Booster(model_file=str(path), params={"device": "cpu", "nthread": args.threads})
    else:
        model = fit(store, args, candidates=store.feedback_query, filename=path.name)
    if args.fit_only:
        return
    controls = FrozenHead(args.parent_head)
    near = load_near(args.root)
    options = tuple((arm, trees, weight) for arm in range(len(ARMS)) for trees in TREES for weight in WEIGHTS)
    base, metrics, _, _, _ = evaluate(store, model, controls, near, DEV, options, arm_names=ARMS, candidates=store.feedback_query)
    sc = store.masks["scenario"][DEV]
    half = len(DEV)//2
    values = {key(case): {"tune": summarize(result[:half], sc[:half])["overall"],
                          "confirmation": summarize(result[half:], sc[half:])["overall"]} for case, result in metrics.items()}
    values["parent"] = {"tune": summarize(base[:half], sc[:half])["overall"],
                        "confirmation": summarize(base[half:], sc[half:])["overall"]}
    frozen = tuple(max((case for case in options if case[0] == arm),
                       key=lambda case: (values[key(case)]["tune"]["score"], -case[2], -case[1])) for arm in range(len(ARMS)))
    selected = frozen[1]
    matched = (0, *selected[1:])
    qualifies = values[key(selected)]["confirmation"]["score"] > max(values["parent"]["confirmation"]["score"],
                                                                      values[key(matched)]["confirmation"]["score"])
    print(f"Independently chose {key(selected)} and {key(frozen[0])}; confirmed feedback gain {qualifies}", flush=True)
    contenders = tuple(dict.fromkeys((*frozen, matched)))
    rankings = {choice: np.empty((len(VAL), 50), dtype=np.int32) for choice in ("parent", *contenders)}
    base, validation, hits, coverage, budget = evaluate(store, model, controls, near, VAL, contenders,
                                                        arm_names=ARMS, candidates=store.feedback_query, rankings=rankings)
    sc = store.masks["scenario"][VAL]
    parent = summarize(base, sc)
    if abs(parent["overall"]["score"] - args.reference) > 1e-10:
        raise ValueError("Parent validation no longer reproduces the frozen reference.")
    fixed = {key(case): {"metrics": summarize(result, sc), "extra_hidden_hits@50": hits[case]} for case, result in validation.items()}
    score = fixed[key(selected)]["metrics"]["overall"]["score"]
    promotion = bool(qualifies and score > max(args.reference, fixed[key(matched)]["metrics"]["overall"]["score"]))
    report = {"parent": parent, "development": values, "validation_arms": fixed, "feedback_scores": coverage,
              "strengths": store.strengths, "selected": key(selected), "matched_control": key(matched), "promoted": promotion,
              "fit_rows": [50_000, 60_000], "selection_rows": [70_000, 75_000], "confirmation_rows": [75_000, 80_000],
              "validation_rows": [0, 10_000], "extra_candidate_budget": budget, "seconds": monotonic()-start}
    if any(np.any(ids < 0) or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0) for ids in rankings.values()):
        raise ValueError("Validation rankings include padding or duplicate tracks in the displayed top 50.")
    np.savez_compressed(args.output / "validation_top50.npz", rows=VAL, parent=rankings["parent"],
                        names=np.asarray([key(case) for case in contenders]),
                        predictions=np.stack([rankings[case] for case in contenders]))
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"parent": parent["overall"], "validation": {name: item["metrics"]["overall"] for name, item in fixed.items()},
                      "promoted": promotion}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home()/"dz")
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--feedback", type=Path, required=True)
    parser.add_argument("--parent-head", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--reference", type=float, default=PARENT)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--fit-only", action="store_true")
    args = parser.parse_args()
    if not args.fit_only and not args.parent_head:
        parser.error("Use frozen parent candidate heads for evaluation.")
    run(args)


if __name__ == "__main__":
    main()
