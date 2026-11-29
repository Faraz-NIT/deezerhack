"""Compare full-catalog cohort co-occurrence with equally wide global and neural controls."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import xgboost as xgb

from cohort_track_retrieval import SOURCES
from deep_native_union import BASE_FEATURES, DEV, FIT, VAL, DeepStore
from export_interest_union import load_near
from graph_union_benchmark import TREES, FrozenHead, evaluate, find, fit, matching_slots, score_top, shared_candidates
from tail_ceiling import summarize


ARMS = ("neural_depth", *SOURCES)
BUDGET = 100
WEIGHTS = (.04, .10, .20, .35)


class CohortStore(DeepStore):
    def __init__(self, root, native, source_cache, parent):
        super().__init__(root, native)
        self.parent = parent
        self.target_count = pq.ParquetFile(root/"proc/track_text.parquet").metadata.num_rows
        with np.load(source_cache, allow_pickle=False) as saved:
            rows = saved["rows"]
            if not np.array_equal(rows, np.r_[FIT, DEV, VAL]) or tuple(saved["source_names"]) != SOURCES:
                raise ValueError("Full-catalog co-occurrence candidates do not align with the frozen folds.")
            self.proposals, self.logits, self.route = saved["candidates"], saved["scores"], saved["weights"]
            self.audit = saved["audit"].tolist()
            if int(saved["eligible_targets"]) != self.target_count or np.any(self.proposals >= self.target_count):
                raise ValueError("Co-occurrence proposals must come from the official track metadata.")
        if (self.proposals.shape != self.logits.shape or self.proposals.shape[:2] != (len(SOURCES), len(rows))
                or self.route.shape != (len(rows), 2) or np.any(~np.isfinite(self.route))
                or not np.allclose(self.route.sum(axis=1), 1.)):
            raise ValueError("Co-occurrence proposal arrays or routes are invalid.")

    def ranked(self, row, seeds):
        result = []
        for tracks, weights in super().ranked(row, seeds):
            eligible = tracks < self.target_count
            result.append((tracks[eligible], weights[eligible]))
        return result

    def additions(self, row, common, seeds):
        where = self.lookup[row]
        if where < 0:
            raise ValueError(f"Missing candidate inputs on row {row}.")
        depth, native_scores = self.deep_ids[where], self.deep_logits[where]
        valid = (depth >= 0) & (depth < self.target_count) & np.isfinite(native_scores)
        depth, native_scores = depth[valid], native_scores[valid]
        if len(depth) < 500:
            raise ValueError(f"Deep native candidate list is incomplete on row {row}.")
        block = [common, self.sources[1][0][row], seeds]
        if self.parent.visit[row, 0] >= 0:
            old, nearby, _, _, _ = self.parent.get(row)
            block.extend((old[0], nearby))
        blocked = np.concatenate(block)
        native = depth[500:][~np.isin(depth[500:], blocked)][:BUDGET]
        extras = (native, *(matching_slots(source, native, blocked) for source in self.proposals[:, where]))
        return where, depth, native_scores, extras

    def cohort_query(self, row):
        seeds = self.seeds(row)
        common, original = self.features(self.ranked(row, seeds), seeds, row)
        if original.shape[1] != BASE_FEATURES:
            raise ValueError("The common ranker feature schema changed.")
        where, depth, native, extras = self.additions(row, common, seeds)
        ids, features, arms = shared_candidates(self, row, seeds, common, original, extras)
        context = np.full((len(ids), 7), np.nan, dtype=np.float32)
        for source in range(len(SOURCES)):
            valid = self.proposals[source, where] >= 0
            candidates = self.proposals[source, where, valid]
            if len(candidates):
                seen, indices = find(ids, candidates)
                order = indices[seen]
                values = self.logits[source, where, valid]
                context[seen, 3*source:3*source+3] = np.column_stack((
                    values[order], values[order]/max(float(values[0]), 1e-8), np.log1p(order)))
        context[:, -1] = self.route[where, 0]
        panel = np.column_stack((features, self.depth_columns(ids, depth, native, len(common)), context))
        changes = [int(np.count_nonzero(~np.isin(variant, extras[0]))) for variant in extras]
        return ids, panel, seeds, arms, len(common), changes


def oracle(store, parent, rows):
    counts = np.zeros((len(rows), len(ARMS)), dtype=np.int32)
    covered = np.zeros_like(counts)
    proposals = np.zeros_like(counts)
    budgets = np.zeros(len(rows), dtype=np.int32)
    scenarios = store.masks["scenario"][rows]
    seeded = np.zeros(len(rows), dtype=bool)
    for i, row in enumerate(rows):
        seeds = store.seeds(row)
        if not len(seeds):
            continue
        seeded[i] = True
        common = np.unique(np.concatenate([ids for ids, _ in store.ranked(row, seeds)]))
        _, _, _, extras = store.additions(row, common, seeds)
        truth = store.truth(row)
        old, nearby, _, _, _ = parent.get(row)
        truth = truth[~np.isin(truth, np.r_[common, old[0], nearby, store.sources[1][0][row]])]
        budgets[i] = len(extras[0])
        counts[i] = [int(np.isin(truth, extra).sum()) for extra in extras]
        covered[i] = counts[i] > 0
        proposals[i] = [int(np.count_nonzero(~np.isin(extra, extras[0]))) for extra in extras]

    def section(at):
        expected = max(1, int(np.count_nonzero(at)))
        return {"seeded_queries": int(np.count_nonzero(at)), "budget_per_query": float(budgets[at].sum()/expected),
                "sources": {name: {"additional_hidden_hits": int(counts[at, j].sum()),
                                   "queries_with_additional_hits": int(covered[at, j].sum()),
                                   "mean_candidates_outside_neural": float(proposals[at, j].sum()/expected)}
                            for j, name in enumerate(ARMS)}}

    return {"all_seeded": section(seeded),
            "by_scenario": {str(i): section(seeded & (scenarios == i)) for i in np.unique(scenarios[seeded])}}


def score(store, model, parent, near, rows, options, *, capture=None):
    seeded = np.flatnonzero(np.diff(store.masks["seed_ptr"])[rows] > 0)
    empty = np.flatnonzero(np.diff(store.masks["seed_ptr"])[rows] == 0)
    replay = None if capture is None else {key: np.empty((len(seeded), 50), dtype=np.int32) for key in capture}
    base, results, hits, _, _ = evaluate(store, model, parent, near, rows[seeded], options, arm_names=ARMS,
                                         candidates=store.cohort_query, rankings=replay)
    neutral = []
    for i in empty:
        row = rows[i]
        final = parent.get(row)[-1]
        neutral.append(score_top(store.truth(row), final)[0])
        if capture is not None:
            for ranked in capture.values():
                ranked[i] = final
    expanded = {}
    for case, result in {"parent": base, **results}.items():
        merged = np.empty((len(rows), 2), dtype=np.float64)
        merged[seeded] = result
        merged[empty] = np.asarray(neutral, dtype=np.float64).reshape(-1, 2)
        expanded[case] = merged
        if capture is not None:
            capture[case][seeded] = replay[case]
    return expanded, hits


def key(case):
    if case == "parent":
        return case
    arm, trees, weight = case
    return f"{ARMS[arm]}_{trees}_{weight:.2f}"


def run(args):
    start = monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    parent = FrozenHead(args.parent_head)
    store = CohortStore(args.root, args.native, args.sources, parent)
    half = len(DEV)//2
    coverage = {"selection": oracle(store, parent, DEV[:half]),
                "confirmation": oracle(store, parent, DEV[half:]), "validation": oracle(store, parent, VAL)}
    (args.output/"candidate_oracle.json").write_text(json.dumps({"index_audit": store.audit, **coverage}, indent=2)+"\n",
                                                    encoding="utf-8")
    print(json.dumps({panel: data["all_seeded"] for panel, data in coverage.items()}), flush=True)
    if args.oracle_only:
        return
    path = args.output/"cohort_ranker.ubj"
    if args.reuse and path.is_file():
        model = xgb.Booster(model_file=str(path), params={"device": "cpu", "nthread": args.threads})
    else:
        model = fit(store, args, candidates=store.cohort_query, filename=path.name)
    near = load_near(args.root)
    options = tuple((arm, trees, weight) for arm in range(len(ARMS)) for trees in TREES for weight in WEIGHTS)
    development_scored, _ = score(store, model, parent, near, DEV, options)
    scenario = store.masks["scenario"][DEV]
    dev = {key(case): {"selection": summarize(data[:half], scenario[:half])["overall"],
                       "confirmation": summarize(data[half:], scenario[half:])["overall"]}
           for case, data in development_scored.items()}
    frozen = tuple(max((case for case in options if case[0] == arm),
                       key=lambda case: (dev[key(case)]["selection"]["score"], -case[2], -case[1])) for arm in range(len(ARMS)))
    selected = frozen[-1]
    matched = tuple((arm, *selected[1:]) for arm in range(len(ARMS)-1))
    contenders = tuple(dict.fromkeys((*frozen, *matched)))
    ranks = {case: np.empty((len(VAL), 50), dtype=np.int32) for case in ("parent", *contenders)}
    validation, hits = score(store, model, parent, near, VAL, contenders, capture=ranks)
    scenario = store.masks["scenario"][VAL]
    fixed = {key(case): summarize(data, scenario) for case, data in validation.items()}
    if abs(fixed["parent"]["overall"]["score"] - args.reference) > 1e-10:
        raise ValueError("Frozen parent score does not replay on the fixed validation panel.")
    opponents = ("parent", *matched, *frozen[:-1])
    qualified = all(dev[key(selected)][panel]["score"] > max(dev[key(other)][panel]["score"] for other in opponents)
                    for panel in ("selection", "confirmation"))
    promoted = bool(qualified and fixed[key(selected)]["overall"]["score"] > max(
        fixed[key(other)]["overall"]["score"] for other in opponents))
    for labels in ranks.values():
        if (np.any((labels < 0) | (labels >= store.target_count)) or np.any(np.diff(np.sort(labels, axis=1), axis=1) == 0)
                or any(np.isin(ranked, store.seeds(row)).any() for row, ranked in zip(VAL, labels, strict=True))):
            raise ValueError("A ranked validation row has duplicate, unavailable, or visible tracks.")
    np.savez_compressed(args.output/"validation_top50.npz", rows=VAL, parent=ranks["parent"],
                        names=np.asarray([key(case) for case in contenders]), predictions=np.stack([ranks[case] for case in contenders]))
    result = {"index_audit": store.audit, "fit_rows": [50_000, 60_000], "selection_rows": [70_000, 75_000],
              "confirmation_rows": [75_000, 80_000], "validation_rows": [0, 10_000], "candidate_oracle": coverage,
              "development": dev, "validation": fixed, "extra_hits_at_50": {key(case): hit for case, hit in hits.items()},
              "selected": key(selected), "matched_controls": [key(case) for case in matched],
              "independent_choices": [key(case) for case in frozen], "promoted": promoted, "seconds": monotonic()-start}
    (args.output/"metrics.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"validation": {name: data["overall"] for name, data in fixed.items()}, "promoted": promoted}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home()/"dz")
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--parent-head", type=Path, nargs="+", required=True)
    parser.add_argument("--reference", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--oracle-only", action="store_true")
    parser.add_argument("--reuse", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
