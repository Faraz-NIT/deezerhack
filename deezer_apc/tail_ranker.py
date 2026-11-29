"""Learn when to promote a track across the recommendation cutoff."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


TOP = 50
DROP_START = 40
PROMOTE_END = 100
BOUNDARY_SIGNALS = (
    "cooccurrence", "playlist_knn", "title_score", "track_transitions", "pattern_neighbor_vote",
    "exact_positional_vote", "metadata_joint_neighbor_vote", "alias_neighbor_vote", "feedback_top20_cosine",
    "expanded_fm_transformer_similarity", "seed_context_recent_cosine", "seed_context_ridge_alignment",
)
EXTRA_FEATURES = ("tail_prior_rank", "tail_prior_margin", "tail_prior_group_width", "tail_prior_boundary_gap")


class TailPlan:
    def __init__(self, names, first, last):
        self.names = tuple(names)
        self.first, self.last = first, last
        self.context = tuple(name for name in BOUNDARY_SIGNALS if name in names)
        self.columns = np.asarray([self.names.index(name) for name in self.context], dtype=np.intp)
        self.feature_names = (*self.names, *EXTRA_FEATURES, *(f"tail_relative_{name}" for name in self.context))

    def features(self, ids, values, prior):
        if values.shape != (len(ids), len(self.names)) or prior.shape != ids.shape:
            raise ValueError("The candidate slate does not match the tail model's saved feature schema.")
        order = np.lexsort((ids, -prior))
        chosen = order[self.first - 1:self.last]
        if not len(chosen):
            return chosen, np.empty((0, len(self.feature_names)), dtype=np.float32)

        scores = prior[order]
        boundary = scores[min(TOP, len(order)) - 1]
        head = scores[:min(PROMOTE_END, len(order))]
        scale = max(float(head[0] - head[-1]), 1e-8)
        gap = (scores[min(TOP, len(order)) - 1] - scores[min(TOP + 1, len(order)) - 1]) / scale
        rank = np.arange(self.first, self.first + len(chosen), dtype=np.float32) / np.float32(TOP)
        margin = np.clip((prior[chosen] - boundary) / scale, -5.0, 5.0).astype(np.float32)
        widths = np.full(len(chosen), scale, dtype=np.float32)
        gaps = np.full(len(chosen), gap, dtype=np.float32)

        neighbors = order[min(DROP_START, len(order) - 1):min(TOP + 10, len(order))]
        context = values[np.ix_(neighbors, self.columns)]
        center = context.mean(axis=0)
        spread = np.maximum(np.abs(center) + context.std(axis=0), 1e-6)
        relative = np.clip((values[np.ix_(chosen, self.columns)] - center) / spread, -8.0, 8.0)
        return chosen, np.column_stack((values[chosen], rank, margin, widths, gaps, relative)).astype(np.float32,
                                                                                                      copy=False)


@dataclass(frozen=True)
class Policy:
    replacements: int
    minimum_gain: float
    scenario: str | None


def probabilities_for(ids, known_ids, probabilities):
    result = np.full(len(ids), np.nan, dtype=np.float64)
    permutation = np.argsort(known_ids)
    keys = known_ids[permutation]
    rows = np.searchsorted(keys, ids)
    present = rows < len(keys)
    present[present] = keys[rows[present]] == ids[present]
    result[present] = probabilities[permutation[rows[present]]]
    return result


def possible_moves(probabilities):
    positions = np.arange(len(probabilities))
    available = np.isfinite(probabilities)
    drop = positions[available & (positions >= DROP_START) & (positions < TOP)]
    promote = positions[available & (positions >= TOP) & (positions < PROMOTE_END)]
    # Retain original order on equal support. Prefer dropping the later slot on a tie.
    drop = drop[np.lexsort((-drop, probabilities[drop]))]
    promote = promote[np.lexsort((promote, -probabilities[promote]))]
    return tuple((int(first), int(second), float(probabilities[second] - probabilities[first]))
                 for first, second in zip(drop[:2], promote[:2]))


def promotion_order(size, moves, scenario, policy):
    order = np.arange(size)
    if policy.scenario is not None and scenario != policy.scenario:
        return order
    for original, replacement, gain in moves[:policy.replacements]:
        if gain <= policy.minimum_gain:
            break
        order[original], order[replacement] = order[replacement], order[original]
    return order


class TailSpecialist:
    def __init__(self, model, plan, policy):
        self.model, self.plan, self.policy = model, plan, policy

    def probabilities(self, ids, features, prior):
        rows, values = self.plan.features(ids, features, prior)
        if not len(rows):
            return ids[rows], np.empty(0, dtype=np.float64)
        return ids[rows], self.model.predict(values, num_threads=1)

    def reorder(self, ids, prior, candidate_ids, probabilities, scenario):
        if not self.policy.replacements:
            return ids, prior
        ordered = np.lexsort((ids, -prior))
        matching = probabilities_for(ids[ordered[:PROMOTE_END]], candidate_ids, probabilities)
        positions = promotion_order(len(ids), possible_moves(matching), scenario, self.policy)
        if np.array_equal(positions, np.arange(len(ids))):
            return ids, prior
        scores = np.empty(len(ids), dtype=np.float64)
        scores[ordered[positions]] = np.arange(len(ids), 0, -1)
        return ids, scores

    def __call__(self, anchor_ids, anchor_scores, ids, features, prior, scenario):
        candidates, probabilities = self.probabilities(ids, features, prior)
        return self.reorder(anchor_ids, anchor_scores, candidates, probabilities, scenario)


def load_predictor(spec_path, feature_names=None):
    """Load a head postprocessor and its independently callable slate-probability scorer."""
    import lightgbm as lgb

    path = Path(spec_path)
    recipe = json.loads(path.read_text(encoding="utf-8"))
    names = tuple(recipe["feature_names"])
    if feature_names is not None and tuple(feature_names) != names:
        raise ValueError("The serving slate must use the same raw columns as the tail model.")
    plan = TailPlan(names, recipe["train_first"], recipe["train_last"])
    model = lgb.Booster(model_file=str(path.parent / recipe["model"]))
    if model.feature_name() != list(plan.feature_names):
        raise ValueError("The saved tail model's columns do not match the inference recipe.")
    return TailSpecialist(model, plan, Policy(**recipe["policy"]))


def split_groups(split, start, fraction, seed):
    rng = np.random.default_rng(seed)
    scenarios = split.scenario[start:]
    development = np.concatenate([
        rng.permutation(np.flatnonzero(scenarios == scenario))[:int(np.sum(scenarios == scenario) * fraction)]
        for scenario in np.unique(scenarios)
    ])
    training = np.setdiff1d(np.arange(len(scenarios)), development)
    if not training.size or not development.size:
        raise ValueError("The appended playlists are too few for a distinct training and development split.")
    return start + training, start + np.sort(development)


def train_model(split, groups, plan, iterations, threads):
    import lightgbm as lgb

    lengths = np.diff(split.offsets)[groups]
    rows = int(np.maximum(np.minimum(lengths, plan.last) - plan.first + 1, 0).sum())
    matrix = np.empty((rows, len(plan.feature_names)), dtype=np.float32)
    targets = np.empty(rows, dtype=np.uint8)
    offset = 0
    for group in groups:
        lo, hi = split.offsets[group:group + 2]
        positions, features = plan.features(split.ids[lo:hi], split.features[lo:hi], split.reference[lo:hi])
        end = offset + len(positions)
        matrix[offset:end] = features
        targets[offset:end] = split.labels[lo:hi][positions]
        offset = end
    if offset != rows or not targets.any() or targets.all():
        raise ValueError("Invalid independently labeled candidate rows for the tail classifier.")
    print(f"Tail fit: {rows:,} candidates from {len(groups):,} playlists, {targets.sum():,} positive", flush=True)
    data = lgb.Dataset(matrix, label=targets, feature_name=list(plan.feature_names))
    params = {"objective": "binary", "learning_rate": 0.055, "num_leaves": 39,
              "min_data_in_leaf": 160, "lambda_l2": 4.0, "max_bin": 127, "feature_fraction": 0.85,
              "force_col_wise": True, "num_threads": threads, "verbosity": -1, "seed": 2026}
    return lgb.train(params, data, num_boost_round=iterations)


def row_metrics(records, policy):
    from .__main__ import scores_for, summarize

    groups = defaultdict(list)
    changed, promoted, positive_in, positive_out = 0, 0, 0, 0
    for scenario, count, truth, moves in records:
        order = promotion_order(len(truth), moves, scenario, policy)
        hits = truth[order[:TOP]]
        gains = (*scores_for(hits, int(count)), truth.sum() / count)
        groups["overall"].append(gains)
        groups[str(scenario)].append(gains)
        new = order[:TOP] >= TOP
        changes = int(new.sum())
        if changes:
            changed += 1
            promoted += changes
            positive_in += int(hits[new].sum())
            positive_out += int(truth[:TOP][new].sum())
    return {"validation": {key: summarize(values) for key, values in groups.items()}, "changes": changed,
            "promoted": promoted, "true_promoted": positive_in, "true_demoted": positive_out}


def development_records(split, groups, specialist):
    for group in groups:
        lo, hi = split.offsets[group:group + 2]
        ids, raw, prior = split.ids[lo:hi], split.features[lo:hi], split.reference[lo:hi]
        known_ids, probabilities = specialist.probabilities(ids, raw, prior)
        order = np.lexsort((ids, -prior))[:PROMOTE_END]
        moves = possible_moves(probabilities_for(ids[order], known_ids, probabilities))
        yield split.scenario[group], split.target_count[group], split.labels[lo:hi][order], moves


def select_policy(records):
    baseline = Policy(0, 0.0, None)
    policies = [baseline, *(Policy(count, gain, scenario) for scenario in (None, "title_first_10")
                            for count in (1, 2) for gain in (0.0, 0.015, 0.03, 0.05, 0.075))]
    outcomes = [(policy, row_metrics(records, policy)) for policy in policies]
    selected = max(outcomes, key=lambda pair: pair[1]["validation"]["overall"]["score"])[0]
    return selected, [{"policy": policy.__dict__, **value} for policy, value in outcomes]


def frozen_holdout(args, split, specialist):
    from .slate_fusion import Slate, fuse, joint_labels, order_by_score

    left = Slate.read(args.left, args.left / "validation_reference.npy")
    right = Slate.read(args.right, args.right / "validation_reference.npy")
    seeds = Slate.read(args.cache, args.seed_scores)
    for side in (left, right, seeds):
        if not np.array_equal(side.scenario, split.scenario) or not np.array_equal(side.target_count, split.target_count):
            raise ValueError("The C slate and the frozen anchor must use the same ordered holdout masks.")
    old = json.loads((args.anchor / "recipe.json").read_text(encoding="utf-8"))
    scores = np.load(args.anchor / "validation_scores.npy", mmap_mode="r", allow_pickle=False)
    top = np.load(args.anchor / "validation_top50.npy", mmap_mode="r", allow_pickle=False)
    offset = 0
    records, predictions = [], []
    for row, (scenario, count) in enumerate(zip(seeds.scenario, seeds.target_count, strict=True)):
        left_ids, left_labels, left_prior = left.playlist(row)
        right_ids, right_labels, right_prior = right.playlist(row)
        seed_ids, seed_labels, seed_scores = seeds.playlist(row)
        old_ids = np.union1d(left_ids[order_by_score(left_ids, left_prior, old["top"])],
                             right_ids[order_by_score(right_ids, right_prior, old["top"])])
        old_scores = scores[offset:offset + len(old_ids)]
        offset += len(old_ids)
        if not np.array_equal(old_ids[order_by_score(old_ids, old_scores, TOP)], top[row]):
            raise ValueError(f"Cannot reproduce the saved A+B ordering on playlist row {row}.")
        anchor_ids, anchor_scores = fuse(old_ids, old_scores, seed_ids, seed_scores, "boundary_score", 0.35)
        all_ids, labels, _, _ = joint_labels(left_ids, left_labels, right_ids, right_labels, row)
        all_ids, labels, _, _ = joint_labels(all_ids, labels, seed_ids, seed_labels, row)
        order = order_by_score(anchor_ids, anchor_scores, len(anchor_ids))
        anchor_ids = anchor_ids[order]
        truth = labels[np.searchsorted(all_ids, anchor_ids)]
        lo, hi = split.offsets[row:row + 2]
        known_ids, probabilities = specialist.probabilities(seed_ids, split.features[lo:hi], split.reference[lo:hi])
        moves = possible_moves(probabilities_for(anchor_ids[:PROMOTE_END], known_ids, probabilities))
        rank = promotion_order(len(anchor_ids), moves, scenario, specialist.policy)
        predictions.append(anchor_ids[rank[:TOP]])
        records.append((scenario, count, truth, moves))
    if offset != len(scores):
        raise ValueError("The stored anchor scores have unmatched candidate rows.")
    baseline = row_metrics(records, Policy(0, 0.0, None))
    if args.expected_anchor_score is not None and not np.isclose(
        baseline["validation"]["overall"]["score"], args.expected_anchor_score, atol=1e-10, rtol=0
    ):
        raise ValueError("The reconstructed holdout anchor differs from the supplied score.")
    return baseline, row_metrics(records, specialist.policy), np.stack(predictions)


def run(args):
    from .boosted_search import write_json
    from .ranker_search import CachedSplit
    from .union_head_ranker import training_boundary

    args.output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((args.cache / "meta.json").read_text(encoding="utf-8"))
    names = tuple(metadata["feature_names"])
    plan = TailPlan(names, args.train_first, args.train_last)
    training = CachedSplit.read(args.cache, "train")
    start = training_boundary(training, metadata)
    fit, dev = split_groups(training, start, args.development_fraction, args.seed)
    model = train_model(training, fit, plan, args.iterations, args.threads)
    classifier = TailSpecialist(model, plan, Policy(0, 0.0, None))
    development = list(development_records(training, dev, classifier))
    policy, results = select_policy(development)
    classifier.policy = policy
    model.save_model(str(args.output / "tail.txt"))
    recipe = {"model": "tail.txt", "feature_names": names, "train_first": args.train_first, "train_last": args.train_last,
              "policy": policy.__dict__, "development_split_seed": args.seed}
    write_json(args.output / "recipe.json", recipe)
    print(f"Frozen development-only swap policy: {policy}", flush=True)

    validation = CachedSplit.read(args.cache, "validation")
    anchor, challenge, rankings = frozen_holdout(args, validation, classifier)
    report = {"fitting_groups": len(fit), "development_groups": len(dev), "selected_policy": policy.__dict__,
              "development_trials": results, "anchor": anchor, "specialist": challenge}
    write_json(args.output / "metrics.json", report)
    np.save(args.output / "validation_top50.npy", rankings, allow_pickle=False)
    print(f"Frozen anchor: {anchor['validation']['overall']}", flush=True)
    print(f"Tail specialist: {challenge['validation']['overall']}, changed {challenge['changes']:,} playlists", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/highscore-large-seeds/cache"))
    parser.add_argument("--seed-scores", type=Path, default=Path("artifacts/highscore-large-seeds/ranker/validation_scores.npy"))
    parser.add_argument("--left", type=Path, default=Path("artifacts/highscore/cache"))
    parser.add_argument("--right", type=Path, default=Path("artifacts/highscore-metadata/cache"))
    parser.add_argument("--anchor", type=Path, default=Path("artifacts/highscore/union-head-extended"))
    parser.add_argument("--expected-anchor-score", type=float, help="Validate against a locally measured anchor score.")
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore-large-seeds/tail-specialist"))
    parser.add_argument("--train-first", type=int, default=25)
    parser.add_argument("--train-last", type=int, default=160)
    parser.add_argument("--development-fraction", type=float, default=0.15)
    parser.add_argument("--iterations", type=int, default=128)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    if (not 1 <= args.train_first <= DROP_START or args.train_last < PROMOTE_END
            or not 0 < args.development_fraction < 1 or min(args.iterations, args.threads) < 1):
        parser.error("Use a training band containing ranks 41–100, a nonempty development split, and positive counts.")
    run(args)


if __name__ == "__main__":
    main()
