"""Fit a CPU-only audio residual on the archived v3t3 shortlist."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from audit_v3t3 import K, M, SCENARIOS, TAG, harmonic
from replay_v3t3 import (
    CANDIDATE_COUNT,
    EXTRAS,
    FEATURE_COUNT,
    RANKER_HEAD,
    candidate_matrix,
    prediction_range,
)


FIT_START = 50_000
TUNE_START = 57_500
STOP = 60_000
COEFFICIENTS = ("mean", "best", "best_three", "last_delta", "coherence_mean", "coverage_mean")
STRENGTHS = (0.0, 0.125, 0.25, 0.5, 1.0)
DISCOUNTS = 1 / np.log2(np.arange(2, K + 2))
IDEAL = np.r_[0.0, DISCOUNTS.cumsum()]


def mmap(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_ranker(feat, threads):
    import xgboost as xgb

    blocks, names = [], []
    for block in ("X", *EXTRAS):
        suffix = "" if block == "X" else f"_{block}"
        columns = read_json(feat / f"v3{suffix}_features.json")
        values = mmap(feat / f"v3_holdout_{block}.npy")
        if values.shape != (110_000, CANDIDATE_COUNT, len(columns)) or values.dtype.kind != "f":
            raise ValueError(f"Unexpected v3 holdout feature block {block} with shape {values.shape}.")
        blocks.append(values)
        names.extend(columns)

    candidates = mmap(feat / "v3_holdout_cand.npy")
    metrics = read_json(feat / f"{TAG}_r3_metrics.json")
    if candidates.shape != (110_000, CANDIDATE_COUNT) or len(names) != FEATURE_COUNT:
        raise ValueError("The holdout candidate and feature dimensions do not match v3t3.")
    if metrics["rows"] != [M, FIT_START]:
        raise ValueError("The audio fit window overlaps the archived ranker's training rows.")

    booster = xgb.Booster(params={"device": "cpu", "nthread": threads})
    booster.load_model(feat / f"{TAG}_r3.json")
    booster.set_param({"device": "cpu", "nthread": threads})
    rounds = prediction_range(booster, names)

    def predict(start, stop, batch_size):
        scores = np.empty((stop - start, RANKER_HEAD), dtype=np.float32)
        shortlist = np.empty(scores.shape, dtype=candidates.dtype)
        for left in range(start, stop, batch_size):
            right = min(left + batch_size, stop)
            data, chosen = candidate_matrix(blocks, left, right, names, names.index("xenc2_z"))
            where = slice(left - start, right - start)
            shortlist[where] = np.take_along_axis(candidates[left:right], chosen, axis=1)
            scores[where] = booster.inplace_predict(data, iteration_range=rounds).reshape(-1, RANKER_HEAD)
        scores[shortlist < 0] = -1e9
        if not np.isfinite(scores).all():
            raise ValueError("The archived ranker produced non-finite predictions.")
        return shortlist, scores

    return predict


def load_validation(feat, replay):
    candidates = mmap(feat / f"{TAG}_val_cand.npy")
    scores = mmap(feat / f"{TAG}_val_pred.npy")
    if candidates.shape != (M, RANKER_HEAD) or scores.shape != candidates.shape:
        raise ValueError("The archive does not contain the 10,000 fixed v3t3 validation playlists.")
    order_path = replay / "v3t3_order.npz"
    if order_path.is_file():
        with np.load(order_path, allow_pickle=False) as archive:
            order = archive["validation_order"]
    else:
        order = np.argsort(-scores, axis=1)
    if order.shape != scores.shape or np.any(np.sort(order, axis=1) != np.arange(RANKER_HEAD)):
        raise ValueError("The archived validation order is not a permutation of the candidate rows.")
    if np.any(np.diff(np.take_along_axis(scores, order, axis=1), axis=1) > 0):
        raise ValueError("The archived validation order disagrees with the saved model scores.")
    return candidates, scores, order


def unit_vectors(audio, tracks):
    vectors = audio[tracks].astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    good = np.isfinite(norms[:, 0]) & (norms[:, 0] > 0)
    return vectors[good] / norms[good], good


def audio_features(audio, present, holdout, start, candidates):
    """Use visible seeds and current candidates only. Missing audio gives zero residual."""
    offsets, seed_ids, scenarios = (holdout[name] for name in ("seed_ptr", "seed_idx", "scenario"))
    features = np.zeros((*candidates.shape, len(COEFFICIENTS)), dtype=np.float32)
    seed_count = candidate_count = 0
    for i, ids in enumerate(candidates):
        row = start + i
        seeds = seed_ids[offsets[row]:offsets[row + 1]]
        if not len(seeds):
            continue
        covered_seeds = present[seeds].astype(bool)
        seed_audio, good_seeds = unit_vectors(audio, seeds[covered_seeds])
        if not len(seed_audio):
            continue
        slots = np.flatnonzero(ids >= 0)
        slots = slots[present[ids[slots]].astype(bool)]
        candidate_audio, good_candidates = unit_vectors(audio, ids[slots])
        slots = slots[good_candidates]
        if len(slots) < 2:
            continue

        similarity = candidate_audio @ seed_audio.T
        mean = similarity.mean(axis=1)
        best = similarity.max(axis=1)
        best_k = min(3, len(seed_audio))
        best_three = np.partition(similarity, -best_k, axis=1)[:, -best_k:].mean(axis=1)
        coherence = 0.0
        if len(seed_audio) > 1:
            coherence = (np.linalg.norm(seed_audio.sum(axis=0)) ** 2 - len(seed_audio))
            coherence /= len(seed_audio) * (len(seed_audio) - 1)
        last_delta = np.zeros_like(mean)
        if scenarios[row] != 5 and covered_seeds[-1] and good_seeds[-1]:
            last_delta = similarity[:, -1] - mean
        coverage = len(seed_audio) / len(seeds)
        summaries = np.column_stack((mean, best, best_three, last_delta, mean * coherence, mean * coverage))
        summaries -= summaries.mean(axis=0)
        features[i, slots] = summaries * np.sqrt(coverage)
        seed_count += 1
        candidate_count += len(slots)
    return features, {"queries_with_audio": seed_count, "candidates_with_audio": candidate_count}


def relevance(holdout, start, candidates):
    offsets, tracks = holdout["hid_ptr"], holdout["hid_idx"]
    end = start + len(candidates)
    hidden_count = np.diff(offsets[start:end + 1])
    if np.any(hidden_count <= 0):
        raise ValueError("A holdout playlist has no hidden tracks.")
    labels = np.asarray([
        np.isin(ids, tracks[offsets[row]:offsets[row + 1]])
        for row, ids in enumerate(candidates, start)
    ])
    return labels, hidden_count


def score(labels, ranks, hidden_count, scenarios):
    hits = np.take_along_axis(labels, ranks[:, :K], axis=1)
    ndcg = (hits * DISCOUNTS).sum(axis=1) / IDEAL[np.minimum(hidden_count, K)]
    recall = hits.sum(axis=1) / hidden_count
    by_scenario = {}
    total_ndcg = total_recall = 0.0
    for scenario, (name, weight) in enumerate(SCENARIOS.items()):
        rows = scenarios == scenario
        if not rows.any():
            raise ValueError(f"Score window is missing scenario {name}.")
        n, r = float(ndcg[rows].mean()), float(recall[rows].mean())
        by_scenario[name] = {"ndcg_at_50": n, "recall_at_50": r, "score": harmonic(n, r)}
        total_ndcg += n * weight / 7_000
        total_recall += r * weight / 7_000
    by_scenario["overall"] = {
        "ndcg_at_50": total_ndcg,
        "recall_at_50": total_recall,
        "score": harmonic(total_ndcg, total_recall),
    }
    return by_scenario


def fit_weights(features, scores, labels, candidates, scenarios):
    """Learn pairwise corrections with archived logits acting as a fixed offset."""
    rng = np.random.default_rng(412)
    deltas, offsets, weights = [], [], []
    by_score = np.argsort(-scores, axis=1)
    query_weights = np.bincount(scenarios, minlength=len(SCENARIOS))
    for row, ordered in enumerate(by_score):
        if not np.any(features[row]):
            continue
        ordered = ordered[candidates[row, ordered] >= 0]
        positive = ordered[:150][labels[row, ordered[:150]]][:12]
        negative = ordered[:100][~labels[row, ordered[:100]]]
        if not len(positive) or not len(negative):
            continue
        sampled = rng.choice(negative, (len(positive), 4))
        deltas.append((features[row, positive, None] - features[row, sampled]).reshape(-1, len(COEFFICIENTS)))
        offsets.append((scores[row, positive, None] - scores[row, sampled]).ravel())
        scenario = scenarios[row]
        weight = tuple(SCENARIOS.values())[scenario] / query_weights[scenario]
        weights.append(np.full(sampled.size, weight / sampled.size))
    if not deltas:
        raise ValueError("The audio fit window contains no candidate pairs with usable audio.")
    differences = np.concatenate(deltas).astype(np.float64)
    offset = np.concatenate(offsets)
    weight = np.concatenate(weights)
    weight /= weight.sum()

    def objective(coef):
        margin = offset + differences @ coef
        loss = weight @ np.logaddexp(0.0, -margin) + 0.005 * (coef @ coef)
        gradient = -(weight * expit(-margin)) @ differences + 0.01 * coef
        return loss, gradient

    fit = minimize(objective, np.zeros(len(COEFFICIENTS)), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(f"Audio residual optimizer failed: {fit.message}")
    return fit.x, {"queries": len(deltas), "pairs": len(differences), "objective": float(fit.fun)}


def rerank(scores, order, residual, strength):
    # Stable sorting keeps exact v3t3 precedence when a residual leaves scores tied.
    adjusted = np.take_along_axis(scores + strength * residual, order, axis=1)
    return np.take_along_axis(order, np.argsort(-adjusted, axis=1, kind="stable"), axis=1)


def experiment(root, fit_size, tune_size, batch_size, threads):
    feat, proc = root / "feat", root / "proc"
    audio, present = (mmap(proc / name) for name in ("audio_pca128.npy", "audio_has.npy"))
    if audio.ndim != 2 or audio.shape[1] != 128 or present.shape != (len(audio),):
        raise ValueError("The aligned audio PCA and availability matrices have unexpected shapes.")
    with np.load(proc / "holdout.npz", allow_pickle=False) as archive:
        holdout = {name: archive[name] for name in ("seed_ptr", "seed_idx", "hid_ptr", "hid_idx", "scenario")}
    predict = load_ranker(feat, threads)
    scenarios = holdout["scenario"]

    def stage(name, start, candidates):
        print(f"{name}: extracting audio for {len(candidates)} playlists", flush=True)
        labels, hidden_count = relevance(holdout, start, candidates)
        features, coverage = audio_features(audio, present, holdout, start, candidates)
        return labels, hidden_count, features, coverage

    print(f"Scoring v3t3 fit playlists [{FIT_START}, {FIT_START + fit_size})", flush=True)
    candidates, scores = predict(FIT_START, FIT_START + fit_size, batch_size)
    labels, _, features, fit_coverage = stage("Fit", FIT_START, candidates)
    coef, stats = fit_weights(features, scores, labels, candidates, scenarios[FIT_START:FIT_START + fit_size])
    del features

    print(f"Scoring v3t3 tuning playlists [{TUNE_START}, {TUNE_START + tune_size})", flush=True)
    candidates, scores = predict(TUNE_START, TUNE_START + tune_size, batch_size)
    labels, counts, features, tune_coverage = stage("Tune", TUNE_START, candidates)
    order = np.argsort(-scores, axis=1)
    residual = features @ coef.astype(np.float32)
    del features
    tuning = {}
    for strength in STRENGTHS:
        ranks = rerank(scores, order, residual, strength)
        result = score(labels, ranks, counts, scenarios[TUNE_START:TUNE_START + tune_size])
        tuning[strength] = result["overall"]["score"]
    choice = max(tuning, key=tuning.get)
    print(f"Calibration scores {tuning}; chosen strength {choice}", flush=True)

    candidates, scores, order = load_validation(feat, root / "replay")
    labels, counts, features, evaluation_coverage = stage("Fixed evaluation", 0, candidates)
    baseline = score(labels, order, counts, scenarios[:M])
    actual = baseline["overall"]
    expected = read_json(feat / f"{TAG}_r3_metrics.json")["detail"]["overall"]
    if not np.allclose([actual["ndcg_at_50"], actual["recall_at_50"], actual["score"]], expected, atol=1e-12, rtol=0):
        raise ValueError(f"Fixed validation did not reproduce the archived v3t3 score: {actual}.")
    ranks = rerank(scores, order, features @ coef.astype(np.float32), choice)
    if choice == 0.0 and not np.array_equal(ranks, order):
        raise ValueError("A zero residual changed the archived order.")
    result = score(labels, ranks, counts, scenarios[:M])
    return {
        "fit_rows": [FIT_START, FIT_START + fit_size],
        "tuning_rows": [TUNE_START, TUNE_START + tune_size],
        "evaluation_rows": [0, M],
        "coefficients": dict(zip(COEFFICIENTS, map(float, coef), strict=True)),
        "fit": stats,
        "coverage": {"fit": fit_coverage, "tuning": tune_coverage, "evaluation": evaluation_coverage},
        "tuning_scores": tuning,
        "strength": choice,
        "fixed_baseline": baseline,
        "fixed_audio_residual": result,
        "fixed_score_delta": result["overall"]["score"] - actual["score"],
        "fixed_playlists_with_changed_top_50": int(np.count_nonzero(np.any(ranks[:, :K] != order[:, :K], axis=1))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit-rows", type=int, default=2_000)
    parser.add_argument("--tune-rows", type=int, default=1_000)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if not 0 < args.fit_rows <= TUNE_START - FIT_START or not 0 < args.tune_rows <= STOP - TUNE_START:
        parser.error("Fit and tune rows must stay in the separate archived PRF-valid windows.")
    if args.batch_size < 1 or args.threads < 1:
        parser.error("Batch size and thread count must be positive.")
    with threadpool_limits(limits=1, user_api="blas"):
        report = experiment(args.root, args.fit_rows, args.tune_rows, args.batch_size, args.threads)
    temp = args.output.with_suffix(args.output.suffix + ".part")
    temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temp.replace(args.output)
    print(json.dumps({name: report[name] for name in ("fixed_score_delta", "strength")}, indent=2))


if __name__ == "__main__":
    main()
