"""Check whether scenario-specific audio gains replicate on the v3t3/xenc3 blend."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from audio_residual import (
    COEFFICIENTS, DISCOUNTS, IDEAL, STRENGTHS, audio_features, fit_weights, load_ranker, mmap, relevance, rerank,
)
from screen_v3t3_sources import (
    DEV_START,
    DEV_STOP,
    HEAD,
    K,
    M,
    SCENARIOS,
    Source,
    base_validation,
    pair_head,
    summarize,
    xenc3_source,
)


FIT_END = 52_000
SELECTION_END = 56_000
BLEND_WEIGHT = 0.80
ARCHIVED_BLEND_SCORE = 0.22491347


def make_anchor(base, xenc, masks, start):
    count = len(base.candidates)
    candidates = np.full((count, HEAD * 2), -1, dtype=np.int32)
    scores = np.full(candidates.shape, -1e9, dtype=np.float64)
    for row in range(count):
        base_ids, base_scores = base.ordered(row)
        xenc_ids, xenc_scores = xenc.ordered(row)
        left, right = masks["seed_ptr"][start + row:start + row + 2]
        seeds = masks["seed_idx"][left:right]
        keep = ~np.isin(xenc_ids, seeds)
        ids, base_head, xenc_head, priority = pair_head((base_ids, base_scores),
                                                         (xenc_ids[keep], xenc_scores[keep]))
        logits = (1 - BLEND_WEIGHT) * base_head + BLEND_WEIGHT * xenc_head
        order = np.lexsort((ids, priority, -logits))
        candidates[row, :len(ids)] = ids[order]
        scores[row, :len(ids)] = logits[order]
    return candidates, scores


def outcomes(labels, lengths, ranks):
    hits = np.take_along_axis(labels, ranks[:, :K], axis=1)
    return np.column_stack((hits @ DISCOUNTS / IDEAL[np.minimum(lengths, K)], hits.sum(axis=1) / lengths))


def paired_delta(base, revised):
    """Use the paired delta-method standard error for the harmonic mean."""
    averages = np.stack((base.mean(axis=0), revised.mean(axis=0)))
    harmonic = 2 * averages.prod(axis=1) / averages.sum(axis=1)
    gradient = 2 * (averages[:, ::-1] / averages.sum(axis=1, keepdims=True)) ** 2
    influence = revised @ gradient[1] - base @ gradient[0]
    return float(harmonic[1] - harmonic[0]), float(influence.std(ddof=1) / np.sqrt(len(influence)))


def run(root, threads):
    proc = root / "proc"
    audio, present = (mmap(proc / name) for name in ("audio_pca128.npy", "audio_has.npy"))
    with np.load(proc / "holdout.npz", allow_pickle=False) as archive:
        masks = {name: archive[name] for name in ("scenario", "hid_idx", "hid_ptr", "seed_idx", "seed_ptr")}
    dev_xenc, val_xenc, xenc_setup = xenc3_source(root)
    if not xenc_setup["complete"]:
        raise ValueError("Expected all five original xenc3 validation score folds.")
    print("Scoring independent v3t3 development playlists", flush=True)
    predict = load_ranker(root / "feat", threads)
    dev_cand, dev_scores = predict(DEV_START, DEV_STOP, 48)
    dev_ids, dev_logits = make_anchor(Source(dev_cand, dev_scores), dev_xenc, masks, DEV_START)
    dev_scenarios = masks["scenario"][DEV_START:DEV_STOP]
    labels, lengths = relevance(masks, DEV_START, dev_ids)
    features, coverage = audio_features(audio, present, masks, DEV_START, dev_ids)
    fit = slice(0, FIT_END - DEV_START)
    coef, stats = fit_weights(features[fit], dev_logits[fit], labels[fit], dev_ids[fit], dev_scenarios[fit])
    dev_residual = features @ coef.astype(np.float32)
    del features
    order = np.broadcast_to(np.arange(dev_ids.shape[1]), dev_ids.shape)
    results = {s: outcomes(labels, lengths, rerank(dev_logits, order, dev_residual, s)) for s in STRENGTHS}
    policy, calibration = {}, {}
    dev_rows = np.arange(DEV_START, DEV_STOP)
    for index, name in enumerate(SCENARIOS):
        select = (dev_rows >= FIT_END) & (dev_rows < SELECTION_END) & (dev_scenarios == index)
        confirm = (dev_rows >= SELECTION_END) & (dev_scenarios == index)
        trials = {s: paired_delta(results[0.0][select], values[select])[0] for s, values in results.items()}
        proposed = max(trials, key=trials.get)
        delta, se = paired_delta(results[0.0][confirm], results[proposed][confirm])
        retained = proposed if proposed and delta > 1.645 * se else 0.0
        policy[name] = retained
        calibration[name] = {
            "selection_count": int(select.sum()), "selection_deltas": trials,
            "proposed_strength": proposed, "confirmation_count": int(confirm.sum()),
            "confirmation_delta": delta, "confirmation_standard_error": se,
            "confirmed_strength": retained,
        }
    print(f"Independently confirmed gates: {policy}", flush=True)

    val_ids, val_logits = make_anchor(base_validation(root), val_xenc, masks, 0)
    val_labels, val_lengths = relevance(masks, 0, val_ids)
    val_scenarios = masks["scenario"][:M]
    val_order = np.broadcast_to(np.arange(val_ids.shape[1]), val_ids.shape)
    baseline = summarize(outcomes(val_labels, val_lengths, val_order), val_scenarios)
    if abs(baseline["overall"]["score"] - ARCHIVED_BLEND_SCORE) > 1e-8:
        raise ValueError(f"80/20 benchmark mismatch: {baseline['overall']['score']}.")
    if any(policy.values()):
        val_features, _ = audio_features(audio, present, masks, 0, val_ids)
        strength = np.array(list(policy.values()))[val_scenarios, None]
        adjusted = rerank(val_logits, val_order, val_features @ coef.astype(np.float32), strength)
        result = summarize(outcomes(val_labels, val_lengths, adjusted), val_scenarios)
    else:
        result = baseline
    return {
        "xenc3_blend_weight": BLEND_WEIGHT,
        "fit_window": [DEV_START, FIT_END],
        "selection_window": [FIT_END, SELECTION_END],
        "confirmation_window": [SELECTION_END, DEV_STOP],
        "fit": stats, "audio_coverage": coverage,
        "coefficients": dict(zip(COEFFICIENTS, map(float, coef), strict=True)),
        "calibration": calibration, "policy": policy,
        "fixed_validation_baseline": baseline,
        "fixed_validation_gated": result,
        "fixed_validation_delta": result["overall"]["score"] - baseline["overall"]["score"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        report = run(args.root, args.threads)
    temporary = args.output.with_suffix(args.output.suffix + ".part")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({"fixed_score": report["fixed_validation_gated"]["overall"]["score"],
                      "delta": report["fixed_validation_delta"]}), flush=True)


if __name__ == "__main__":
    main()
