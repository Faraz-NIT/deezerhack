"""Evaluate adjacent-track graph propagation and a frozen checkpoint blend."""

import argparse
import ctypes
import json
from pathlib import Path
from time import monotonic

import numpy as np

from tail_ceiling import DISCOUNT, IDEAL, SCENARIOS, load, summarize


STRENGTHS = (0.0, 0.06, 0.12, 0.20, 0.32)
GRAPH_MIXES = (0.0, 0.32, 0.62)
HEAD = 150
BASE_SCORE = 0.22492408842021955
DEV = np.arange(70_000, 80_000)
VAL = np.arange(10_000)


def retrieve(root, library, rows, masks, threads):
    ptr = np.ascontiguousarray(load(root, "proc/train_indptr.npy"), dtype=np.int64)
    tracks = np.ascontiguousarray(load(root, "proc/train_indices.npy"), dtype=np.int32)
    count = len(load(root, "proc/track_artist.npy"))
    held = masks["pl"]
    keep = np.ones(len(ptr) - 1, dtype=np.uint8)
    if (np.any(held < 0) or np.any(held >= len(keep)) or np.any(tracks < 0) or np.any(tracks >= count)
            or ptr[0] != 0 or ptr[-1] != len(tracks) or np.any(np.diff(ptr) < 0) or len(tracks) > np.iinfo(np.int32).max):
        raise ValueError("Training playlists are inconsistent with the canonical mappings.")
    keep[held] = 0
    if int(keep.sum()) != len(keep) - len(held):
        raise ValueError("Held-out playlist IDs must be unique.")
    start, end = masks["seed_ptr"][rows], masks["seed_ptr"][rows + 1]
    seeds = np.concatenate([masks["seed_idx"][a:b] for a, b in zip(start, end, strict=True)]).astype(np.int32)
    if np.any(seeds < 0) or np.any(seeds >= count) or np.any(start > end):
        raise ValueError("Malformed visible tracks.")
    seed_ptr = np.r_[0, np.cumsum(end - start)].astype(np.int64)
    scenario = masks["scenario"][rows].astype(np.uint8)
    ids = np.full((len(GRAPH_MIXES), len(rows), HEAD), -1, dtype=np.int32)
    scores = np.zeros(ids.shape, dtype=np.float32)

    function = ctypes.CDLL(str(library.resolve())).higher_order_retrieve
    nd = lambda dtype: np.ctypeslib.ndpointer(dtype, flags="C_CONTIGUOUS")
    function.argtypes = [ctypes.c_int] * 5 + [nd(t) for t in (
        np.int64, np.int32, np.uint8, np.int64, np.int32, np.uint8, np.int32, np.float32)]
    function.restype = None
    print(f"Building graph while excluding all {len(held):,} archived holdout playlists", flush=True)
    function(count, len(keep), len(rows), HEAD, threads, ptr, tracks, keep, seed_ptr, seeds, scenario, ids, scores)
    return ids, scores


def pair(source_ids, source_scores, prior_ids, prior_scores):
    ids, positions = np.unique(np.r_[prior_ids, source_ids], return_inverse=True)
    first, second = np.split(positions, [len(prior_ids)])
    left, right = np.zeros(len(ids), dtype=np.float64), np.zeros(len(ids), dtype=np.float64)
    span = prior_scores[0] - prior_scores[-1]
    left[first] = (prior_scores - prior_scores[-1]) / max(span, 1e-6)
    right[second] = (source_scores / max(source_scores[0], 1e-9)) ** .72
    priority = np.full(len(ids), len(prior_ids) + len(source_ids), dtype=np.int32)
    priority[second] = len(prior_ids) + np.arange(len(source_ids))
    priority[first] = np.arange(len(prior_ids))
    return ids, left, right, priority


def target_metrics(ranks, truth):
    match = np.isin(ranks, truth)
    return DISCOUNT @ match / IDEAL[min(50, len(truth))], match.sum() / len(truth)


def benchmark(rows, masks, raw, latent, refs, sources, *, oracle=False):
    ids, scores = sources
    ref_ids, ref_scores = refs
    values = np.empty((len(rows), len(GRAPH_MIXES), len(STRENGTHS), 2), dtype=np.float64)
    rankings = np.empty((len(rows), len(GRAPH_MIXES), len(STRENGTHS), 50), dtype=np.int32)
    oracle_data = np.empty((len(rows), 2, len(GRAPH_MIXES) + 1, 2), dtype=np.float64) if oracle else None
    for slot, row in enumerate(rows):
        seed = masks["seed_idx"][masks["seed_ptr"][row]:masks["seed_ptr"][row + 1]]
        truth = masks["hid_idx"][masks["hid_ptr"][row]:masks["hid_ptr"][row + 1]]
        selected = np.argsort(-np.where(ref_ids[slot] >= 0, ref_scores[slot], -np.inf))[:HEAD]
        prior = ref_ids[slot, selected]
        prior_scores = ref_scores[slot, selected]
        valid = (prior >= 0) & np.isfinite(prior_scores)
        prior, prior_scores = prior[valid], prior_scores[valid]
        if len(prior) < 50 or not len(truth) or np.isin(prior[:50], seed).any():
            raise ValueError(f"Reference for query {row} cannot be scored.")
        original = target_metrics(prior[:50], truth)
        values[slot] = original
        rankings[slot] = prior[:50]
        if oracle:
            v3 = np.isin(truth, raw[row])
            extended = v3 | np.isin(truth, latent[row])
            for baseline, hits in enumerate((v3, extended)):
                capped = min(50, hits.sum())
                oracle_data[slot, baseline, 0] = (IDEAL[capped] / IDEAL[min(50, len(truth))], capped / len(truth))
        for variant in range(len(GRAPH_MIXES)):
            available = ids[variant, slot] >= 0
            source_ids, source_scores = ids[variant, slot, available], scores[variant, slot, available]
            if np.isin(source_ids, seed).any():
                raise ValueError(f"Graph returned visible tracks for query {row}.")
            if oracle:
                found = np.isin(truth, source_ids)
                for baseline, hits in enumerate((v3, extended)):
                    capped = min(50, (hits | found).sum())
                    oracle_data[slot, baseline, variant + 1] = (IDEAL[capped] / IDEAL[min(50, len(truth))], capped / len(truth))
            if len(source_ids):
                candidate, left, right, priority = pair(source_ids, source_scores, prior, prior_scores)
                for weight, strength in enumerate(STRENGTHS[1:], 1):
                    rank = candidate[np.lexsort((candidate, priority, -((1 - strength) * left + strength * right)))[:50]]
                    rankings[slot, variant, weight] = rank
                    values[slot, variant, weight] = target_metrics(rank, truth)
    return values, rankings, oracle_data


def policy(values, scenarios):
    recipe = {}
    for scenario, name in enumerate(SCENARIOS):
        keep = scenarios == scenario
        selection = keep & (np.arange(len(keep)) < len(keep) // 2)
        confirmation = keep & ~selection
        selection_metrics = values[selection].mean(axis=0)
        selection_score = 2 * selection_metrics.prod(axis=-1) / np.maximum(selection_metrics.sum(axis=-1), 1e-10)
        winner = np.unravel_index(selection_score.argmax(), selection_score.shape)
        confirm = values[confirmation].mean(axis=0)
        confirm_score = 2 * confirm.prod(axis=-1) / np.maximum(confirm.sum(axis=-1), 1e-10)
        if confirm_score[winner] <= confirm_score[0, 0]:
            winner = (0, 0)
        variant, weight = map(int, winner)
        recipe[name] = {"variant": variant, "weight": weight, "propagation_mix": GRAPH_MIXES[variant],
                        "blend": STRENGTHS[weight], "confirmation_gain": float(confirm_score[winner] - confirm_score[0, 0])}
    return recipe


def run(args):
    begin = monotonic()
    with load(args.root, "proc/holdout.npz") as archive:
        masks = {name: archive[name] for name in ("pl", "seed_ptr", "seed_idx", "hid_ptr", "hid_idx", "scenario")}
    rows = np.r_[DEV, VAL]
    ids, scores = retrieve(args.root, args.library, rows, masks, args.threads)
    print(f"Retrieved {len(rows):,} queries in {monotonic()-begin:.1f}s", flush=True)
    if args.candidates:
        np.savez_compressed(args.candidates, candidates=ids, graph_scores=scores, rows=rows,
                            propagation_mixes=np.asarray(GRAPH_MIXES))
    if args.retrieve_only:
        return
    raw = load(args.root, "feat/v3_holdout_cand.npy")
    latent = load(args.root, "nn/out_v2/holdout_ix.npy")
    oof = load(args.root, "xenc/v3_x3a_f3of5_s0_oof.npy")
    if raw.shape != (110_000, 600) or oof.shape != (20_000, 600) or len(latent) != len(raw):
        raise ValueError("The graph cannot be aligned to the fixed evaluation and calibration folds.")
    dev_refs = (raw[DEV], oof[DEV - 70_000])
    dev_values, _, _ = benchmark(DEV, masks, raw, latent, dev_refs, (ids[:, :len(DEV)], scores[:, :len(DEV)]))
    recipe = policy(dev_values, masks["scenario"][DEV])
    print(f"Frozen policy after {monotonic()-begin:.1f}s: {recipe}", flush=True)
    path = "experiment_parallel/residual-xenc3/validation_"
    val_refs = (load(args.root, path + "ids.npy"), load(args.root, path + "scores.npy"))
    values, ranks, upper = benchmark(VAL, masks, raw, latent, val_refs, (ids[:, len(DEV):], scores[:, len(DEV):]), oracle=True)
    scenarios = masks["scenario"][VAL]
    result, rankings = values[:, 0, 0].copy(), ranks[:, 0, 0].copy()
    baseline = summarize(result, scenarios)
    if abs(baseline["overall"]["score"] - BASE_SCORE) > 1e-10:
        raise ValueError(f"Frozen checkpoint failed to replay ({baseline['overall']['score']}).")
    for scenario, name in enumerate(SCENARIOS):
        keep = scenarios == scenario
        variant, weight = recipe[name]["variant"], recipe[name]["weight"]
        result[keep] = values[keep, variant, weight]
        rankings[keep] = ranks[keep, variant, weight]
    variants = ["baseline", *(f"graph_{mix:.2f}" for mix in GRAPH_MIXES)]
    report = {"baseline": baseline, "selected": summarize(result, scenarios), "policy": recipe,
              "validation_oracle": {source: {variant: summarize(upper[:, idx, i], scenarios)
                                             for i, variant in enumerate(variants)}
                                    for idx, source in enumerate(("v3", "v3+neural500"))},
              "dev_rows": [int(DEV[0]), int(DEV[-1]) + 1], "validation_rows": [0, len(VAL)], "seconds": monotonic()-begin}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.rankings:
        np.save(args.rankings, rankings, allow_pickle=False)
    print(json.dumps({name: report[name]["overall"] for name in ("baseline", "selected")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--rankings", type=Path)
    parser.add_argument("--retrieve-only", action="store_true")
    parser.add_argument("--threads", type=int, default=3, choices=(1, 2, 3))
    args = parser.parse_args()
    if args.retrieve_only and not args.candidates:
        parser.error("Candidate-only runs need --candidates.")
    if not args.retrieve_only and not args.output:
        parser.error("Scored runs need --output.")
    run(args)


if __name__ == "__main__":
    main()
