"""Evaluate a matched visible-only reranker pair on the exact frozen parent."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import torch

from near_duplicate_retrieval import rank_candidates
from privileged_rank_distillation import ARMS, FEATURES, REFERENCES, SEED, FeatureBank, VisibleRanker, guarded_device, seed_matrix
from replay_v3t3 import read_song_ids, valid_id, write_csv
from tail_ceiling import DISCOUNT, IDEAL, WEIGHTS, load, summarize


DEV = np.arange(60_000, 65_000)
RESERVE = np.arange(65_000, 70_000)
VAL = np.arange(10_000)
CHOICES = (0., .0125, .025, .05, .10, .15, .20)
DEV_CUT = 2500


def panel_at(path, rows):
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(rows, data["rows"]):
            raise ValueError(f"Unaligned frozen head in {path}.")
        panel = {name: data[name] for name in data.files}
    ids, scores, lengths = (panel[key] for key in ("ids", "scores", "lengths"))
    positions = np.arange(ids.shape[1])[None] < lengths[:, None]
    if (ids.shape != scores.shape or panel["final_ids"].shape != (len(rows), 50) or np.any(lengths < 50)
            or not np.array_equal(ids >= 0, positions) or not np.array_equal(np.isfinite(scores), positions)):
        raise ValueError(f"Invalid item or score mask in {path}.")
    return panel


def restore(checkpoint, arms, device):
    result = {}
    for arm in arms:
        raw = torch.load(checkpoint / f"{arm}.pt", map_location="cpu", weights_only=True)
        if raw["arm"] != arm or raw["features"] != FEATURES:
            raise ValueError(f"Checkpoint for {arm} has a missing or privileged input.")
        model = VisibleRanker(FEATURES).to(device)
        model.load_state_dict(raw["state"])
        result[arm] = model.eval()
    return result


@torch.inference_mode()
def infer(panel, queries, bank, models, step):
    device = bank.device
    rows = panel["rows"]
    visible = seed_matrix(panel["seed_ptr"], panel["seed_idx"], np.arange(len(rows)))
    residual = {name: np.empty_like(panel["scores"], dtype=np.float32) for name in models}
    for lo in range(0, len(rows), step):
        window = slice(lo, lo + step)
        ids = bank.array(panel["ids"][window], torch.int64)
        seeds = bank.array(visible[window], torch.int64)
        scenario = bank.array(panel["scenario"][window], torch.int64)
        values, _ = bank.features(ids, seeds, bank.array(queries[rows[window]], torch.float32))
        valid = ids >= 0
        for name, model in models.items():
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                correction = model(values, scenario, valid)
            residual[name][window] = correction.float().cpu().numpy()
    if any(not np.isfinite(value).all() for value in residual.values()):
        raise ValueError("The visible-only ranker returned a nonfinite candidate correction.")
    return residual


def ranking(panel, amount, residual=None):
    if bool(amount) != (residual is not None):
        raise ValueError("A live residual requires a positive score weight.")
    ranked = np.empty_like(panel["final_ids"])
    for i, n in enumerate(panel["lengths"]):
        ids, base = panel["ids"][i, :n], panel["scores"][i, :n]
        if amount:
            spread = max(base[0] - base[49], 1e-4)
            score = base + amount * spread * residual[i, :n]
            order = np.argsort(-score, kind="stable")
            ids, base = ids[order], score[order]
        near_weight = panel["near_weights"][i]
        if near_weight:
            sparse = panel["near_ids"][i]
            available = sparse >= 0
            top = rank_candidates(ids, base, sparse[available], panel["near_scores"][i, available], [near_weight])[0]
        else:
            top = ids[:50]
        ranked[i] = top
    return ranked


def score_rows(panel, rankings):
    result = np.empty((len(rankings), 2), dtype=np.float64) if "hid_ptr" in panel else None
    for i, ranked in enumerate(rankings):
        a, b = panel["seed_ptr"][i:i+2]
        seen = panel["seed_idx"][a:b]
        if np.any(ranked < 0) or len(np.unique(ranked)) != 50 or np.isin(ranked, seen).any():
            raise ValueError(f"Invalid rank list on playlist row {panel['rows'][i]}.")
        if result is not None:
            lo, hi = panel["hid_ptr"][i:i+2]
            truth = np.unique(panel["hid_idx"][lo:hi])
            if not len(truth):
                raise ValueError("An evaluation row has no ground truth.")
            hits = np.isin(ranked, truth)
            result[i] = hits @ DISCOUNT / IDEAL[min(50, len(truth))], hits.sum() / len(truth)
    return result


def validated_parent(panel):
    computed = ranking(panel, 0.)
    if not np.array_equal(computed, panel["final_ids"]):
        raise ValueError("Frozen pre-near head and exact sparse action did not replay the parent.")
    return computed, score_rows(panel, computed)


def held_out_choice(panel, residual):
    _, base = validated_parent(panel)
    scenario = panel["scenario"]
    split = (slice(None, DEV_CUT), slice(DEV_CUT, None))

    def scores(metrics):
        return [summarize(metrics[p], scenario[p])["overall"] for p in split]

    baseline = scores(base)
    evidence = {arm: {0.: baseline} for arm in ARMS}
    for arm in ARMS:
        for amount in CHOICES[1:]:
            evidence[arm][amount] = scores(score_rows(panel, ranking(panel, amount, residual[arm])))
    best = max(((arm, amount) for arm in ARMS for amount in CHOICES),
               key=lambda v: (evidence[v[0]][v[1]][0]["score"], -v[1], v[0] == "supervised"))
    confirmed = bool(best[1] and evidence[best[0]][best[1]][1]["score"] > baseline[1]["score"])
    return best, confirmed, evidence


def paired_bootstrap(values, scenario, comparisons, draws=3000):
    random = np.random.default_rng(SEED + 10)
    keys = tuple(values)
    stack = np.stack([values[name] for name in keys])
    averages = np.zeros((len(keys), draws, 2))
    for index, weight in enumerate(WEIGHTS):
        values = stack[:, scenario == index]
        for lo in range(0, draws, 100):
            size = min(100, draws - lo)
            samples = random.integers(values.shape[1], size=(size, values.shape[1]))
            averages[:, lo:lo+size] += weight * values[:, samples].mean(2)
    score = 2 * np.prod(averages, axis=2) / averages.sum(2).clip(min=1e-12)
    return {f"{a}_minus_{b}": np.quantile(score[keys.index(a)] - score[keys.index(b)], [.025, .975]).tolist()
            for a, b in comparisons}


def compare(args, bank, models):
    started = monotonic()
    references = args.reference
    queries = load(args.root, "nn/out_v2/q_holdout.npy")
    args.output.mkdir(parents=True, exist_ok=False)
    dev = panel_at(references / "development_60000_65000.npz", DEV)
    dev_correction = infer(dev, queries, bank, models, args.batch)
    (arm, amount), confirmed, evidence = held_out_choice(dev, dev_correction)
    diagnostic_amount = amount or .05
    print(f"Selection {arm} at {amount}, confirmation {confirmed}, matched diagnostic {diagnostic_amount} | {monotonic()-started:.1f}s", flush=True)
    fixed = panel_at(references / "validation.npz", VAL)
    baseline, raw = validated_parent(fixed)
    parent = summarize(raw, fixed["scenario"])
    if abs(parent["overall"]["score"] - args.expected) > 1e-12:
        raise ValueError(f"Frozen validation mismatch, observed {parent['overall']['score']:.15f}.")
    ranks, values = {"parent": baseline}, {"parent": raw}
    delta = infer(fixed, queries, bank, models, args.batch)
    for method, correction in delta.items():
        ranks[method] = ranking(fixed, diagnostic_amount, correction)
        values[method] = score_rows(fixed, ranks[method])
    metrics = {name: summarize(value, fixed["scenario"]) for name, value in values.items()}
    other = next(name for name in ARMS if name != arm)
    tested = metrics[arm]["overall"]["score"]
    promoted = bool(confirmed and tested > max(args.expected, metrics[other]["overall"]["score"]))
    accepted = arm if promoted else "parent"
    paired = paired_bootstrap(values, fixed["scenario"], tuple((name, "parent") for name in ARMS) + (("distilled", "supervised"),))
    reserve = panel_at(references / "reserve_65000_70000.npz", RESERVE)
    _, reserve_values = validated_parent(reserve)
    reserve_vs_parent = {"parent": summarize(reserve_values, reserve["scenario"])}
    for method, correction in infer(reserve, queries, bank, models, args.batch).items():
        replays = ranking(reserve, diagnostic_amount, correction)
        reserve_vs_parent[method] = summarize(score_rows(reserve, replays), reserve["scenario"])
    np.savez_compressed(args.output / "validation_top50.npz", rows=VAL, selected=ranks[accepted], **ranks)
    report = {"source_papers": REFERENCES, "reference": str(args.reference), "selected": [arm, amount], "promoted": promoted,
              "accepted": accepted, "development_window": [60000, 62500], "confirmation_window": [62500, 65000],
              "reserve_window_diagnostic_only": [65000, 70000], "fixed_rows": [0, 10000], "frozen_confirmation": confirmed,
              "calibration": evidence, "matched_diagnostic_strength": diagnostic_amount, "validation": metrics,
              "paired_bootstrap_95_ci": paired, "reserve": reserve_vs_parent,
              "changed_rankings": {name: int(np.count_nonzero(np.any(ranks[name] != baseline, axis=1))) for name in ARMS},
              "seconds": monotonic() - started}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: stats["overall"] for name, stats in metrics.items()}), flush=True)


def export(args, bank, device):
    path = args.output / "metrics.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    if not report["promoted"]:
        raise ValueError("The visible-only correction must first qualify on fixed validation.")
    arm, amount = report["selected"]
    test = panel_at(args.reference / "test.npz", np.arange(7000))
    validated_parent(test)
    models = restore(args.checkpoint, (arm,), device)
    queries = load(args.root, "nn/out_v2/q_test.npy")
    correction = infer(test, queries, bank, models, args.batch)[arm]
    ranked = ranking(test, amount, correction)
    score_rows(test, ranked)
    unique, inverse = np.unique(ranked, return_inverse=True)
    tracks = read_song_ids(pq.ParquetFile(args.root / "proc/track_ids.parquet"), unique)
    playlists = test["playlist_ids"].tolist()
    if len(set(playlists)) != 7000 or not all(map(valid_id, playlists)) or not all(map(valid_id, tracks)):
        raise ValueError("Wrong roster or track metadata mapping in official test export.")
    checksum = write_csv(args.submission, playlists, tracks, inverse.reshape(7000, 50), ())
    report["submission_sha256"] = checksum
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Verified 350,000 predictions; SHA-256 {checksum}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected", type=float, required=True)
    parser.add_argument("--submission", type=Path)
    parser.add_argument("--batch", type=int, default=160)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--min-free-gib", type=float, default=55.)
    args = parser.parse_args()
    device = guarded_device(args.threads, args.min_free_gib)
    bank = FeatureBank(args.root, device)
    if args.submission:
        export(args, bank, device)
    else:
        compare(args, bank, restore(args.checkpoint, ARMS, device))


if __name__ == "__main__":
    main()
