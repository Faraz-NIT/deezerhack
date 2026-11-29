"""Test centered privileged-distillation logit differences on an exact frozen head."""

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import torch

from evaluate_privileged_rank_distillation import DEV, RESERVE, VAL, paired_bootstrap, panel_at, ranking, restore, score_rows, validated_parent
from privileged_rank_distillation import FEATURES, SEED, FeatureBank, VisibleRanker, fit_model, guarded_device, prepare_features, row_digest, seed_matrix, training_slates
from replay_v3t3 import read_song_ids, valid_id, write_csv
from tail_ceiling import IDEAL, WEIGHTS, load, summarize


METHODS = ("contrast", "absolute_kd", "seed_contrast")
CONTROL_ARM = "supervised_independent"
CONTROL_SEED = SEED + 52
AMOUNTS = (0., .025, .05, .10, .15, .25, .40, .60)
FIRST = slice(0, 2500)
CONFIRM = slice(2500, None)
TARGET_RMS = .20
MIN_RMS = .025
MAX_DELTA = 1.25
SOURCES = ["https://aclanthology.org/2023.acl-long.687/", "https://proceedings.mlr.press/v130/reddi21a.html"]


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fit_control(args, device):
    started = monotonic()
    original = json.loads((args.checkpoint / "training.json").read_text(encoding="utf-8"))
    initial = torch.load(args.checkpoint / "supervised.pt", map_location="cpu", weights_only=True)
    epochs = len(original["student_history"]["supervised"])
    train_batch = 160
    if original["seed"] != SEED or (original["fit_count"], original["width"], epochs) != (36_000, 160, 4):
        raise ValueError("The independent control requires the archived round 4 supervised recipe.")
    slates = training_slates(args.root, original["fit_count"], original["width"])
    with np.load(args.checkpoint / "oof_predictions.npz", allow_pickle=False) as archive:
        if (not np.array_equal(slates["rows"], archive["rows"]) or not np.array_equal(slates["ids"], archive["ids"])
                or not np.array_equal(slates["fold"], archive["fold"]) or row_digest(slates["rows"]) != initial["fit_rows_sha256"]):
            raise ValueError("The independent-seed control cannot restore the exact original training slates.")
    bank = FeatureBank(args.root, device)
    features, prior = prepare_features(bank, slates, load(args.root, "nn/out_v2/q_holdout.npy"), train_batch)
    del bank
    scenario = torch.as_tensor(slates["scenario"], device=device, dtype=torch.long)
    frequency = (torch.bincount(scenario, minlength=6) / len(scenario)).cpu().numpy()
    weights = torch.as_tensor(WEIGHTS / frequency, dtype=torch.float32, device=device)
    ideal = torch.as_tensor(IDEAL, dtype=torch.float32, device=device)
    data = (features, prior, torch.as_tensor(slates["ids"] >= 0, device=device),
            torch.as_tensor(slates["relevant"], device=device, dtype=torch.float32), scenario,
            torch.as_tensor(slates["remaining"], device=device, dtype=torch.long),
            torch.as_tensor((slates["privileged"] >= 0).any(1), device=device), weights, ideal)
    torch.manual_seed(CONTROL_SEED)
    ranker = VisibleRanker(FEATURES).to(device)
    history = fit_model(ranker, torch.arange(len(scenario), device=device), FEATURES, data, epochs, train_batch)
    state = {key: value.cpu() for key, value in ranker.state_dict().items()}
    if all(torch.equal(value, initial["state"][key]) for key, value in state.items()):
        raise ValueError("The new supervised seed did not produce an independent ranker.")
    args.control.mkdir(parents=True, exist_ok=False)
    checkpoint = args.control / f"{CONTROL_ARM}.pt"
    torch.save({"state": state, "arm": CONTROL_ARM, "features": FEATURES, "seed": CONTROL_SEED,
                "fit_rows_sha256": initial["fit_rows_sha256"]}, checkpoint)
    record = {"seed": CONTROL_SEED, "original_seed": SEED + 51, "fit_rows_sha256": initial["fit_rows_sha256"],
              "identical_training_slates": len(scenario), "training_batch": train_batch, "history": history,
              "fit_steps": epochs * int(np.ceil(len(scenario) / train_batch)),
              "old_supervised_sha256": checksum(args.checkpoint / "supervised.pt"), "replica_sha256": checksum(checkpoint),
              "seconds": monotonic() - started}
    (args.control / "training.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Matched supervised replica saved in {record['seconds']:.1f}s, {record['fit_steps']} updates", flush=True)


def panels(args, name, rows, metadata_size):
    panel = panel_at(args.reference / f"{name}.npz", rows)
    # Keep the original full input-ID space for observed seeds.
    for field in ("ids", "near_ids", "final_ids"):
        if np.any(panel[field] >= metadata_size):
            raise ValueError(f"Frozen panel {name} contains a non-metadata track in {field}.")
    return panel


@torch.inference_mode()
def centered_logits(panel, queries, bank, models, batch):
    rows = panel["rows"]
    device = bank.device
    seeds = seed_matrix(panel["seed_ptr"], panel["seed_idx"], np.arange(len(rows)))
    score = {name: np.zeros(panel["ids"].shape, dtype=np.float32) for name in models}
    eligible = np.zeros(len(rows), dtype=bool)
    for lo in range(0, len(rows), batch):
        part = slice(lo, lo+batch)
        ids = bank.array(panel["ids"][part], torch.int64)
        seed_ids = bank.array(seeds[part], torch.int64)
        current = bank.array(queries[rows[part]], torch.float32)
        valid = ids >= 0
        good_seeds = (seed_ids < len(bank.items)).all(1)
        seed_ids = seed_ids.masked_fill(seed_ids >= len(bank.items), -1)
        features, _ = bank.features(ids, seed_ids, torch.nan_to_num(current, nan=0., posinf=0., neginf=0.))
        eligible_tensor = good_seeds & current.isfinite().all(1) & features.isfinite().all((1, 2))
        features = torch.nan_to_num(features, nan=0., posinf=0., neginf=0.)
        scenario = bank.array(panel["scenario"][part], torch.int64)
        for name, model in models.items():
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                correction = model(features, scenario, valid)
            eligible_tensor &= correction.isfinite().all(1)
            score[name][part] = correction.float().cpu().numpy()
        eligible[part] = eligible_tensor.cpu().numpy()
    eligible &= (panel["scores"][:, 0] - panel["scores"][:, 49]) >= 1e-5

    supervised, distilled = score["supervised"], score["distilled"]
    detached = {"contrast": distilled - supervised, "absolute_kd": distilled,
                "seed_contrast": score[CONTROL_ARM] - supervised}
    active = (panel["ids"] >= 0) & eligible[:, None]
    for name, values in detached.items():
        restrained = np.where(active, values, 0.)
        detached[name] = np.where(active, restrained - np.median(restrained[:, :50], axis=1, keepdims=True), 0.)
    return detached, active


def normalize(centered, active, factors=None):
    if factors is None:
        support = active[FIRST]
        if not support.any():
            raise ValueError("No finite candidates in the selection slice.")
        rms = {name: float(np.sqrt(np.mean(array[FIRST][support].astype(np.float64) ** 2))) for name, array in centered.items()}
        factors = {name: TARGET_RMS / max(value, MIN_RMS) for name, value in rms.items()}
    else:
        rms = None
    delta = {name: (array * factors[name]).clip(-MAX_DELTA, MAX_DELTA) for name, array in centered.items()}
    return delta, factors, rms


def fit_strength(panel, changes):
    _, incumbent = validated_parent(panel)
    scenario = panel["scenario"]

    def summarize_slices(values):
        return [summarize(values[mask], scenario[mask])["overall"] for mask in (FIRST, CONFIRM)]

    baseline = summarize_slices(incumbent)
    landscape = {name: {0.: baseline} for name in METHODS}
    for name in METHODS:
        for amount in AMOUNTS[1:]:
            output = ranking(panel, amount, changes[name])
            landscape[name][amount] = summarize_slices(score_rows(panel, output))
    choice, amount = max(((name, s) for name in METHODS[:2] for s in AMOUNTS),
                         key=lambda values: (landscape[values[0]][values[1]][0]["score"], -values[1], values[0] == "contrast"))
    confirmed = bool(amount and landscape[choice][amount][1]["score"] > max(baseline[1]["score"],
                     landscape["seed_contrast"][amount][1]["score"]))
    return choice, amount, confirmed, landscape


def metric_replay(panel, changes, amount):
    parent, values = validated_parent(panel)
    ranks, metrics = {"parent": parent}, {"parent": values}
    for name in METHODS:
        ranks[name] = ranking(panel, amount, changes[name])
        metrics[name] = score_rows(panel, ranks[name])
    return ranks, metrics


def repeat_reserve(args, size, bank, models, queries, report):
    panel = panels(args, "reserve_65000_70000", RESERVE, size)
    proposals, active = centered_logits(panel, queries, bank, models, args.batch)
    changes, _, _ = normalize(proposals, active, report["frozen_scales"])
    _, values = metric_replay(panel, changes, report["matched_diagnostic_strength"])
    return {name: summarize(raw, panel["scenario"]) for name, raw in values.items()}


def compare(args, metadata_size, bank, models):
    started = monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    queries = load(args.root, "nn/out_v2/q_holdout.npy")
    dev = panels(args, "development_60000_65000", DEV, metadata_size)
    raw, active = centered_logits(dev, queries, bank, models, args.batch)
    updates, factors, original_rms = normalize(raw, active)
    arm, amount, confirmed, calibration = fit_strength(dev, updates)
    diagnostic = amount or .15
    print(f"Frozen plan {arm} at {amount}, confirmation {confirmed}, matched fixed amount {diagnostic}", flush=True)
    fixed = panels(args, "validation", VAL, metadata_size)
    raw, active = centered_logits(fixed, queries, bank, models, args.batch)
    adjustments, _, _ = normalize(raw, active, factors)
    ranks, values = metric_replay(fixed, adjustments, diagnostic)
    scenario = fixed["scenario"]
    metrics = {name: summarize(raw, scenario) for name, raw in values.items()}
    if abs(metrics["parent"]["overall"]["score"] - args.expected) > 1e-12:
        raise ValueError("The metadata-only frozen score did not replay.")
    tested = metrics[arm]["overall"]["score"]
    promoted = bool(confirmed and tested > max(args.expected, metrics["seed_contrast"]["overall"]["score"]))
    accepted = arm if promoted else "parent"
    bootstrap = tuple((name, "parent") for name in METHODS) + (("contrast", "absolute_kd"), ("contrast", "seed_contrast"))
    report = {"source_papers": SOURCES, "parent": args.expected, "metadata_track_count": metadata_size,
              "selected": [arm, amount], "confirmed": confirmed, "promoted": promoted, "accepted": accepted,
              "selection_rows": [60000, 62500], "confirmation_rows": [62500, 65000], "reserve_rows_diagnostic_only": [65000, 70000],
              "fixed_rows": [0, 10000], "raw_rms_on_selection": original_rms, "frozen_scales": factors,
              "matched_diagnostic_strength": diagnostic, "calibration": calibration, "validation": metrics,
              "ranked_candidate_invalid_rows": int(np.count_nonzero(~active.any(1))),
              "paired_bootstrap_95_ci": paired_bootstrap(values, scenario, bootstrap),
              "validation_changed_rankings": {arm: int(np.count_nonzero(np.any(ranks[arm] != ranks["parent"], axis=1))) for arm in METHODS},
              "seconds": monotonic() - started}
    if (args.reference / "reserve_65000_70000.npz").exists():
        report["reserve"] = repeat_reserve(args, metadata_size, bank, models, queries, report)
    np.savez_compressed(args.output / "validation_top50.npz", rows=VAL, selected=ranks[accepted], **ranks)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: result["overall"] for name, result in metrics.items()}), flush=True)


def reserve_only(args, size, bank, models):
    path = args.output / "metrics.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    if abs(report["parent"] - args.expected) > 1e-12 or size != report["metadata_track_count"]:
        raise ValueError("The diagnostic reserve must use the same frozen reference and track metadata.")
    report["reserve"] = repeat_reserve(args, size, bank, models, load(args.root, "nn/out_v2/q_holdout.npy"), report)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def export(args, size, bank, models):
    path = args.output / "metrics.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    if not report["promoted"] or abs(report["parent"] - args.expected) > 1e-12 or size != report["metadata_track_count"]:
        raise ValueError("Official export requires an accepted metadata-clean fixed improvement.")
    arm, amount = report["selected"]
    panel = panels(args, "test", np.arange(7000), size)
    validated_parent(panel)
    updates, active = centered_logits(panel, load(args.root, "nn/out_v2/q_test.npy"), bank, models, args.batch)
    changes, _, _ = normalize(updates, active, report["frozen_scales"])
    predicted = ranking(panel, amount, changes[arm])
    score_rows(panel, predicted)
    ids, inverse = np.unique(predicted, return_inverse=True)
    if ids.min() < 0 or ids.max() >= size:
        raise ValueError("The test selection contains a non-metadata track.")
    tracks = read_song_ids(pq.ParquetFile(args.root / "proc/track_ids.parquet"), ids)
    playlists = panel["playlist_ids"].tolist()
    if len(set(playlists)) != 7000 or not all(map(valid_id, tracks)) or not all(map(valid_id, playlists)):
        raise ValueError("The test roster or metadata song mapping is invalid.")
    final_sha = write_csv(args.submission, playlists, tracks, inverse.reshape(7000, 50), ())
    report["submission_sha256"] = final_sha
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Verified 350,000 metadata-eligible predictions | SHA-256 {final_sha}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--expected", type=float)
    parser.add_argument("--batch", type=int, default=160)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--min-free-gib", type=float, default=55.)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train-control", action="store_true")
    mode.add_argument("--reserve-only", action="store_true")
    mode.add_argument("--submission", type=Path)
    args = parser.parse_args()
    if not args.train_control and any(value is None for value in (args.reference, args.output, args.expected)):
        parser.error("Provide the frozen reference, comparison output and expected validation score.")
    device = guarded_device(args.threads, args.min_free_gib)
    if args.train_control:
        fit_control(args, device)
        return
    gallery = FeatureBank(args.root, device)
    size = pq.ParquetFile(args.root / "proc/track_text.parquet").metadata.num_rows
    if not 50 <= size <= len(gallery.items):
        raise ValueError("Official track metadata is out of range for the frozen item bank.")
    models = restore(args.checkpoint, ("supervised", "distilled"), device)
    models.update(restore(args.control, (CONTROL_ARM,), device))
    if args.submission:
        export(args, size, gallery, models)
    elif args.reserve_only:
        reserve_only(args, size, gallery, models)
    else:
        compare(args, size, gallery, models)


if __name__ == "__main__":
    main()
