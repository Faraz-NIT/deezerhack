"""Evaluate matched sparse autoencoders against a frozen Deezer Top 50 ensemble."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq

from evaluate_xmodal_audio_retrieval import equal_width, stable_unique
from near_duplicate_retrieval import rank_candidates
from replay_v3t3 import read_song_ids, valid_id, write_csv
from tail_ceiling import DISCOUNT, IDEAL, SCENARIOS, WEIGHTS as SCENARIO_WEIGHTS, load, score, summarize
from train_sparse_autoencoders import ARMS, PANELS, SOURCE, WIDTH


WEIGHTS = (0.015, .035, .07, .12, .20)
BASELINE = ("frozen", "head", 0.)
OPTIONS = (BASELINE, *((arm, mode, weight) for arm in ARMS for mode in ("head", "union") for weight in WEIGHTS))


def read_panel(path, rows):
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(rows, data["rows"]):
            raise ValueError(f"Frozen playlist order changed in {path}.")
        panel = {name: data[name] for name in data.files}
    if (panel["ids"].shape != panel["scores"].shape or panel["final_ids"].shape != (len(rows), 50)
            or np.any(panel["lengths"] < 50) or np.any(panel["lengths"] > panel["ids"].shape[1])):
        raise ValueError(f"Frozen playlist head layout is invalid in {path}.")
    return panel


def read_arm(path, panel):
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data["rows"], panel["rows"]) or not np.array_equal(data["anchor_ids"], panel["ids"]):
            raise ValueError(f"Sparse model cached a different incumbent head in {path}.")
        ids, scores, head_scores = (data[key] for key in ("ids", "scores", "anchor_scores"))
    if ids.shape != (len(panel["rows"]), WIDTH) or scores.shape != ids.shape or head_scores.shape != panel["ids"].shape:
        raise ValueError(f"Unexpected sparse proposal shape in {path}.")
    if not np.array_equal(ids >= 0, np.isfinite(scores)):
        raise ValueError(f"Sparse model score and track ID masks differ in {path}.")
    return ids, scores, head_scores


def corrections(arm, row, head, length):
    ids, values, supported = arm
    nearby = supported[row, :50]
    nearby = nearby[np.isfinite(nearby)]
    if len(nearby) < 4:
        return None
    seen = supported[row, :length]
    valid = np.isfinite(seen)
    spread = max(float(np.diff(np.percentile(seen[valid], [10, 90]))[0]), 1.0)
    center = np.median(nearby)
    evidence = np.zeros(length, dtype=np.float64)
    evidence[valid] = np.clip((seen[valid] - center) / spread, -2.5, 2.5)
    added = (ids[row] >= 0) & ~np.isin(ids[row], head)
    return evidence, ids[row, added], np.clip((values[row, added] - center) / spread, -2.5, 2.5)


def rerank(panel, row, proposal, mode, weight):
    if proposal is None or not weight:
        return panel["final_ids"][row]
    length = panel["lengths"][row]
    ids, scores = panel["ids"][row, :length], panel["scores"][row, :length]
    evidence, extra_ids, extra_evidence = proposal
    scale = weight * max(scores[0] - scores[49], 1e-4)
    updated = scores + scale * evidence
    if mode == "union" and len(extra_ids):
        ids = np.r_[ids, extra_ids]
        updated = np.r_[updated, scores[min(length - 1, 83)] + scale * extra_evidence]
    order = np.argsort(-updated, kind="stable")
    near_weight = panel["near_weights"][row]
    if near_weight:
        near = panel["near_ids"][row]
        valid = near >= 0
        return rank_candidates(ids[order], updated[order], near[valid], panel["near_scores"][row, valid], [near_weight])[0]
    return ids[order[:50]]


def native_sources(root):
    return [load(root, path) for path in ("feat/v3_holdout_cand.npy", "nn/out_v2/holdout_ix.npy",
                                         "nn/out_mm/holdout_ix.npy", "nn/out_mm/tail_holdout_ix.npy")]


def evaluate(panel, sources, options, *, anchors=None, popular=None):
    scenarios = panel["scenario"]
    n = len(scenarios)
    labelled = "hid_ptr" in panel
    diag = anchors is not None and popular is not None
    methods = ("frozen_BC", "clean_popular", *sources)
    own = {key: np.zeros((n, 2)) for key in methods} if diag else {}
    oracle = {"reference": np.zeros((n, 2))} if diag else {}
    if diag:
        oracle.update({f"{key}_{mode}": np.zeros((n, 2)) for key in methods[1:] for mode in ("additive", "equal_width")})
    novel = {key: np.zeros(len(SCENARIOS), dtype=np.int64) for key in methods[1:]}
    actual = np.zeros((len(options), n, 2), dtype=np.float64)
    rankings = np.empty((len(options), n, 50), dtype=np.int32)
    for i, source_row in enumerate(panel["rows"]):
        slo, shi = panel["seed_ptr"][i:i + 2]
        seen = panel["seed_idx"][slo:shi]
        if labelled:
            hlo, hhi = panel["hid_ptr"][i:i + 2]
            hidden = np.unique(panel["hid_idx"][hlo:hhi])
            ideal = IDEAL[min(len(hidden), 50)]
            if not len(hidden):
                raise ValueError(f"No hidden ground truth on row {source_row}.")

        def top50(ids):
            chosen = ids[:50]
            hit = np.isin(chosen, hidden)
            return hit @ DISCOUNT[:len(chosen)] / ideal, hit.sum() / len(hidden)

        def ceiling(ids):
            hits = min(50, np.count_nonzero(np.isin(hidden, ids)))
            return IDEAL[hits] / ideal, hits / len(hidden)

        length = panel["lengths"][i]
        head = panel["ids"][i, :length]
        active = scenarios[i] != 0
        evidence = {key: corrections(source, i, head, length) if active else None for key, source in sources.items()}
        for j, (arm, mode, weight) in enumerate(options):
            top = rerank(panel, i, evidence.get(arm), mode, weight)
            if top.shape != (50,) or len(np.unique(top)) != 50 or np.any(top < 0) or np.isin(top, seen).any():
                raise ValueError(f"Invalid final recommendation list at {source_row}.")
            rankings[j, i] = top
            if labelled:
                actual[j, i] = top50(top)
        if not diag:
            continue
        near = panel["near_ids"][i]
        anchored = stable_unique(np.r_[anchors[0][source_row], head, near])
        optional = stable_unique(np.concatenate([candidates[source_row] for candidates in anchors[1:]]))
        optional = optional[~np.isin(optional, anchored)]
        baseline = np.r_[anchored, optional]
        oracle["reference"][i] = ceiling(baseline)
        own["frozen_BC"][i] = top50(stable_unique(anchors[1][source_row]))
        pop = popular[~np.isin(popular, seen)][:WIDTH] if active else np.empty(0, dtype=np.int32)
        proposed = {"clean_popular": pop, **{key: stable_unique(value[0][i]) for key, value in sources.items()}}
        for key, ids in proposed.items():
            if np.isin(ids, seen).any() or (not active and len(ids)):
                raise ValueError(f"The {key} proposal arm violated visibility or scenario at {source_row}.")
            own[key][i] = top50(ids)
            oracle[f"{key}_additive"][i] = ceiling(np.r_[baseline, ids])
            oracle[f"{key}_equal_width"][i] = ceiling(equal_width(anchored, optional, ids))
            novel[key][scenarios[i]] += np.count_nonzero(np.isin(hidden, ids) & ~np.isin(hidden, baseline))
    diagnostic = {"standalone": {kind: summarize(value, scenarios) for kind, value in own.items()},
                  "oracle": {kind: summarize(value, scenarios) for kind, value in oracle.items()},
                  "novel_hidden": {kind: value.tolist() for kind, value in novel.items()}}
    if diag:
        seeded_weight = SCENARIO_WEIGHTS[1:] / SCENARIO_WEIGHTS[1:].sum()
        diagnostic["seeded_standalone"] = {
            kind: score(seeded_weight @ np.array([value[scenarios == s].mean(axis=0) for s in range(1, len(SCENARIOS))]))
            for kind, value in own.items()}
    return actual, rankings, diagnostic


def panel_inputs(args, name, rows, arms):
    panel = read_panel(args.reference / f"{name}.npz", rows)
    modes = {kind: read_arm(args.models / kind / f"{name}.npz", panel) for kind in arms}
    return panel, modes


def selected_options(values, scenarios):
    first, second = slice(0, 2500), slice(2500, None)
    selection = [summarize(row[first], scenarios[first])["overall"] for row in values]
    confirm = [summarize(row[second], scenarios[second])["overall"] for row in values]
    controls = [0]
    for arm in ARMS:
        choices = [i for i, option in enumerate(OPTIONS) if option[0] == arm]
        preferred = max(choices, key=lambda i: (selection[i]["score"], -OPTIONS[i][-1]))
        if selection[preferred]["score"] > selection[0]["score"] and confirm[preferred]["score"] > confirm[0]["score"]:
            controls.append(preferred)
    preferred = max(controls, key=lambda i: (selection[i]["score"], -OPTIONS[i][-1]))
    return controls, preferred, selection, confirm


def reserve_metrics(args, report):
    name = "reserve_65000_70000"
    panel, modes = panel_inputs(args, name, PANELS[name], ARMS)
    values, _, _ = evaluate(panel, modes, report["comparison"])
    report["reserve"] = [summarize(value, panel["scenario"]) for value in values]


def run(args):
    start = monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    anchors = native_sources(args.root)
    with np.load(args.models / "vocabulary.npz", allow_pickle=False) as data:
        popular = data["ids"][:WIDTH + 25]
    dev_file, reserve_file, validation_file = PANELS
    dev, modes = panel_inputs(args, dev_file, PANELS[dev_file], ARMS)
    options, _, dev_diagnostics = evaluate(dev, modes, OPTIONS, anchors=anchors, popular=popular)
    frozen, chosen, selection, confirm = selected_options(options, dev["scenario"])
    comparison = tuple(OPTIONS[i] for i in frozen)
    print(f"Frozen selections {comparison}; champion {OPTIONS[chosen]} | {monotonic() - start:.1f}s", flush=True)
    validation, modes = panel_inputs(args, validation_file, PANELS[validation_file], ARMS)
    validation_scores, rankings, diagnostic = evaluate(validation, modes, comparison, anchors=anchors, popular=popular)
    metrics = [summarize(values, validation["scenario"]) for values in validation_scores]
    expected = metrics[0]["overall"]["score"]
    if abs(expected - args.expected) > 1e-10 or not np.array_equal(validation["final_ids"], rankings[0]):
        raise ValueError(f"Frozen Top 50 benchmark changed: expected {args.expected:.15f}, observed {expected:.15f}.")
    index = frozen.index(chosen)
    np.savez_compressed(args.output / "validation_rankings.npz", rows=PANELS[validation_file],
                        frozen_ids=rankings[0], selected_ids=rankings[index])
    report = {"source_paper": SOURCE, "options": OPTIONS, "selection": selection, "confirmation": confirm,
              "selection_rows": [60000, 62500], "confirmation_rows": [62500, 65000], "reserve_rows_diagnostic_only": [65000, 70000],
              "comparison": comparison, "selected": OPTIONS[chosen], "development_diagnostic": dev_diagnostics,
              "validation": {"frozen": metrics[0], "selected": metrics[index]}, "validation_by_confirmed_option": metrics,
              "validation_diagnostic": diagnostic, "fixed_rows_changed": int(np.count_nonzero(np.any(rankings[index] != rankings[0], axis=1))),
              "promoted": bool(chosen and metrics[index]["overall"]["score"] > expected), "seconds": monotonic() - start}
    if all((args.models / arm / f"{reserve_file}.npz").exists() for arm in ARMS):
        reserve_metrics(args, report)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value["overall"] for key, value in report["validation"].items()}), flush=True)


def finish_reserve(args):
    path = args.output / "metrics.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    reserve_metrics(args, report)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([value["overall"] for value in report["reserve"]]), flush=True)


def export(args):
    path = args.output / "metrics.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    if not report["promoted"]:
        raise ValueError("The selected sparse arm must improve the exact fixed score before export.")
    arm, mode, weight = report["selected"]
    panel, modes = panel_inputs(args, "test", np.arange(7000), (arm,))
    _, ranked, _ = evaluate(panel, modes, ((arm, mode, weight),))
    ids, inverse = np.unique(ranked[0], return_inverse=True)
    parquet = pq.ParquetFile(args.root / "proc/track_ids.parquet")
    track_ids = read_song_ids(parquet, ids)
    playlists = panel["playlist_ids"].tolist()
    if len(set(playlists)) != 7000 or not all(map(valid_id, playlists)) or not all(map(valid_id, track_ids)):
        raise ValueError("Official track or playlist identifiers do not match the exported rankings.")
    checksum = write_csv(args.submission, playlists, track_ids, inverse.reshape(7000, 50), ())
    report["submission_sha256"] = checksum
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Exported 350,000 ranked rows | SHA-256 {checksum}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected", type=float, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--submission", type=Path)
    mode.add_argument("--reserve-only", action="store_true", help="Append the later reserve diagnostic without replaying selection.")
    args = parser.parse_args()
    if args.submission:
        export(args)
    elif args.reserve_only:
        finish_reserve(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
