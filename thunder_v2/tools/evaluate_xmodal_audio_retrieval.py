"""Measure audio-retrieval candidate coverage and top-50 gain on a frozen ensemble."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np

from near_duplicate_retrieval import rank_candidates
from tail_ceiling import DISCOUNT, IDEAL, load, summarize
from train_xmodal_audio_retrieval import DEV, MODES, VAL


STRENGTHS = (.06, .12, .20, .30, .45, .65)
EXPECTED = .2275213750210994
ADD = 120


def stable_unique(items):
    eligible = items[items >= 0]
    _, first = np.unique(eligible, return_index=True)
    return eligible[np.sort(first)]


def resolve_targets(masks, row):
    a, b = masks["hid_ptr"][row:row + 2]
    return np.unique(masks["hid_idx"][a:b])


def read_reference(path, rows):
    fields = ("ids", "scores", "lengths", "near_ids", "near_scores", "near_weights", "final_ids")
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(rows, data["rows"]):
            raise ValueError(f"The frozen ensemble rows disagree for {path}.")
        reference = {key: data[key] for key in fields}
    ids, scores, sizes = (reference[key] for key in ("ids", "scores", "lengths"))
    if (ids.shape != scores.shape or len(ids) != len(rows) or sizes.shape != (len(rows),)
            or np.any(sizes < 50) or np.any(sizes > ids.shape[1]) or reference["final_ids"].shape != (len(rows), 50)):
        raise ValueError(f"Invalid frozen ensemble head layout for {path}.")
    return reference


def insert_tracks(source, values, head, scores, strength):
    if not strength:
        return head, scores
    valid = (source >= 0) & np.isfinite(values)
    source, values = source[valid][:ADD], values[valid][:ADD]
    if not len(source):
        return head, scores
    width = max(values[0] - values[-1], .05)
    evidence = np.exp((values - values[0]) / width * 3.0)
    spread = max(scores[0] - scores[49], 1e-4)
    ids, positions = np.unique(np.r_[head, source], return_inverse=True)
    old = np.full(len(ids), scores[min(83, len(scores) - 1)], dtype=np.float64)
    old[positions[:len(head)]] = scores
    old[positions[len(head):]] += strength * spread * evidence
    priority = np.full(len(ids), len(head) + len(source), dtype=np.int32)
    priority[positions[len(head):]] = len(head) + np.arange(len(source))
    priority[positions[:len(head)]] = np.arange(len(head))
    order = np.lexsort((ids, priority, -old))
    return ids[order], old[order]


def equal_width(main, optional, extra):
    tail = min(ADD, len(optional))
    kept = np.r_[main, optional[:len(optional) - tail]]
    proposed = stable_unique(np.r_[extra, optional[len(optional) - tail:]])
    proposed = proposed[~np.isin(proposed, kept)][:tail]
    selected = np.r_[kept, proposed]
    if len(selected) != len(main) + len(optional):
        raise ValueError("The replacement arm changed the unique candidate budget.")
    return selected


def benchmark(root, rows, masks, frozen, modes, choices):
    scenarios = masks["scenario"][rows]
    cached = [load(root, path) for path in ("feat/v3_holdout_cand.npy", "nn/out_v2/holdout_ix.npy",
                                           "nn/out_mm/holdout_ix.npy", "nn/out_mm/tail_holdout_ix.npy")]
    actual = np.zeros((len(choices), len(rows), 2), dtype=np.float64)
    candidate = {"reference": np.zeros((len(rows), 2))}
    kinds = tuple(modes)
    for mode in kinds:
        candidate[mode + "_additive"] = np.zeros((len(rows), 2))
        candidate[mode + "_equal_width"] = np.zeros((len(rows), 2))
    hits = {mode: np.zeros(6, dtype=np.int64) for mode in kinds}
    standalone = {mode: np.zeros((len(rows), 2)) for mode in ("frozen_BC", *kinds)}
    changed = np.zeros(len(choices), dtype=np.int64)
    for i, row in enumerate(rows):
        target = resolve_targets(masks, row)
        count = len(target)
        if not count:
            raise ValueError(f"The frozen split has no hidden tracks at row {row}.")
        ideal = IDEAL[min(count, 50)]
        width = frozen["lengths"][i]
        head, scores = frozen["ids"][i, :width], frozen["scores"][i, :width]
        sparse, sparse_scores, sparse_weight = (frozen[key][i] for key in ("near_ids", "near_scores", "near_weights"))
        baseline = frozen["final_ids"][i]
        prefix = stable_unique(np.r_[cached[0][row], head, sparse])
        optional = stable_unique(np.r_[cached[1][row, :500], cached[2][row, :500], cached[3][row]])
        optional = optional[~np.isin(optional, prefix)]
        pool = np.r_[prefix, optional]
        seen = masks["seed_idx"][masks["seed_ptr"][row]:masks["seed_ptr"][row + 1]]

        def upper(ids):
            k = min(50, int(np.isin(target, ids).sum()))
            return IDEAL[k] / ideal, k / count

        def top50(ids):
            ids = ids[:50]
            found = np.isin(ids, target)
            return found @ DISCOUNT[:len(ids)] / ideal, found.sum() / count

        standalone["frozen_BC"][i] = top50(stable_unique(cached[1][row]))
        candidate["reference"][i] = upper(pool)
        for mode, (ids, _) in modes.items():
            proposed = stable_unique(ids[i, :ADD])
            if np.isin(seen, proposed).any():
                raise ValueError(f"The {mode} search returned a visible song at {row}.")
            standalone[mode][i] = top50(proposed)
            hits[mode][scenarios[i]] += np.count_nonzero(np.isin(target, proposed) & ~np.isin(target, pool))
            candidate[mode + "_additive"][i] = upper(np.r_[pool, proposed])
            candidate[mode + "_equal_width"][i] = upper(equal_width(prefix, optional, proposed))

        for j, (mode, weight) in enumerate(choices):
            ids, raw = modes[mode] if weight else (None, None)
            recommended, ranked_scores = insert_tracks(ids[i] if weight else ids, raw[i] if weight else raw,
                                                       head, scores, weight)
            if sparse_weight:
                recommended = rank_candidates(recommended, ranked_scores, sparse, sparse_scores, [sparse_weight])[0]
            ranked = recommended[:50]
            if not weight and not np.array_equal(baseline, ranked):
                raise ValueError(f"The frozen sparse action did not replay exactly on playlist {row}.")
            changed[j] += not np.array_equal(baseline, ranked)
            found = np.isin(ranked, target)
            actual[j, i] = found @ DISCOUNT / ideal, found.sum() / count
    return (actual, {key: summarize(value, scenarios) for key, value in candidate.items()}, hits, changed,
            {key: summarize(value, scenarios) for key, value in standalone.items()})


def run(args):
    t0 = monotonic()
    root = args.root
    args.output.mkdir(parents=True, exist_ok=False)
    with load(root, "proc/holdout.npz") as data:
        masks = {key: data[key] for key in ("seed_ptr", "seed_idx", "hid_ptr", "hid_idx", "scenario")}
    with np.load(args.candidates, allow_pickle=False) as archive:
        if not np.array_equal(archive["rows"], np.r_[DEV, VAL]):
            raise ValueError("New candidate rows differ from the independent split and fixed holdout.")
        modes = {mode: (archive[mode + "_ids"], archive[mode + "_scores"]) for mode in MODES}
    dev = read_reference(args.reference / "development_60000_65000.npz", DEV)
    calibration = (("frozen", 0.), *((name, weight) for name in MODES for weight in STRENGTHS))
    results, oracle, dev_yield, _, dev_standalone = benchmark(
        root, DEV, masks, dev, {name: (ids[:len(DEV)], score[:len(DEV)]) for name, (ids, score) in modes.items()}, calibration)
    selection = DEV < 62500
    first = [summarize(row[selection], masks["scenario"][DEV[selection]])["overall"] for row in results]
    check = [summarize(row[~selection], masks["scenario"][DEV[~selection]])["overall"] for row in results]
    best = max(range(len(calibration)), key=lambda j: (first[j]["score"], -calibration[j][1]))
    route = best if check[best]["score"] > check[0]["score"] else 0
    print(f"Selected {calibration[best]}, confirmed {calibration[route]} after {monotonic()-t0:.1f}s", flush=True)
    paired = tuple(dict.fromkeys((calibration[0], calibration[route])))
    val = read_reference(args.reference / "validation.npz", VAL)
    results, oracle_val, ranking_yield, changes, val_standalone = benchmark(
        root, VAL, masks, val,
        {name: (ids[len(DEV):], score[len(DEV):]) for name, (ids, score) in modes.items()}, paired)
    outcome = [summarize(row, masks["scenario"][VAL]) for row in results]
    actual = outcome[0]["overall"]["score"]
    if abs(actual - args.expected) > 1e-10:
        raise ValueError(f"Frozen ensemble score changed: expected {args.expected:.12f}, got {actual:.12f}.")
    report = {"source_paper": "https://proceedings.mlr.press/v306/chen26ak.html", "candidates_per_source": ADD,
              "selection_rows": [60000, 62500], "confirmation_rows": [62500, 65000], "validation_rows": [0, 10000],
              "options": calibration, "selection": first, "confirmation": check, "selected": calibration[route],
              "development_oracle": oracle, "validation_oracle": oracle_val,
              "development_standalone_top50": dev_standalone, "validation_standalone_top50": val_standalone,
              "novel_development_hidden_tracks": {key: counts.tolist() for key, counts in dev_yield.items()},
              "novel_validation_hidden_tracks": {key: counts.tolist() for key, counts in ranking_yield.items()},
              "validation": {"frozen": outcome[0], "multimodal": outcome[-1]},
              "validation_playlists_changed": int(changes[-1]), "seconds": monotonic() - t0}
    print(json.dumps({key: value["overall"] for key, value in report["validation"].items()}), flush=True)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected", type=float, default=EXPECTED)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
