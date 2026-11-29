"""Fit track-specific residuals at contested R16 borders. No panel selection."""
from collections import Counter, defaultdict
from pathlib import Path
import json

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "run"
SOURCES = ["combined forced boundary", "expanded title", "native before paired taste", "joint towers"]
DISCOUNT = 1 / np.log2(np.arange(2, 52))
IDCG = np.r_[0, np.cumsum(DISCOUNT)]
N_TRACKS = 8249131
THRESHOLD = 0.025
SEED = 20261129
SCENARIO_MIX = np.array([702, 682, 710, 722, 3500, 684]) / 7000


def align(path, field, rows):
    with np.load(path) as data:
        index = np.searchsorted(data["rows"], rows)
        assert np.array_equal(data["rows"][index], rows), path
        return data[field][index]


def slates(panel):
    with np.load(ROOT / f"public_recall_resume/r16_combined/{panel}_ranks.npz") as data:
        rows, base, combined = [data[key] for key in ("rows", "parent", "combined_forced")]
    title_panel = "selection" if panel == "development_a" else panel
    title = align(ROOT / f"public_recall_resume/extra_title/{title_panel}_ranks.npz", "plus970_forced", rows)
    archive = "development" if panel in ("development_a", "confirmation") else panel
    native = align(ROOT / f"checkpoints/paired-taste-retrieval/{archive}_ranks.npz", "native", rows)
    path = ROOT / f"recent_round/calibration/plateau/joint_release_{archive}.npz"
    field = "top50"
    if panel == "test":
        path = ROOT / "checkpoints/retrained-towers-experiment/official_test_ranks.npz"
    if panel == "fixed":
        path, field = ROOT / "RESEARCH_RETRAINED_TOWERS_SLATE_TOP50.npz", "joint"
    joint = align(path, field, rows)
    return rows, base, (combined, title, native, joint)


def contestants(base, sources, seeds):
    """Keep the old ranks associated with each candidate during every swap."""
    base_pos = {int(song): idx for idx, song in enumerate(base)}
    votes = defaultdict(list)
    for slate in sources:
        for rank, song in enumerate(slate):
            song = int(song)
            if song not in seeds and 0 <= song < N_TRACKS:
                votes[song].append(rank)
    candidates = []
    for song in sorted(set(votes).union(base_pos)):
        pos = base_pos.get(song, 50)
        records = votes.get(song, ())
        if pos < 42 or song in seeds or not 0 <= song < N_TRACKS:
            continue
        # An incumbent is contested when a rival excludes it or places it elsewhere.
        if pos < 50 and len(records) == 4 and all(rank == pos for rank in records):
            continue
        best = min(records, default=50)
        role = 1 if pos == 50 else 0
        band = min(3, (pos - 42) // 2) if role == 0 else 4
        rank_bin = int(np.searchsorted((20, 35, 43, 48), best, side="right"))
        cell = (role, band, len(records), rank_bin)
        candidates.append((song, pos, cell))
    return candidates


def train(registrations):
    roles = defaultdict(lambda: [0, 0])
    cells = defaultdict(lambda: [0, 0])
    for song, cell, hit in registrations:
        for bucket in (roles[cell[0]], cells[cell]):
            bucket[0] += hit
            bucket[1] += 1
    role_rates = {role: (k + 1) / (n + 10) for role, (k, n) in roles.items()}
    table = {cell: (k + 15 * role_rates[cell[0]]) / (n + 15) for cell, (k, n) in cells.items()}
    counts = Counter()
    residuals = defaultdict(float)
    for song, cell, hit in registrations:
        counts[song] += 1
        residuals[song] += hit - table[cell]
    effects = {song: 0.75 * residuals[song] / (n + 8) for song, n in counts.items()}
    # Preserve exposure and effect-size distribution while breaking identity.
    bins = defaultdict(list)
    for song in sorted(counts):
        bins[min(4, int(np.log2(counts[song])))].append(song)
    control = {}
    rng = np.random.default_rng(SEED)
    for group in bins.values():
        control.update(zip(group, rng.permutation([effects[song] for song in group])))
    return table, role_rates, effects, control


def predict(candidates, models):
    table, fallback, effects, control = models
    ordered = [(song, pos, table.get(cell, fallback[cell[0]])) for song, pos, cell in candidates]
    proposals = []
    for adjustment in (effects, {}, control):
        incoming = [(p + adjustment.get(song, 0), -song) for song, pos, p in ordered if pos == 50]
        outgoing = [(p + adjustment.get(song, 0), -pos) for song, pos, p in ordered if pos < 50]
        if incoming and outgoing:
            value, neg_song = max(incoming)
            cost, neg_pos = min(outgoing)
            if value - cost > THRESHOLD:
                proposals.append((-neg_pos, -neg_song))
                continue
        proposals.append(None)
    return proposals


def metric(measurements, scenarios):
    arr = np.asarray(measurements)
    ndcg, recall = SCENARIO_MIX @ np.stack([arr[scenarios == k].mean(0) for k in range(6)])
    return dict(ndcg=float(ndcg), recall=float(recall), harmonic=float(2 * ndcg * recall / (ndcg + recall)))


def bootstrap(reference, current, scenarios):
    rng = np.random.default_rng(SEED)
    totals = np.zeros((1000, 2, 2))
    both = np.stack([current, reference], axis=1)
    for k, weight in enumerate(SCENARIO_MIX):
        selected = both[scenarios == k]
        for start in range(0, 1000, 20):
            idx = rng.integers(0, len(selected), (20, len(selected)))
            totals[start:start + 20] += weight * selected[idx].mean(axis=1)
    n, r = totals[:, :, 0], totals[:, :, 1]
    h = 2 * n * r / (n + r)
    diffs = h[:, 0] - h[:, 1]
    return np.quantile(diffs, [.025, .975]).tolist()


def main():
    OUT.mkdir(exist_ok=True)
    with np.load(ROOT / "dz/proc/holdout.npz") as data:
        sp, si, hp, hi = [data[key] for key in ("seed_ptr", "seed_idx", "hid_ptr", "hid_idx")]
        scenario = data["scenario"]
    tsp = np.load(ROOT / "dz/proc/test_indptr.npy")
    tsi = np.load(ROOT / "dz/proc/test_indices.npy")
    names = ("typed_residual", "support_only", "shuffled")
    summary = {"fit_rows": [62000, 63500], "sources": SOURCES, "minimum_probability_delta": THRESHOLD}
    for panel in ("development_a", "confirmation", "fixed", "reserve", "test"):
        rows, base, challengers = slates(panel)
        registrations = []
        arrays = {name: base.copy() for name in names}
        stats = {name: Counter() for name in names}
        metrics = {name: [] for name in ("r16",) + names}
        pool = Counter()
        for i, row in enumerate(rows):
            seed_ptr, seed_idx = (tsp, tsi) if panel == "test" else (sp, si)
            seeds = set(seed_idx[seed_ptr[row]:seed_ptr[row + 1]])
            options = contestants(base[i], [arr[i] for arr in challengers], seeds)
            hidden = set(hi[hp[row]:hp[row + 1]]) if panel != "test" else set()
            if panel == "development_a":
                registrations.extend((song, cell, int(song in hidden)) for song, pos, cell in options)
                continue
            outsiders = [song for song, pos, _ in options if pos == 50]
            pool["outsiders"] += len(outsiders)
            pool["queries_with_outsiders"] += bool(outsiders)
            pool["hidden_outsiders"] += sum(song in hidden for song in outsiders)
            changes = predict(options, model)
            if panel != "test":
                truth = np.array([song in hidden for song in base[i]], dtype=float)
                denom = IDCG[min(50, len(hidden))]
                n = truth @ DISCOUNT / denom if denom else 0
                r = truth.sum() / len(hidden) if hidden else 0
                metrics["r16"].append((n, r))
            for name, change in zip(names, changes):
                difference = 0
                if change:
                    pos, candidate = change
                    old = int(base[i, pos])
                    assert candidate not in base[i] and candidate not in seeds
                    arrays[name][i, pos] = candidate
                    stats[name]["changes"] += 1
                    difference = int(candidate in hidden) - int(old in hidden)
                    stats[name]["correct_gained"] += int(difference == 1)
                    stats[name]["correct_lost"] += int(difference == -1)
                if panel != "test":
                    dd = difference * DISCOUNT[change[0]] / denom if difference and denom else 0
                    dr = difference / len(hidden) if difference and hidden else 0
                    metrics[name].append((n + dd, r + dr))
        if panel == "development_a":
            model = train(registrations)
            summary["fit"] = {"contested_examples": len(registrations), "distinct_songs": len(model[2]),
                              "support_cells": len(model[0])}
            continue
        rec = {"n": len(rows), "pool": dict(pool), "arms": {k: dict(v) for k, v in stats.items()}}
        if panel != "test":
            ref = np.asarray(metrics["r16"])
            scenarios = scenario[rows]
            rec["r16"] = metric(ref, scenarios)
            for name in names:
                current = np.asarray(metrics[name])
                rec["arms"][name].update(metric(current, scenarios))
                rec["arms"][name]["delta_95ci"] = bootstrap(ref, current, scenarios)
        else:
            del rec["pool"]["hidden_outsiders"]
            for values in rec["arms"].values():
                values.pop("correct_lost", None)
                values.pop("correct_gained", None)
        np.savez_compressed(OUT / f"{panel}_ranks.npz", rows=rows, **arrays)
        summary[panel] = rec
        (OUT / "metrics.json").write_text(json.dumps(summary, indent=2))
        print(panel, rec, flush=True)


if __name__ == "__main__":
    main()
