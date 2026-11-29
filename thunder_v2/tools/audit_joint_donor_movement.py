"""Audit admitted and displaced hits, plus a fresh source holdout and official movement."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import xgboost as xgb

from directional_sequence_control import validate_lists
from evaluate_joint_donor_admission import ARMS, DonorTrial, BUDGET
from export_interest_union import load_near
from export_spectral_playlist import atomically
from graph_candidate_admission import digest, freeze_json, predict
from graph_union_benchmark import score_top
import joint_donor_local_scaling as retrieval
from tail_ceiling import SCENARIOS, load, score
from train_neural_union import Store


FRESH = np.arange(100_000, 102_000)
FRESH_STEM = "source_holdout_100000_102000"
ANCHOR_WIDTH = 300
GROUPS = (("25_or_fewer", 0, 25), ("26_to_50", 26, 50), ("51_to_100", 51, 100),
          ("over_100", 101, np.iinfo(np.int32).max))


def read(path):
    with np.load(path, allow_pickle=False) as store:
        return {key:store[key] for key in store.files}


def subsets(ptr, idx, rows):
    val = [idx[ptr[i]:ptr[i + 1]] for i in rows]
    return np.r_[0, np.cumsum([len(x) for x in val])], np.concatenate(val)


def anchor(args, output):
    limit = pq.ParquetFile(args.root / "proc/track_text.parquet").metadata.num_rows
    h = read(args.root / "proc/holdout.npz")
    native = load(args.root, "nn/out_v2/holdout_ix.npy")
    raw = load(args.root, "nn/out_v2/holdout_sc.npy")
    pointers, seeds = subsets(h["seed_ptr"], h["seed_idx"], FRESH)
    hidden_ptr, hidden = subsets(h["hid_ptr"], h["hid_idx"], FRESH)
    ids = np.full((len(FRESH), ANCHOR_WIDTH), -1, dtype=np.int32)
    scores = np.full((len(FRESH), ANCHOR_WIDTH), -np.inf, dtype=np.float64)
    lengths = np.zeros(len(FRESH), dtype=np.int32)
    for i, row in enumerate(FRESH):
        use = (native[row] >= 0) & (native[row] < limit) & np.isfinite(raw[row]) & ~np.isin(native[row], seeds[pointers[i]:pointers[i+1]])
        ids_row, scores_row = native[row][use], raw[row][use]
        order = np.argsort(-scores_row, kind="stable")
        ids_row, scores_row = ids_row[order], scores_row[order]
        _, first = np.unique(ids_row, return_index=True)
        take = np.sort(first)[:ANCHOR_WIDTH]
        lengths[i] = len(take)
        ids[i, :len(take)], scores[i, :len(take)] = ids_row[take], scores_row[take]
    if np.any(lengths < 50):
        raise ValueError("Fresh retrieval reference cannot render all top 50 indices.")
    frame = {"rows":FRESH, "ids":ids, "scores":scores, "lengths":lengths, "near_ids":np.full((len(FRESH), 1), -1, dtype=np.int32),
             "near_scores":np.zeros((len(FRESH), 1), dtype=np.float32), "near_weights":np.zeros(len(FRESH)), "scenario":h["scenario"][FRESH],
             "seed_ptr":pointers, "seed_idx":seeds, "hid_ptr":hidden_ptr, "hid_idx":hidden, "final_ids":ids[:, :50]}
    atomically(output, frame)


def make_auxiliary(args):
    heads = args.output / "heads"
    heads.mkdir(parents=True, exist_ok=False)
    anchor(args, heads / f"{FRESH_STEM}.npz")
    (heads / "test.npz").symlink_to((args.heads / "test.npz").resolve(strict=True))
    retrieval.PANELS[FRESH_STEM] = FRESH
    retrieval.run(SimpleNamespace(root=args.root, heads=heads, reserve=args.reserve, spectral=args.spectral,
                                  output=args.output / "votes", panels=(FRESH_STEM, "test")))


def partition(sizes):
    return [(label, (sizes >= lo) & (sizes <= hi)) for label, lo, hi in GROUPS]


def aligned_truth(panel, rows):
    loc = np.searchsorted(panel["rows"], rows)
    if not np.array_equal(panel["rows"][loc], rows):
        raise ValueError("Audited rows changed order between frozen slate and challenger.")
    ptr, track = panel["hid_ptr"], panel["hid_idx"]
    return loc, [np.unique(track[ptr[i]:ptr[i+1]]) for i in loc]


def changes(parent, result, truth):
    def compare(old, new, labels):
        add, drop = new[~np.isin(new, old)], old[~np.isin(old, new)]
        return len(add), int(np.isin(add, labels).sum()), int(np.isin(drop, labels).sum())
    return np.asarray([compare(p, r, t) for p, r, t in zip(parent, result, truth, strict=True)])


def stratify(panel, ranked):
    loc, truth = aligned_truth(panel, ranked["rows"])
    sizes = np.asarray([len(t) for t in truth])
    sc = panel["scenario"][loc]
    old = panel["final_ids"][loc]
    sets = [("all", np.ones(len(loc), dtype=bool)), *partition(sizes)]
    sets += [(f"scenario_{SCENARIOS[k]}_over_50", (sc == k) & (sizes > 50)) for k in range(len(SCENARIOS))]
    base = np.asarray([score_top(t, ref)[0] for t, ref in zip(truth, old, strict=True)])
    if not np.array_equal(ranked["top50"][list(ranked["names"]).index("parent")], old):
        raise ValueError("The parent changes in the saved comparison.")
    report = {}
    for name, arr in zip(ranked["names"], ranked["top50"], strict=True):
        swaps = changes(old, arr, truth)
        current = np.asarray([score_top(t, same)[0] for t, same in zip(truth, arr, strict=True)])
        stats = {}
        for label, group in sets:
            if group.sum():
                n, inc, out = swaps[group].sum(axis=0)
                stats[label] = {"playlists":int(group.sum()), "added_slots":int(n), "correct_added":int(inc), "correct_displaced":int(out),
                                "net_hidden_hits":int(inc - out), "changed_playlists":int(np.count_nonzero(swaps[group, 0])),
                                "parent":score(base[group].mean(axis=0)), "candidate":score(current[group].mean(axis=0))}
        report[str(name)] = stats
    return report


def source_only(args):
    votes = read(args.output / "votes" / f"{FRESH_STEM}.npz")
    panel = read(args.output / "heads" / f"{FRESH_STEM}.npz")
    _, truth = aligned_truth(panel, votes["rows"])
    raw = load(args.root, "nn/out_v2/holdout_ix.npy")
    limits = pq.ParquetFile(args.root / "proc/track_text.parquet").metadata.num_rows
    observed = np.zeros((len(FRESH), len(ARMS), 3), dtype=np.int32)
    for i, row in enumerate(FRESH):
        p, q = panel["seed_ptr"][i:i+2]
        blocked = np.r_[panel["ids"][i], panel["seed_idx"][p:q]]
        refs = (*votes["ids"][:, i], raw[row])
        arms = [offer[(offer >= 0) & (offer < limits) & ~np.isin(offer, blocked)][:BUDGET] for offer in refs]
        width = min(map(len, arms))
        arms = [arm[:width] for arm in arms]
        for a, tracks in enumerate(arms):
            other = np.concatenate([comp for b, comp in enumerate(arms) if a != b])
            hit = np.isin(tracks, truth[i])
            observed[i, a] = (width, hit.sum(), (hit & ~np.isin(tracks, other)).sum())
    divisions = [("all", np.ones(len(truth), dtype=bool)), *partition(np.asarray([len(x) for x in truth]))]
    return {"rows":[int(FRESH[0]), int(FRESH[-1])+1], "reference":"B+C top 300 with metadata eligibility, no stacked incumbent replay for these rows",
            "fresh_scope":"No development, calibration, selected donor gallery, current fixed or reserve rows for this study. Other historical branches have used the wider original holdout corpus.",
            "used_for_selection":False, "ranker_evaluated":False,
            "matching_columns":["slots", "hidden_hits", "unique_hidden_hits_across_all_four_sources"],
            "results":{label:dict(zip(ARMS, observed[group].sum(axis=0).tolist(), strict=True)) for label, group in divisions}}


def official_movement(args, result):
    model = args.study / "cutoff.ubj"
    if digest(model) != result["cutoff_sha256"]:
        raise ValueError("The pretrained admission ranker differs from the locked study.")
    arm, margin = result["scaled_selected"].rsplit("_", 1)
    locked = (ARMS.index(arm), float(margin))
    diagnostic = (0, 0.)
    policies = tuple(dict.fromkeys(("parent", locked, diagnostic)))
    store = Store(args.root, dense=True)
    phase = SimpleNamespace(root=args.root, heads=args.heads, reserve=args.reserve, votes=args.output / "votes")
    trial = DonorTrial(phase, "test", store, official=True)
    near = load_near(args.root)
    prob = {role:result["calibration_maps"][str(role)] for role in (False, True)}
    ranks, _, _ = predict(trial, slice(None), policies, xgb.Booster(model_file=str(model), params={"nthread":2}), prob, near)
    base = ranks["parent"]
    metadata = {}
    for role, key in (("locked", locked), ("permissive_diagnostic", diagnostic)):
        candidate = ranks[key]
        validate_lists(trial.panel.raw, candidate)
        swap = np.asarray([np.count_nonzero(~np.isin(cur, ref)) for ref, cur in zip(base, candidate, strict=True)])
        metadata[role] = {"policy":[ARMS[key[0]], key[1]], "changed_playlist_membership":int(np.count_nonzero(swap)),
                          "replaced_slots":int(swap.sum()), "at_least_two_additions":int(np.count_nonzero(swap >= 2)),
                          "membership_histogram":np.bincount(swap, minlength=7).tolist(),
                          "membership_change_by_scenario":{name:int(np.count_nonzero(swap[trial.panel.raw["scenario"] == i]))
                                                           for i, name in enumerate(SCENARIOS)}}
    path = args.output / "official_movement_top50.npz"
    atomically(path, {"rows":trial.panel.raw["rows"], "parent":base, "locked":ranks[locked], "permissive_diagnostic":ranks[diagnostic]})
    return {**metadata, "playlists":len(base), "rank_array_sha256":digest(path), "official_truth_available":False,
            "csv_written":False, "leaderboard_uploaded":False}


def run(args):
    if args.build:
        make_auxiliary(args)
        return
    metrics = json.loads((args.study / "metrics.json").read_text())
    windows = {"confirmation":args.heads / "development_60000_65000.npz", "validation":args.heads / "validation.npz", "reserve":args.reserve}
    out = {"stratification_weighting":"Unweighted per-playlist means within each hidden-size stratum.",
           "reused_panels":"Same frozen aligned development, confirmation, 10k fixed, and 5k deployed reserve as prior experiments. No retraining or selection on the last three panels.",
           "hidden_lengths":{k:stratify(read(source), read(args.study / f"{k}_top50.npz")) for k, source in windows.items()},
           "fresh_source_only":source_only(args), "locked_main_study_sha256":digest(args.study / "metrics.json")}
    out["official_membership"] = official_movement(args, metrics)
    freeze_json(args.output / "audit.json", out)
    print(json.dumps({"fresh":out["fresh_source_only"], "official":out["official_membership"]}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    for key in ("heads", "reserve", "spectral", "study", "output"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--build", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
