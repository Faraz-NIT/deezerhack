"""Compare locally scaled donor candidates with raw, shuffled and native controls."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import xgboost as xgb

from candidate_admission_ranker import align, stats
from directional_sequence_control import export
from entity_collaboration_ranker import Panel
from export_interest_union import load_near
from export_spectral_playlist import atomically, validate
from graph_candidate_admission import BUDGET, CARE, CONFIRM, FIELDS, FIT, CALIBRATE, MARGINS, NO_SOURCE, SELECT
from graph_candidate_admission import digest, fit, freeze_json, predict
from joint_donor_local_scaling import ARMS as DONOR_ARMS
from paired_playlist_score import evaluate as paired
from poisson_playlist_graph import PANELS
from tail_ceiling import load, summarize
from train_neural_union import Store


ARMS = (*DONOR_ARMS, "native_top500")
FIXED = .2278138917706327


def name(case):
    return case if isinstance(case, str) else f"{ARMS[case[0]]}_{case[1]:.3f}"


class DonorTrial:
    def __init__(self, args, stem, store, *, official=False):
        self.official, self.store = official, store
        self.limit = pq.ParquetFile(args.root / "proc/track_text.parquet").metadata.num_rows
        self.head_path = args.reserve if stem == "reserve_65000_70000" else args.heads / f"{stem}.npz"
        self.vote_path = args.votes / f"{stem}.npz"
        self.panel = Panel(self.head_path, PANELS[stem], labelled=not official)
        with np.load(self.vote_path, allow_pickle=False) as source:
            if not np.array_equal(source["rows"], self.panel.raw["rows"]) or tuple(source["sources"]) != DONOR_ARMS:
                raise ValueError("The matched donor panels do not share the exact playlist order and source layout.")
            self.ids, self.votes, self.budget = (source[k] for k in ("ids", "votes", "donor_budget"))
        if np.any(self.ids >= self.limit) or not np.isfinite(self.votes).all():
            raise ValueError("One or more donor evidence entries are ineligible or nonfinite.")
        self.native = store.sources[1]
        if official:
            self.native = (load(args.root, "nn/out_v2/test_ix.npy"), load(args.root, "nn/out_v2/test_sc.npy"))
            store.towers = [(load(args.root, f"{folder}/q_test.npy"), item, bias)
                            for folder, (_, item, bias) in zip(("nn/out_v2", "nn/out_mm"), store.towers, strict=True)]
            store.masks["scenario"] = self.panel.raw["scenario"]

    def query(self, i):
        panel = self.panel
        old = panel.raw["final_ids"][i]
        empty = (old, (), ())
        if not self.budget[i]:
            return empty
        row = int(panel.raw["rows"][i])
        seeds = panel.seeds[i]
        dense = panel.head(i)
        near, nearby, weight = panel.sparse(i)
        deep, deep_scores = (array[row] for array in self.native)
        allowed = (deep >= 0) & (deep < self.limit) & np.isfinite(deep_scores)
        deep, deep_scores = deep[allowed], deep_scores[allowed]
        excluded = np.r_[dense[0], near, old, seeds]
        groups = tuple(row_ids[(row_ids >= 0) & ~np.isin(row_ids, excluded)][:BUDGET] for row_ids in (*self.ids[:, i], deep))
        width = min(map(len, groups))
        if not width:
            return empty
        groups = tuple(tracks[:width] for tracks in groups)
        target = old[CARE:]
        union = np.unique(np.r_[target, *groups])
        ids, features = self.store.features(((union, np.ones(len(union), dtype=np.float32)), NO_SOURCE, NO_SOURCE, NO_SOURCE), seeds, row)
        if not np.array_equal(ids, union):
            raise ValueError("Combined candidate IDs do not align with the shared conventional features.")
        okay = near >= 0
        common = np.column_stack((features[:, 16:], align(ids, *dense), align(ids, near[okay], nearby[okay]),
                                  align(ids, deep, deep_scores), np.full(len(ids), weight), np.full(len(ids), self.budget[i])))
        roles = np.r_[np.ones(len(target)), np.zeros(width)]
        cutoff = np.r_[np.arange(CARE, 50), np.full(width, np.nan)]
        ranks = np.r_[np.full(len(target), np.nan), np.log1p(np.arange(width))]
        treatments = []
        for arm, tracks in enumerate(groups):
            slots = np.searchsorted(ids, np.r_[target, tracks])
            if arm < len(DONOR_ARMS):
                usable = self.ids[arm, i] >= 0
                ref_scores = align(ids, self.ids[arm, i, usable], self.votes[arm, i, usable])[:, 0]
            else:
                ref_scores = features[:, 32]
            score = ref_scores[slots]
            offers = score[len(target):]
            if not np.isfinite(offers).all():
                raise ValueError("A proposed candidate has no usable source vote.")
            norm = (score - offers.mean()) / max(float(offers.std()), 1e-6)
            matrix = np.column_stack((roles, cutoff, ranks, common[slots], score, norm)).astype(np.float32)
            treatments.append((ids[slots], matrix))
        return old, treatments, groups


def table(measured, activity, sc):
    return {name(case):{"metrics":summarize(values, sc), "activity":{
            **stats(activity[case][:, :6]), **dict(zip(FIELDS, activity[case][:, 6:].sum(axis=0).astype(int).tolist(), strict=True))}}
            for case, values in measured.items()}


def official(args, store, near):
    report_path = args.output / "metrics.json"
    m = json.loads(report_path.read_text())
    if not m["promoted"]:
        raise ValueError("Official predictions require improvement on the locked confirmation, fixed and reserve panels.")
    source, weight = m["selected"].rsplit("_", 1)
    policy = (ARMS.index(source), float(weight))
    model_path = args.output / "cutoff.ubj"
    if digest(model_path) != m["cutoff_sha256"]:
        raise ValueError("The admission checkpoint changed after selection.")
    model = xgb.Booster(model_file=str(model_path), params={"nthread":2})
    maps = {key:m["calibration_maps"][str(key)] for key in (False, True)}
    test = DonorTrial(args, "test", store, official=True)
    ranks, _, _ = predict(test, slice(None), ("parent", policy), model, maps, near)
    result = ranks[policy]
    validate(test.panel, {"final_ids":result}, test.limit)
    path = args.output / "official_top50.npz"
    atomically(path, {"rows":test.panel.raw["rows"], "top50":result, "playlist_ids":test.panel.raw["playlist_ids"]})
    m["official"] = {"sha256":digest(path), "rows":len(result),
                     "csv_sha256":export(args.root, args.output / "submission.csv", test.panel.raw, result)}
    freeze_json(report_path, m)


def run(args):
    start = monotonic()
    store = Store(args.root, dense=True)
    near = load_near(args.root)
    if args.test:
        official(args, store, near)
        return
    source_recipe = args.votes / "retrieval_recipe.json"
    recipe = json.loads(source_recipe.read_text())
    if recipe["heldout_aliases_excluded"] != 110000 or recipe["train_donors"] != 890000:
        raise ValueError("The candidate source must be fitted to the complete raw train donor split only.")
    args.output.mkdir(parents=True, exist_ok=False)
    dev = DonorTrial(args, "development_60000_65000", store)
    model, maps, audit = fit(dev, args.output)
    print(f"Calibrated old/new admission after {monotonic() - start:.1f}s", flush=True)
    grid = tuple((arm, margin) for arm in range(len(ARMS)) for margin in MARGINS)
    _, measured, activity = predict(dev, SELECT, ("parent", *grid), model, maps, near)
    selection = table(measured, activity, dev.panel.raw["scenario"][SELECT])

    def score_select(case):
        return selection[name(case)]["metrics"]["overall"]["score"], case == "parent", case[1] if case != "parent" else 0.

    optimum = tuple(max((case for case in grid if case[0] == arm), key=score_select) for arm in range(len(ARMS)))
    chosen = max(("parent", *optimum), key=score_select)
    scaled = optimum[0]
    locked = tuple(dict.fromkeys(("parent", *optimum, *((arm, scaled[1]) for arm in range(1, len(ARMS))))))
    config = {"selected":name(chosen), "scaled_selected":name(scaled), "arm_selection_winners":[name(case) for case in optimum],
              "fixed_parent":FIXED, "fit_rows":[60000 + FIT.start, 60000 + FIT.stop],
              "calibration_rows":[60000 + CALIBRATE.start, 60000 + CALIBRATE.stop],
              "selection_rows":[60000 + SELECT.start, 60000 + SELECT.stop], "confirmation_rows":[60000 + CONFIRM.start, 60000 + CONFIRM.stop],
              "matched_budget":BUDGET, "protected_rank_count":CARE, "calibration_maps":{str(k):v for k,v in maps.items()},
              "cutoff_sha256":digest(args.output / "cutoff.ubj"), "retrieval_recipe_sha256":digest(source_recipe), "retrieval":recipe,
              "papers":["https://www.jmlr.org/papers/v13/schnitzer12a.html", "https://proceedings.neurips.cc/paper/2004/hash/40173ea48d9567f1f393b20c855bb40b-Abstract.html",
                        "https://web-ainf.aau.at/pub/jannach/files/Workshop_RecSys_Challenge_2018.pdf"]}
    report = {**config, "files":{}, "selection":selection, "fit_audit":audit}
    windows = (("confirmation", "development_60000_65000", CONFIRM), ("validation", "validation", slice(None)),
               ("reserve", "reserve_65000_70000", slice(None)))
    for label, stem, region in windows:
        trial = dev if label == "confirmation" else DonorTrial(args, stem, store)
        ranks, scores, activity = predict(trial, region, locked, model, maps, near)
        result = table(scores, activity, trial.panel.raw["scenario"][region])
        for case, ballot in ranks.items():
            expected = trial.panel.raw["final_ids"][region]
            seeds = trial.panel.seeds[region]
            if (not np.array_equal(ballot[:, :CARE], expected[:, :CARE]) or np.any((ballot < 0) | (ballot >= trial.limit))
                    or np.any(np.diff(np.sort(ballot, axis=1), axis=1) == 0)
                    or any(np.isin(x, y).any() for x, y in zip(ballot, seeds, strict=True))):
                raise ValueError("An admitted slate failed exact metadata, uniqueness or protected-rank validation.")
            if label != "confirmation" and case != "parent":
                result[name(case)]["paired"] = paired(trial.panel.raw, ballot)
        out = args.output / f"{label}_top50.npz"
        rec = trial.panel.raw["rows"][region]
        atomically(out, {"rows":rec, "names":np.asarray([name(case) for case in ranks]), "top50":np.stack(list(ranks.values()))})
        report[label] = result
        report["files"][label] = {"sha256":digest(out), "rows":[int(rec[0]), int(rec[-1])+1], "votes_sha256":digest(trial.vote_path),
                                  "parent_sha256":digest(trial.head_path)}
        print(f"Scored {label} in {monotonic() - start:.1f}s", flush=True)
    if abs(report["validation"]["parent"]["metrics"]["overall"]["score"] - FIXED) > 1e-10:
        raise ValueError("The expected artifact's fixed score did not reproduce.")
    label = name(chosen)
    promoted = chosen != "parent" and ARMS[chosen[0]] != "shuffled_scale" and all(
        report[phase][label]["metrics"]["overall"]["score"] > report[phase]["parent"]["metrics"]["overall"]["score"]
        for phase in ("selection", "confirmation", "validation", "reserve"))
    report.update(promoted=bool(promoted), seconds=monotonic() - start)
    freeze_json(args.output / "recipe.json", config)
    freeze_json(args.output / "metrics.json", report)
    print(json.dumps({"selected":label, "scale":name(scaled), "promoted":promoted,
                      "fixed":{k:v["metrics"]["overall"]["score"] for k,v in report["validation"].items()}}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    for key in ("heads", "reserve", "votes", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--test", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
