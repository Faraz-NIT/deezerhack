"""Test calibrated admission of equal-width graph and neural outsiders into top 50."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
import xgboost as xgb

from benchmark_sampled_item_graph import FIXED, read
from candidate_admission_ranker import CARE, align, calibration, replace, stats
from entity_collaboration_ranker import Panel
from export_interest_union import load_near
from export_spectral_playlist import atomically, validate
from graph_union_benchmark import score_top
from paired_playlist_score import evaluate as paired
from poisson_playlist_graph import PANELS
from tail_ceiling import load, summarize
from train_neural_union import Store
from train_sampled_item_graph import ARMS as GRAPH_ARMS


ARMS = (*GRAPH_ARMS, "native")
BUDGET = 64
NUM_VICTIMS = 50 - CARE
MARGINS = (0., .01, .025, .05, .10, .20)
FIT = slice(0, 1500)
CALIBRATE = slice(1500, 2000)
SELECT = slice(2000, 3500)
CONFIRM = slice(3500, 5000)
NO_SOURCE = (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32))
FIELDS = ("admitted_graph_exclusive", "hits_graph_exclusive", "admitted_overlapping", "hits_overlapping",
          "reachable", "reachable_hits", "reachable_graph_exclusive", "reachable_hits_graph_exclusive")


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def key(case):
    return case if isinstance(case, str) else f"{ARMS[case[0]]}_{case[1]:.3f}"


def freeze_json(file, report):
    tmp = file.with_suffix(".part.json")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(file)


def candidates(ordered, excluded, limit):
    allowed = ordered[(ordered >= 0) & (ordered < limit)]
    _, unique = np.unique(allowed, return_index=True)
    allowed = allowed[np.sort(unique)]
    return allowed[~np.isin(allowed, excluded)][:BUDGET]


class Trial:
    def __init__(self, args, stem, store, tracks, vectors, *, official=False):
        self.official = official
        self.store = store
        self.vectors = vectors
        self.limit = pq.ParquetFile(args.root / "proc/track_text.parquet").metadata.num_rows
        self.mapping = np.full(len(store.count), -1, dtype=np.int32)
        self.mapping[tracks] = np.arange(len(tracks), dtype=np.int32)
        self.head_path = args.reserve if stem == "reserve_65000_70000" else args.heads / f"{stem}.npz"
        self.graph_path = (args.output if official else args.graph) / f"{stem}.npz"
        self.panel = Panel(self.head_path, PANELS[stem], labelled=not official)
        self.signals = read(self.graph_path, self.panel, self.limit)
        if official:
            self.store.towers = [(load(args.root, f"{folder}/q_test.npy"), item, bias)
                                 for folder, (_, item, bias) in zip(("nn/out_v2", "nn/out_mm"), self.store.towers, strict=True)]
            self.store.masks["scenario"] = self.panel.raw["scenario"]
        side = "test" if official else "holdout"
        self.native_files = tuple(args.root / "nn/out_v2" / f"{side}_{key}.npy" for key in ("ix", "sc"))
        self.native = tuple(np.load(path, mmap_mode="r", allow_pickle=False) for path in self.native_files) if official else store.sources[1]
        if self.native[0].dtype.kind != "i" or self.native[0].shape != self.native[1].shape or not self.panel.raw["scenario"].size:
            raise ValueError("The native proposal table or scenario arrays are malformed.")

    def query(self, i):
        panel = self.panel
        seeds = panel.seeds[i]
        row = int(panel.raw["rows"][i])
        deep, deep_scores = (source[row] for source in self.native)
        dense = panel.head(i)
        sparse, votes, _ = panel.sparse(i)
        old = panel.raw["final_ids"][i]
        empty = (old, (), ())
        if not self.signals["support"][i]:
            return empty
        excluded = np.r_[dense[0], sparse, old, seeds]
        deep_mask = (deep >= 0) & (deep < self.limit) & np.isfinite(deep_scores)
        origins = (*self.signals["ids"][:, i], deep[deep_mask])
        groups = tuple(candidates(source, excluded, self.limit) for source in origins)
        width = min(map(len, groups))
        if not width:
            return empty
        groups = tuple(ids[:width] for ids in groups)
        target = old[CARE:]
        union = np.unique(np.r_[target, *groups])
        ids, box = self.store.features(((union, np.ones(len(union), dtype=np.float32)), NO_SOURCE, NO_SOURCE, NO_SOURCE), seeds, row)
        if not np.array_equal(ids, union):
            raise ValueError("Shared native feature order changed in candidate admission.")
        near_mask = (sparse >= 0) & np.isfinite(votes)
        shared = np.column_stack((box[:, 16:], align(ids, deep[deep_mask], deep_scores[deep_mask]),
                                  align(ids, *dense), align(ids, sparse[near_mask], votes[near_mask])))
        source_scores = self.graph_scores(ids, seeds)
        source_scores.append(box[:, 32])
        treatment = []
        role = np.r_[np.ones(NUM_VICTIMS), np.zeros(width)]
        cutoff_rank = np.r_[np.arange(CARE, 50), np.full(width, np.nan)]
        admission_rank = np.r_[np.full(NUM_VICTIMS, np.nan), np.log1p(np.arange(width))]
        for arm, proposals in enumerate(groups):
            file_ids = np.searchsorted(ids, np.r_[target, proposals])
            score = source_scores[arm][file_ids]
            tail = score[NUM_VICTIMS:]
            z = (score - tail.mean()) / max(float(tail.std()), 1e-5)
            feat = np.column_stack((role, cutoff_rank, admission_rank, shared[file_ids], score, z)).astype(np.float32)
            treatment.append((ids[file_ids], feat))
        return old, tuple(treatment), groups

    def graph_scores(self, ids, seeds):
        link = self.mapping[seeds]
        link = link[link >= 0]
        column = self.mapping[ids]
        results = []
        for gallery in self.vectors:
            q = gallery[link].sum(axis=0)
            q /= max(float(np.linalg.norm(q)), 1e-6)
            values = np.full(len(ids), np.nan, dtype=np.float32)
            known = column >= 0
            values[known] = np.einsum("ij,j->i", gallery[column[known]], q, optimize=False)
            results.append(values)
        return results


def training_rows(trial, region):
    list_x, list_y = [], []
    for i in np.arange(len(trial.panel.frozen))[region]:
        _, treatments, _ = trial.query(i)
        for ids, features in treatments:
            list_x.append(features)
            list_y.append(np.isin(ids, trial.panel.hidden[i]))
    return np.concatenate(list_x, axis=0), np.concatenate(list_y)


def fit(trial, output):
    matrix, labels = training_rows(trial, FIT)
    params = {"objective":"binary:logistic", "eta":.06, "max_depth":5, "min_child_weight":30, "max_bin":96,
              "reg_lambda":6., "subsample":.9, "colsample_bytree":.9, "nthread":2, "tree_method":"hist", "seed":7591}
    dmat = xgb.QuantileDMatrix(matrix, label=labels, max_bin=96, nthread=2)
    model = xgb.train(params, dmat, num_boost_round=96)
    model.save_model(output / "cutoff.ubj")
    cal_x, cal_y = training_rows(trial, CALIBRATE)
    marg = model.inplace_predict(cal_x, predict_type="margin")
    maps, checks = {}, {}
    for present in (False, True):
        compare = cal_x[:, 0].astype(bool) == present
        lab, logits = cal_y[compare], marg[compare, None]
        cal = LogisticRegression(C=10., random_state=3305).fit(logits, lab)
        maps[present] = (float(cal.coef_[0, 0]), float(cal.intercept_[0]))
        prob = cal.predict_proba(logits)[:, 1]
        checks[str(present)] = {"observations":int(compare.sum()), "label_rate":float(lab.mean()),
                                "mean_probability":float(prob.mean()), "brier":float(np.square(prob - lab).mean())}
    return model, maps, {"training_candidates":len(matrix), "training_prevalence":float(labels.mean()), "roles":checks}


def predict(trial, region, cases, model, maps, near):
    panel = trial.panel
    all_rows = np.arange(len(panel.frozen))[region]
    ranks = {case:np.empty((len(all_rows), 50), dtype=np.int32) for case in cases}
    metrics = {case:np.zeros((len(all_rows), 2), dtype=np.float64) for case in cases}
    activity = {case:np.zeros((len(all_rows), 6 + len(FIELDS)), dtype=np.float64) for case in cases}
    for start in range(0, len(all_rows), 128):
        rows = all_rows[start:start + 128]
        entries = [trial.query(i) for i in rows]
        panels = [frame for _, treatments, _ in entries for _, frame in treatments]
        logits = model.inplace_predict(np.concatenate(panels), predict_type="margin") if panels else np.empty(0)
        cursor = 0
        for i, row in enumerate(rows, start=start):
            old, treatment, groups = entries[i-start]
            head, native_score = panel.head(row)
            nearby, votes, weight = panel.sparse(row)
            desired = near.rank_candidates(head, native_score, nearby, votes, [weight])[0] if weight else head[:50]
            if not np.array_equal(desired, old):
                raise ValueError("The starting native score must reproduce bit-exactly before admission.")
            truth = None if trial.official else panel.hidden[row]
            sites = []
            for ids, _ in treatment:
                sites.append(calibration(logits[cursor:cursor + len(ids)], maps))
                cursor += len(ids)
            exclusive = groups[0][~np.isin(groups[0], np.r_[*groups[1:]])] if groups else np.empty(0, dtype=np.int32)
            for case in cases:
                ranked = old
                if case != "parent" and sites:
                    arm, margin = case
                    ids, _ = treatment[arm]
                    prob = sites[arm]
                    eligible = np.arange(NUM_VICTIMS, len(ids))
                    ranked, added_prob, removed_prob = replace(old, ids, eligible, prob, margin)
                    changed = ranked != old
                    added, removed = ranked[changed], old[changed]
                    if not trial.official:
                        new = np.isin(added, truth)
                        removed_hits = np.isin(removed, truth)
                        unique = np.isin(added, exclusive)
                        hits = np.isin(groups[arm], truth)
                        reach_exclusive = np.isin(groups[arm], exclusive)
                        activity[case][i] = (len(added), new.sum(), removed_hits.sum(), changed.any(),
                                              added_prob.sum(), removed_prob.sum(), unique.sum(), (unique & new).sum(),
                                              (~unique).sum(), ((~unique) & new).sum(), len(groups[arm]), hits.sum(),
                                              reach_exclusive.sum(), (reach_exclusive & hits).sum())
                ranks[case][i] = ranked
                if not trial.official:
                    metrics[case][i] = score_top(truth, ranked)[0]
    return ranks, metrics, activity


def report_rows(results, activity, scenario, mask=slice(None)):
    return {key(case):{"metrics":summarize(values[mask], scenario[mask]),
                      "activity":{**stats(activity[case][mask, :6]), **dict(zip(FIELDS, activity[case][mask, 6:].sum(axis=0).astype(int).tolist(), strict=True))}}
            for case, values in results.items()}


def panels_output(path, trial, ranks, region=slice(None)):
    rows = trial.panel.raw["rows"][region]
    for case, claimed in ranks.items():
        checked = claimed.shape == (len(rows), 50) and len(np.unique(rows)) == len(rows)
        if not checked or np.any((claimed < 0) | (claimed >= trial.limit)) or np.any(np.diff(np.sort(claimed, axis=1), axis=1) == 0):
            raise ValueError(f"The {key(case)} candidate admission output is invalid.")
        indices = np.arange(len(trial.panel.frozen))[region]
        if any(np.isin(p, trial.panel.seeds[i]).any() for p, i in zip(claimed, indices, strict=True)):
            raise ValueError("A ranked result includes a visible seed recording.")
        if np.any(claimed[:, :CARE] != trial.panel.raw["final_ids"][region, :CARE]):
            raise ValueError("A protected top-44 prediction was altered.")
    atomically(path, {"rows":rows, "parent":ranks["parent"], "names":np.asarray([key(c) for c in ranks if c != "parent"]),
                      "predictions":np.stack([ranks[c] for c in ranks if c != "parent"])})


def run(args):
    start = monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(args.output / "gallery.npz", allow_pickle=False) as saved:
        ids, vectors = saved["ids"], saved["vectors"]
        if tuple(saved["sources"]) != GRAPH_ARMS:
            raise ValueError("The graph vectors and their source labels disagree.")
    store = Store(args.root, dense=True)
    near = load_near(args.root)
    if args.test:
        report = json.loads((args.output / "metrics.json").read_text(encoding="utf-8"))
        if not report["promoted"]:
            raise ValueError("Official admission replay is reserved for an independently confirmed winner.")
        label, margin = report["selected"].rsplit("_", 1)
        winner = (ARMS.index(label), float(margin))
        model = xgb.Booster(model_file=str(args.output / "cutoff.ubj"), params={"nthread":2})
        if digest(args.output / "cutoff.ubj") != report["cutoff_sha256"]:
            raise ValueError("Cutoff model changed since controlled evaluation.")
        maps = {role:report["calibration_maps"][str(role)] for role in (False, True)}
        test = Trial(args, "test", store, ids, vectors, official=True)
        ranks, _, _ = predict(test, slice(None), ("parent", winner), model, maps, near)
        validate(test.panel, {"final_ids":ranks[winner]}, test.limit)
        output = args.output / "official_top50.npz"
        atomically(output, {"rows":test.panel.raw["rows"], "top50":ranks[winner], "playlist_ids":test.panel.raw["playlist_ids"]})
        report["official"] = {"path":str(output), "sha256":digest(output), "inputs":digest(test.head_path), "rows":len(ranks[winner])}
        freeze_json(args.output / "metrics.json", report)
        return
    source = Trial(args, "development_60000_65000", store, ids, vectors)
    model, maps, checks = fit(source, args.output)
    print(f"Cutoff fit and independently calibrated after {monotonic() - start:.1f}s", flush=True)
    offered = [(arm, margin) for arm in range(len(ARMS)) for margin in MARGINS]
    _, test, activity = predict(source, SELECT, ("parent", *offered), model, maps, near)
    chosen = report_rows(test, activity, source.panel.raw["scenario"][SELECT])
    def selection(case):
        return chosen[key(case)]["metrics"]["overall"]["score"], case == "parent", case[1] if case != "parent" else 0.
    best = tuple(max([c for c in offered if c[0] == arm], key=selection) for arm in range(len(ARMS)))
    graph, *rest = best
    selected = max(("parent", *best), key=selection)
    audit = tuple(dict.fromkeys(("parent", *best, *((arm, graph[1]) for arm in range(1, len(ARMS))))))
    report = {"selected":key(selected), "graph_selected":key(graph), "arm_selection_winners":[key(case) for case in best],
              "matched_thresholds":[key((arm, graph[1])) for arm in range(len(ARMS))], "comparison_parent":FIXED,
              "fit_rows":[60000, 61500], "calibrate_rows":[61500, 62000], "selection_rows":[62000, 63500],
              "confirm_rows":[63500, 65000], "selection":chosen, "protected_ranks":CARE, "max_budget_per_arm":BUDGET,
              "cutoff_sha256":digest(args.output / "cutoff.ubj"), "calibration":checks,
              "calibration_maps":{str(k):v for k, v in maps.items()}, "graph_recipe_sha256":digest(args.graph / "recipe.json"),
              "gallery_sha256":digest(args.output / "gallery.npz"),
              "native_inputs":{path.name:digest(path) for path in source.native_files}}
    for label, trial, window in (("confirmation", source, CONFIRM), ("validation", None, slice(None)), ("reserve", None, slice(None))):
        if trial is None:
            stem = "validation" if label == "validation" else "reserve_65000_70000"
            trial = Trial(args, stem, store, ids, vectors)
        ranks, measured, activity = predict(trial, window, audit, model, maps, near)
        report[label] = report_rows(measured, activity, trial.panel.raw["scenario"][window])
        rankings_path = args.output / f"{label}_top50.npz"
        panels_output(rankings_path, trial, ranks, window)
        report[f"{label}_provenance"] = {"prediction_sha256":digest(rankings_path), "head_sha256":digest(trial.head_path),
                                          "graph_sha256":digest(trial.graph_path)}
        if label != "confirmation":
            for case in audit[1:]:
                report[label][key(case)]["paired"] = paired(trial.panel.raw, ranks[case])
        print(f"Scored {label} in {monotonic() - start:.1f}s", flush=True)
    if abs(report["validation"]["parent"]["metrics"]["overall"]["score"] - FIXED) > 1e-10:
        raise ValueError("The original native fixed panel did not reproduce its checkpoint score.")
    report["promoted"] = selected != "parent" and selected[0] != ARMS.index("shuffled_graph") and all(report[part][key(selected)]["metrics"]["overall"]["score"]
                > report[part]["parent"]["metrics"]["overall"]["score"] for part in ("selection", "confirmation", "validation", "reserve"))
    report["seconds"] = monotonic() - start
    freeze_json(args.output / "metrics.json", report)
    print(json.dumps({"selected":key(selected), "graph_selected":key(graph), "promoted":report["promoted"],
                      "fixed":report["validation"][key(graph)]["metrics"]["overall"]}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    for name in ("heads", "graph", "reserve", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--test", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
