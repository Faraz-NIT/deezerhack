"""Greedily select a shrunken ensemble of existing playlist rankers on disjoint slices."""

import argparse
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch
import xgboost as xgb

from bag_wider_interest import ANCHOR_MIX, select_rows
from cache_interest_width_heads import digest, update_manifest, write_panel
from directional_sequence_control import export, score
from export_interest_union import load_near
from join_interest_features import BASE_WIDTH, JoinedStore
from publish_bag_heads import FILES, csv_digest, replace_heads
from scenario_union import dense_blend
from train_dart_interest import CatalogStore, RESERVE, frozen, prepare_test, validate
from train_harmonic_lambdamart import DEVELOPMENT, SOURCE, paired_interval
from train_neural_union import HEAD, build, canonical, head_scores
from train_tabm_interest import load_models as load_tabular


ROOT = Path("experiment_parallel/research_next")
TREE_FILES = {"weighted": ROOT / "bag_interest/results/weighted.ubj",
              "joined": ROOT / "joined_interest/batch4/joined.ubj",
              "harmonic": ROOT / "harmonic_tree/results/harmonic.ubj",
              "native_ndcg": ROOT / "harmonic_tree/results/ndcg_native.ubj"}
TABULAR_DIR = ROOT / "tabm_interest/results"
NEURAL = ("mlp", "tabm")
LIBRARY = (*TREE_FILES, *NEURAL)
SLICES = ((70_000, 74_000), (74_000, 76_000), (76_000, 80_000))
SHRINK = (.03, .08, .15, .25)
STEPS = 6


class CatalogJoinedStore(JoinedStore):
    def __init__(self, root, limit):
        self.catalog_limit = limit
        super().__init__(root)

    ranked = CatalogStore.ranked


class Library:
    def __init__(self, args):
        self.args = args
        opts = {"device": "cpu", "nthread": args.threads}
        self.trees = {name: xgb.Booster(model_file=str(args.root / rel), params=opts) for name, rel in TREE_FILES.items()}
        self.anchor = xgb.Booster(model_file=str(args.root / SOURCE), params=opts)
        self.neural, _ = load_tabular(SimpleNamespace(output=args.root / TABULAR_DIR), torch.device(args.device))
        self.store = CatalogJoinedStore(args.root, args.catalog_limit)

    def dependencies(self):
        return [self.args.root / p for p in (*TREE_FILES.values(), SOURCE, *(TABULAR_DIR / f"{name}.pt" for name in NEURAL),
                                              TABULAR_DIR / "training.json")]

    def test(self, panel):
        catalog, playlists = prepare_test(self.args, self.store, panel)
        self.store.open_blocks("test")
        return catalog, playlists

    def query_scores(self, frame, ptr):
        core = np.ascontiguousarray(frame[:, :BASE_WIDTH])
        anchor = self.anchor.inplace_predict(core, iteration_range=(0, 48), predict_type="margin")
        order = [start + np.argsort(-anchor[start:end], kind="stable") for start, end in zip(ptr[:-1], ptr[1:], strict=True)]
        indices = {width: np.concatenate([row[:width] for row in order]) for width in (160, 192)}
        offsets = {width: np.r_[0, np.cumsum([min(width, len(row)) for row in order])] for width in indices}
        scores = {"weighted": (self.trees["weighted"].inplace_predict(core), ptr, None),
                  "joined": (self.trees["joined"].inplace_predict(frame), ptr, None)}
        for name in ("harmonic", "native_ndcg"):
            subset = indices[192]
            values = self.trees[name].inplace_predict(core[subset], base_margin=anchor[subset], predict_type="margin")
            scores[name] = values, offsets[192], subset
        for name in NEURAL:
            subset = indices[160]
            values = self.neural[name].predict(frame[subset], anchor[subset], offsets[160])
            scores[name] = values, offsets[160], subset
        return scores

    def build(self, panel, *, original, base_override=None, profiles=None):
        rows = panel["rows"]
        if base_override is not None and len(base_override) != len(rows):
            raise ValueError("Residual anchor rows do not align with the candidate panel.")
        standalone = profiles is None
        if standalone:
            profiles = {"library": LIBRARY}
        active_names = tuple(dict.fromkeys(name for model_names in profiles.values() for name in model_names))
        bank = {key: [] for key in profiles}
        start = monotonic()
        for begin in range(0, len(rows), 256):
            batch = rows[begin:begin + 256]
            frame, all_ids, _, ptr = build(self.store, batch)
            scores = self.query_scores(frame, ptr)
            for i, row in enumerate(batch):
                j = begin + i
                size = panel["lengths"][j]
                parent = panel["ids"][j, :size], panel["scores"][j, :size]
                seeds = self.store.seeds(row)
                base = (self.store.base(row, self.store.ranked(row, seeds), seeds, original)
                        if base_override is None else base_override[j])
                legal = (base[0] >= 0) & (base[0] < self.args.catalog_limit)
                base = base[0][legal], base[1][legal]
                branches = {}
                for name in active_names:
                    values, ends, choice = scores[name]
                    bounds = slice(ends[i], ends[i + 1])
                    ids = all_ids[i] if choice is None else all_ids[i][choice[bounds] - ptr[i]]
                    branches[name] = dense_blend(base, canonical(ids, values[bounds], seeds, HEAD), ANCHOR_MIX)
                for key, model_names in profiles.items():
                    bank[key].append(align([parent, *(branches[name] for name in model_names)], self.args.catalog_limit))
            if begin and (begin // 256 + 1) % 10 == 0:
                print(f"Aligned {begin + len(batch):,}/{len(rows):,} library slates in {monotonic() - start:.0f}s", flush=True)
        return bank["library"] if standalone else bank


def align(branches, limit):
    sizes = [len(ids) for ids, _ in branches]
    union, first, loc = np.unique(np.concatenate([ids for ids, _ in branches]), return_index=True, return_inverse=True)
    if len(union) < 50 or np.any(union < 0) or np.any(union >= limit):
        raise ValueError("Library alignment produced invalid or incomplete candidate IDs.")
    raw = np.zeros((len(branches), len(union)), dtype=np.float64)
    offset = 0
    for i, ((_, values), count) in enumerate(zip(branches, sizes, strict=True)):
        raw[i, loc[offset:offset + count]] = head_scores(values)
        offset += count
    stable = np.argsort(first, kind="stable")
    return union[stable], raw[:, stable].copy()


def rank(panel, bank, near, weight, *, restore=None):
    weight = np.asarray(weight, dtype=np.float64)
    if weight.ndim == 1:
        weight = np.broadcast_to(weight, (6, len(LIBRARY)))
    if weight.shape != (6, len(LIBRARY)) or not np.isfinite(weight).all() or np.any(weight < 0) or np.any(weight.sum(axis=1) > 1):
        raise ValueError("Library shrinkage weights are outside the probability simplex.")
    if not np.any(weight):
        return panel["final_ids"].copy()
    full = np.column_stack((1 - weight.sum(axis=1), weight))
    result = np.empty_like(panel["final_ids"])
    for i, (ids, candidates) in enumerate(bank):
        combined = full[panel["scenario"][i]] @ candidates
        order = np.argsort(-combined, kind="stable")
        proposed, model_scores = ids[order], combined[order]
        if restore is not None:
            restore.append((proposed, model_scores))
        action = panel["near_weights"][i]
        if action:
            m = panel["near_ids"][i] >= 0
            proposed = near.rank_candidates(proposed, model_scores, panel["near_ids"][i, m], panel["near_scores"][i, m], [action])[0]
        result[i] = proposed[:50]
    return result


def make_recipe(fit_panel, fit_bank, stop_panel, stop_bank, near):
    number = len(LIBRARY)
    one = np.eye(number)
    def score_fit(weight):
        return score(fit_panel, rank(fit_panel, fit_bank, near, weight))["overall"]["score"]

    vector = np.zeros(number)
    route, stopping = [], []
    for i in range(1, STEPS + 1):
        choice = max(range(number), key=lambda j: score_fit(.12 * (vector + one[j]) / i))
        vector += one[choice]
        route.append(LIBRARY[choice])
        for shrink in SHRINK:
            candidate = shrink * vector / i
            actual = score(stop_panel, rank(stop_panel, stop_bank, near, candidate))["overall"]
            stopping.append((actual["score"], i, shrink, candidate.copy()))
        print(f"Greedy step {i}/{STEPS}: {LIBRARY[choice]}", flush=True)
    _, depth, shrink, picked = max(stopping, key=lambda item: (item[0], -item[1], -item[2]))
    single = max(range(number), key=lambda j: score_fit(shrink * one[j]))
    weights = {"frozen": np.zeros(number), "greedy": picked,
               "equal": np.full(number, shrink / number), "best_single": shrink * one[single]}
    info = {"route": route, "fit_rows": list(SLICES[0]), "inner_selection_rows": list(SLICES[1]),
            "additional_audit_rows": list(SLICES[2]), "depth": depth, "shrinkage": shrink,
            "best_single": LIBRARY[single], "inner_trials": [[s, d, w] for s, d, w, _ in stopping]}
    return weights, info


def package(args, manifest, panels, library, near, name, weights, expected):
    frame = frozen(args, name, panels, near)
    is_test = name == "test.npz"
    if is_test:
        catalog, playlists = library.test(frame)
    heads = []
    candidates = rank(frame, library.build(frame, original=is_test or name == "validation.npz"), near, weights, restore=heads)
    validate(args, frame, candidates)
    replace_heads(frame, heads, candidates)
    if is_test:
        if csv_digest(catalog, playlists, candidates) != manifest["test_sha256"]:
            raise ValueError("Official test ranks changed during ensemble publication.")
        frame["submission_sha256"] = np.asarray(manifest["test_sha256"])
    output = args.successor / name
    metric = write_panel(output, frame, near, None if is_test else library.store, expected if name == "validation.npz" else None)
    if is_test:
        library.store = CatalogJoinedStore(args.root, args.catalog_limit)
    info = {"rows": [int(frame["rows"][0]), int(frame["rows"][-1]) + 1], "sha256": digest(output),
            "score": metric, "mode": "test" if is_test else "labelled"}
    if name == RESERVE:
        info["selection_allowed"] = False
    return info


def publish(args, report, library, near, parent):
    if not parent["complete"] or not report.get("submission_sha256") or not report["promoted"]:
        raise ValueError("Publish requires a fully frozen parent and verified champion.")
    args.successor.mkdir(parents=True, exist_ok=False)
    output = args.successor / "manifest.json"
    expected = report["validation"][report["selected"]]["overall"]["score"]
    manifest = {"schema_version": 1, "complete": False, "files": {}, "metadata_count": args.catalog_limit,
                "validation_score": expected, "test_sha256": report["submission_sha256"],
                "parent_manifest": str(args.heads / "manifest.json"), "parent_manifest_sha256": digest(args.heads / "manifest.json"),
                "models": report["models"], "recipe": str(args.output / "metrics.json"),
                "selected": report["selected"], "sparse_actions": "exact frozen parent actions",
                "attention_gate_fit_rows": [60_000, 62_000], "selection_rows": report["selection_rows"],
                "confirmation_rows": report["confirmation_rows"]}
    weights = np.asarray(report["weights"][report["selected"]])
    for name in FILES:
        manifest["files"][name] = package(args, manifest, parent, library, near, name, weights, expected)
        update_manifest(output, manifest)
        print(f"Verified successor {name}", flush=True)
    manifest["complete"] = True
    update_manifest(output, manifest)


def compare(args, library, near, manifest):
    start = monotonic()
    source = frozen(args, "development_70000_80000.npz", manifest, near)
    stack_fit, inner, predeclared = [select_rows(source, *window) for window in SLICES]
    fit_bank = library.build(stack_fit, original=False)
    inner_bank = library.build(inner, original=False)
    weights, recipe = make_recipe(stack_fit, fit_bank, inner, inner_bank, near)
    del fit_bank, inner_bank
    dev = select_rows(frozen(args, "development_60000_65000.npz", manifest, near), DEVELOPMENT[0], DEVELOPMENT[2])
    dev_bank = library.build(dev, original=False)
    first = dev["rows"] < DEVELOPMENT[1]
    development = {name: [score(dev, result, side)["overall"] for side in (first, ~first)]
                   for name, weight in weights.items() for result in (rank(dev, dev_bank, near, weight),)}
    chose = max(weights, key=lambda name: (development[name][0]["score"], name == "frozen"))
    confirmed = chose != "frozen" and development[chose][1]["score"] > development["frozen"][1]["score"]
    info = {"selected": chose, "confirmed": confirmed, "development": development, "recipe": recipe,
            "weights": {name: w.tolist() for name, w in weights.items()}, "model_order": LIBRARY,
            "models": {str(path): digest(path) for path in library.dependencies()}, "parent_heads": str(args.heads),
            "parent_score": args.parent_score, "selection_rows": list(DEVELOPMENT[:2]), "confirmation_rows": list(DEVELOPMENT[1:]),
            "selection_provenance": "All challenger base rankers trained outside the fitting, stopping and evaluation slices. Legacy parent calibration has used portions of these ranges."}
    info_file = args.output / "metrics.json"
    update_manifest(info_file, info)
    print(f"Frozen weights and controls. Selection {chose}, confirmed {confirmed}", flush=True)
    fixed = frozen(args, "validation.npz", manifest, near)
    fixed_bank = library.build(fixed, original=True)
    top = {name: rank(fixed, fixed_bank, near, w) for name, w in weights.items()}
    for result in top.values():
        validate(args, fixed, result)
    measured = {name: score(fixed, result) for name, result in top.items()}
    if abs(measured["frozen"]["overall"]["score"] - args.parent_score) > 1e-12:
        raise ValueError("Frozen parent fixed score does not reproduce.")
    info["validation"] = measured
    info["promoted"] = bool(confirmed and measured[chose]["overall"]["score"] > args.parent_score)
    info["paired_score_delta_bootstrap"] = {name: paired_interval(fixed, top["frozen"], final) for name, final in top.items() if name != "frozen"}
    info["seconds"] = monotonic() - start
    np.savez_compressed(args.output / "validation_top50.npz", rows=fixed["rows"], **top)
    update_manifest(info_file, info)
    print(json.dumps({key: val["overall"] for key, val in measured.items()}), flush=True)
    del fixed_bank, dev_bank
    diagnostics = {"nested_audit": predeclared}
    if RESERVE in manifest["files"]:
        diagnostics["reserve"] = frozen(args, RESERVE, manifest, near)
    for name, panel in diagnostics.items():
        bank = library.build(panel, original=False)
        info[name] = {"used_for_selection": False, "rows": [int(panel["rows"][0]), int(panel["rows"][-1]) + 1],
                      "results": {method: score(panel, rank(panel, bank, near, w))["overall"] for method, w in weights.items()}}
        update_manifest(info_file, info)
    if info["promoted"]:
        manifest = json.loads((args.heads / "manifest.json").read_text())
        panel = frozen(args, "test.npz", manifest, near)
        catalog, playlists = library.test(panel)
        final = rank(panel, library.build(panel, original=True), near, weights[chose])
        validate(args, panel, final)
        file = args.output / "submission.csv"
        check = export(args.root, file, panel, final)
        if not check == csv_digest(catalog, playlists, final) == digest(file):
            raise ValueError("Verified submission checksum differs from official catalog replay.")
        info["submission_sha256"] = check
        update_manifest(info_file, info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("compare", "publish"))
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--heads", required=True, type=Path)
    parser.add_argument("--parent-score", required=True, type=float)
    parser.add_argument("--catalog-limit", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--successor", type=Path)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    parent = json.loads((args.heads / "manifest.json").read_text())
    if abs(parent["validation_score"] - args.parent_score) > 1e-12 or parent.get("metadata_count") != args.catalog_limit:
        raise ValueError("The parent cache refers to a different score or metadata scope.")
    library = Library(args)
    near = load_near(args.root)
    if args.mode == "compare":
        args.output.mkdir(parents=True, exist_ok=False)
        compare(args, library, near, parent)
    else:
        if args.successor is None:
            parser.error("Publication requires a distinct output directory")
        publish(args, json.loads((args.output / "metrics.json").read_text()), library, near, parent)


if __name__ == "__main__":
    main()
