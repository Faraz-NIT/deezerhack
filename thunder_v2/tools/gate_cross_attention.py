"""Learn when to apply a frozen 0.15 candidate-to-seed attention correction."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import xgboost as xgb

from blend_union_models import Ensemble
from cache_interest_width_heads import EXPECTED, RECIPE, replay_top50
from scenario_union import test_store, write_submission
from tail_ceiling import DISCOUNT, IDEAL, WEIGHTS, load, summarize
from transfer_cross_attention import Corrections, DEV, MIN_SHARED, VAL, map_correction


FIT_END, TUNE_END = 2000, 3500
RESERVE = np.arange(65_000, 70_000)
STRENGTH = .15
THRESHOLDS = (-.0003, 0., .0002, .0005, .001, .002)
UTILITY = np.array([.40, .60])
FEATURES = ("scenario", "num_seeds", "seed_audio_coverage", "seed_collab_coverage", "enough_audio_evidence",
            "candidate_bimodal_coverage", "audio_collab_agreement", "audio_collab_top10_overlap",
            "audio_delta_agreement", "collab_delta_agreement", "shared_top50_count", "shared_head_fraction",
            "std_top50_delta", "crossing_delta_span", "score_gap_top10", "score_gap_top50", "near_strength",
            "near_confidence", "near_exact_matches", "near_dense_top25_overlap")


def unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-6)


def similarity(table, available, candidates, seeds):
    valid = available[candidates]
    seed = seeds[available[seeds]]
    output = np.zeros(len(candidates), dtype=np.float32)
    if not len(seed) or not valid.any():
        return output, np.zeros_like(valid)
    related = unit(table[candidates[valid]].astype(np.float32)) @ unit(table[seed].astype(np.float32)).T
    output[valid] = .6 * related.mean(axis=1) + .4 * related.max(axis=1)
    return output, valid


def correlation(left, right, supported):
    if int(supported.sum()) < 5:
        return 0.
    a, b = left[supported].astype(np.float64), right[supported].astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    return float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-8))


class Evidence:
    def __init__(self, root):
        self.audio = load(root, "proc/audio_pca128.npy")
        self.collab = load(root, "proc/collab_i8.npy")
        self.has_audio = load(root, "proc/audio_has.npy")
        self.has_collab = load(root, "proc/collab_scale.npy") > 0
        if not (len(self.audio) == len(self.collab) == len(self.has_audio) == len(self.has_collab)):
            raise ValueError("Modality evidence has mismatched track IDs.")

    def frame(self, heads, i, ids, scores, seeds, delta, previous, overlap):
        head = ids[:65]
        adjustment = delta[:len(head)]
        audio, va = similarity(self.audio, self.has_audio, head, seeds)
        collaborative, vc = similarity(self.collab, self.has_collab, head, seeds)
        joint = va & vc
        matched = np.isin(head, previous[previous >= 0])
        shared = np.flatnonzero(joint)
        if len(shared) >= 10:
            audio_order = shared[np.argsort(-audio[shared], kind="stable")[:10]]
            cf_order = shared[np.argsort(-collaborative[shared], kind="stable")[:10]]
            agreement = np.isin(audio_order, cf_order).mean()
        else:
            agreement = 0.
        neighbors = heads["near_ids"][i]
        return (heads["scenario"][i], len(seeds), self.has_audio[seeds].sum() / max(len(seeds), 1),
                self.has_collab[seeds].sum() / max(len(seeds), 1), int(va.any()), joint.mean(),
                correlation(audio, collaborative, joint), agreement, correlation(audio, adjustment, va & matched),
                correlation(collaborative, adjustment, vc & matched), overlap, matched.mean(), adjustment[:50].std(),
                np.ptp(adjustment[35:]), scores[0] - scores[9], scores[0] - scores[49], heads["near_weights"][i],
                heads["near_confidence"][i], np.log1p(max(0, heads["near_exact"][i])),
                np.isin(head[:25], neighbors[:50]).mean())


def read_heads(path, rows, near):
    with np.load(path, allow_pickle=False) as raw:
        heads = {key: raw[key] for key in raw.files}
    if not (np.array_equal(heads["rows"], rows) and np.array_equal(replay_top50(heads, near), heads["final_ids"])):
        raise ValueError(f"The exact frozen ensemble did not replay for {path}.")
    return heads


def apply_sparse(heads, i, ids, scores, near):
    choice = heads["near_weights"][i]
    if choice:
        proposal = heads["near_ids"][i]
        mask = proposal >= 0
        return near.rank_candidates(ids, scores, proposal[mask], heads["near_scores"][i, mask], [choice])[0]
    return ids[:50]


def adjusted_dense(ids, scores, correction):
    spread = max(scores[0] - scores[49], 1e-4)
    updated = scores + STRENGTH * spread * correction
    order = np.argsort(-updated, kind="stable")
    return ids[order], updated[order]


def candidates(heads, delta_ids, delta, evidence, near):
    frozen = heads["final_ids"]
    if delta.shape != delta_ids.shape or len(delta) != len(frozen) or not np.isfinite(delta).all():
        raise ValueError("Candidate attention predictions are invalid or misaligned with the frozen heads.")
    changed = frozen.copy()
    features = np.empty((len(frozen), len(FEATURES)), dtype=np.float32)
    for i, width in enumerate(heads["lengths"]):
        ids, scores = heads["ids"][i, :width], heads["scores"][i, :width]
        correction, overlap = map_correction(ids, delta_ids[i], delta[i])
        if overlap >= MIN_SHARED:
            updated_ids, updated_scores = adjusted_dense(ids, scores, correction)
            changed[i] = apply_sparse(heads, i, updated_ids, updated_scores, near)
        lo, hi = heads["seed_ptr"][i:i + 2]
        seeds = heads["seed_idx"][lo:hi]
        features[i] = evidence.frame(heads, i, ids, scores, seeds, correction, delta_ids[i], overlap)
        if np.isin(changed[i], seeds).any() or len(np.unique(changed[i])) != 50:
            raise ValueError(f"The transferred top 50 repeats a seed or item on row {heads['rows'][i]}.")
    return frozen, changed, features


def playlist_metrics(ranked, heads):
    output = np.empty((len(ranked), 2))
    for i, tracks in enumerate(ranked):
        lo, hi = heads["hid_ptr"][i:i + 2]
        target = np.unique(heads["hid_idx"][lo:hi])
        found = np.isin(tracks, target)
        output[i] = found @ DISCOUNT / IDEAL[min(50, len(target))], found.sum() / len(target)
    return output


def actions(predicted):
    return {"frozen": np.zeros(len(predicted), dtype=bool), "ungated": np.ones(len(predicted), dtype=bool),
            **{f"gate_{cut:+.4f}": predicted > cut for cut in THRESHOLDS}}


def summaries(regressor, features, baseline, edited, scenarios):
    options = actions(regressor.inplace_predict(features))
    scores = {name: summarize(np.where(choice[:, None], edited, baseline), scenarios)["overall"] for name, choice in options.items()}
    return scores, options


def select(tuning, confirm, confirm_actions, best):
    qualified_ungated = all(panel["ungated"]["score"] > panel["frozen"]["score"] for panel in (tuning, confirm))
    qualified_gate = (best.startswith("gate_") and confirm[best]["score"] > max(confirm["frozen"]["score"], confirm["ungated"]["score"])
                      and np.count_nonzero(~confirm_actions[best]) >= 20)
    return best if qualified_gate else ("ungated" if qualified_ungated else "frozen")


def evaluate(args):
    started = monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    ensemble = Ensemble(args.root, "wider-interest", args.threads)
    corr = Corrections(args.root, args.cache)
    evidence = Evidence(args.root)
    dev = read_heads(args.reference / "development_60000_65000.npz", DEV, ensemble.near)
    old, new, frame = candidates(dev, *corr.read(ensemble, DEV, original=False, labelled=True), evidence, ensemble.near)
    baseline, edited = playlist_metrics(old, dev), playlist_metrics(new, dev)
    scenarios = dev["scenario"]
    density = np.bincount(scenarios[:FIT_END], minlength=6) / FIT_END
    weight = (WEIGHTS / density.clip(min=.001))[scenarios[:FIT_END]]
    dtrain = xgb.DMatrix(frame[:FIT_END], label=(edited[:FIT_END] - baseline[:FIT_END]) @ UTILITY,
                         weight=weight, nthread=args.threads)
    settings = {"objective": "reg:squarederror", "max_depth": 2, "min_child_weight": 70, "eta": .08,
                "subsample": .90, "lambda": 12, "tree_method": "hist", "nthread": args.threads, "seed": 2438}
    regressor = xgb.train(settings, dtrain, num_boost_round=40)
    regressor.save_model(args.output / "gate.ubj")
    tune = slice(FIT_END, TUNE_END)
    confirm = slice(TUNE_END, None)
    tuning, _ = summaries(regressor, frame[tune], baseline[tune], edited[tune], scenarios[tune])
    screened = max(tuning, key=lambda key: (tuning[key]["score"], key == "frozen", key == "ungated"))
    checked, confirm_actions = summaries(regressor, frame[confirm], baseline[confirm], edited[confirm], scenarios[confirm])
    chosen = select(tuning, checked, confirm_actions, screened)
    confirmation = {name: checked[name] for name in dict.fromkeys(("frozen", "ungated", screened))}
    print(f"Dev screened {screened}; confirmation froze {chosen} | {monotonic() - started:.1f}s", flush=True)
    del dev, old, new, frame, dtrain

    reserve = read_heads(args.reference / "reserve_65000_70000.npz", RESERVE, ensemble.near)
    old, new, frame = candidates(reserve, *corr.read(ensemble, RESERVE, original=False, labelled=True,
                                                   cache_key="reserve_65000_70000"), evidence, ensemble.near)
    reserve_control, reserve_transfer = playlist_metrics(old, reserve), playlist_metrics(new, reserve)
    reserve_route = actions(regressor.inplace_predict(frame))[chosen]
    reserve_diagnostic = {name: summarize(values, reserve["scenario"])["overall"] for name, values in
                          (("frozen", reserve_control), ("ungated", reserve_transfer),
                           ("selected", np.where(reserve_route[:, None], reserve_transfer, reserve_control)))}
    print(f"Logged reserve diagnostic without changing {chosen} | {monotonic() - started:.1f}s", flush=True)
    del reserve, old, new, frame

    validation = read_heads(args.reference / "validation.npz", VAL, ensemble.near)
    old, new, frame = candidates(validation, *corr.read(ensemble, VAL, original=True, labelled=True), evidence, ensemble.near)
    control, transferred = playlist_metrics(old, validation), playlist_metrics(new, validation)
    predicted = regressor.inplace_predict(frame)
    route = actions(predicted)[chosen]
    scores = {key: summarize(values, validation["scenario"]) for key, values in
              (("frozen", control), ("ungated", transferred), ("selected", np.where(route[:, None], transferred, control)))}
    if abs(scores["frozen"]["overall"]["score"] - EXPECTED) > 1e-10:
        raise ValueError("The archived wider-interest reference score changed.")
    np.savez_compressed(args.output / "validation_rankings.npz", rows=VAL, frozen_ids=old, ungated_ids=new,
                        selected_ids=np.where(route[:, None], new, old), transfer_enabled=route,
                        predicted_utility=predicted)
    result = {"paper": "https://arxiv.org/abs/2304.09061", "fixed_correction": STRENGTH, "minimum_shared_top50": MIN_SHARED,
              "feature_columns": FEATURES, "fit_rows": [60000, 60000 + FIT_END],
              "selection_rows": [60000 + FIT_END, 60000 + TUNE_END], "confirmation_rows": [60000 + TUNE_END, 65000],
              "reserve_rows_diagnostic_only": [65000, 70000], "reserve_diagnostic": reserve_diagnostic,
              "validation_rows": [0, 10000], "options": THRESHOLDS,
              "selection": tuning, "confirmation": confirmation, "dev_preferred": screened, "selected": chosen,
              "validation": scores, "validation_gates_enabled": int(route.sum()),
              "validation_rankings_changed": int((route & np.any(old != new, axis=1)).sum()),
              "promoted": bool(chosen != "frozen" and scores["selected"]["overall"]["score"] > max(EXPECTED, args.promote_threshold)),
              "seconds": monotonic() - started}
    path = args.output / "metrics.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: values["overall"] for key, values in scores.items()}), flush=True)
    if args.submission and result["promoted"]:
        export(args, result, ensemble, corr, evidence, regressor)


def export(args, result, ensemble, corr, evidence, regressor):
    if not result["promoted"]:
        raise ValueError("Only a verified gain can be exported.")
    test = read_heads(args.reference / "test.npz", np.arange(7000), ensemble.near)
    expected_sha = json.loads((args.root / RECIPE).read_text())["submission_sha256"]
    if test["submission_sha256"].item() != expected_sha:
        raise ValueError("Official test heads differ from the incumbent CSV checksum.")
    catalog, playlists, _ = test_store(args.root, ensemble.base, args.threads)
    if not np.array_equal(test["playlist_ids"], playlists):
        raise ValueError("Official test playlist order changed during roster replay.")
    old, new, frame = candidates(test, *corr.read(ensemble, test["rows"], original=True, labelled=False), evidence, ensemble.near)
    route = actions(regressor.inplace_predict(frame))[result["selected"]]
    arranged = np.where(route[:, None], new, old)
    result["submission_sha256"] = write_submission(args.root, args.submission, ensemble.base, catalog, playlists, arranged)
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--submission", type=Path)
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--promote-threshold", type=float, default=EXPECTED)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if args.export_only:
        if not args.submission:
            parser.error("Provide an export destination with --export-only.")
        report = json.loads((args.output / "metrics.json").read_text())
        regressor = xgb.Booster(model_file=str(args.output / "gate.ubj"), params={"nthread": args.threads, "device": "cpu"})
        export(args, report, Ensemble(args.root, "wider-interest", args.threads), Corrections(args.root, args.cache),
               Evidence(args.root), regressor)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
