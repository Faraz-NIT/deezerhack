"""Compare exact Deezer metric swap weights to matched NDCG LambdaMART."""

import argparse
import ctypes as ct
import json
from pathlib import Path
from time import monotonic

import numpy as np
import xgboost as xgb

from bag_wider_interest import ANCHOR_MIX, select_rows
from cache_interest_width_heads import digest, replay_top50, update_manifest, write_panel
from directional_sequence_control import export, read_panel, score, validate_lists
from export_interest_union import load_near
from publish_bag_heads import FILES, csv_digest, replace_heads
from scenario_union import dense_blend, test_store
from tail_ceiling import WEIGHTS
from train_neural_union import HEAD, build, canonical
from train_union_scale import WideInterestStore


FIT_WINDOWS = ((10_000, 50_000), (80_000, 110_000))
DEVELOPMENT = (62_000, 63_500, 65_000)
SOURCE = Path("experiment_parallel/research_next/multiinterest/ablation/model.ubj")
SEED = 29303
ARMS = ("ndcg_matched", "harmonic", "ndcg_native")
MIXES = (.05, .15, .30, .50)


class SwapObjective:
    def __init__(self, library, labels, offsets, hidden, weights, threads, harmonic):
        self.native = ct.CDLL(str(library.resolve()))
        self.run = self.native.rank_swap_gradients
        array = np.ctypeslib.ndpointer
        f32, f64, i32, i64, u8 = (array(dtype=dtype, ndim=1, flags="C_CONTIGUOUS")
                                    for dtype in (np.float32, np.float64, np.int32, np.int64, np.uint8))
        self.run.argtypes = [f32, u8, i64, i32, f64, ct.c_int, ct.c_int, ct.c_uint32, ct.c_bool,
                              i32, f64, f32, f32, f64]
        self.run.restype = None
        self.labels = labels
        self.offsets = offsets
        self.hidden = hidden
        self.weights = weights
        self.threads = threads
        self.harmonic = harmonic
        self.iteration = 0
        self.rank = np.empty(len(labels), dtype=np.int32)
        self.contributions = np.empty(2 * len(hidden), dtype=np.float64)
        self.gradient = np.empty(len(labels), dtype=np.float32)
        self.hessian = np.empty(len(labels), dtype=np.float32)
        self.current = np.empty(3, dtype=np.float64)
        self.history = []

    def __call__(self, prediction, _matrix):
        flat = np.ascontiguousarray(prediction.reshape(-1), dtype=np.float32)
        if len(flat) != len(self.labels):
            raise ValueError("The custom objective received mismatched ranking margins.")
        self.run(flat, self.labels, self.offsets, self.hidden, self.weights, len(self.hidden), self.threads,
                 SEED + self.iteration, self.harmonic, self.rank, self.contributions, self.gradient,
                 self.hessian, self.current)
        self.iteration += 1
        self.history.append(self.current.tolist())
        if self.iteration == 1 or self.iteration % 20 == 0:
            if (not np.isfinite(self.current).all() or not np.isfinite(self.gradient).all()
                    or not np.isfinite(self.hessian).all() or self.hessian.max() <= 0):
                raise ValueError("The sampled swap objective returned invalid gradients.")
            print(f"{'harmonic' if self.harmonic else 'ndcg_matched'} round {self.iteration}: "
                  f"training score {self.current[2]:.6f}", flush=True)
        return self.gradient.reshape(prediction.shape), self.hessian.reshape(prediction.shape)


def shortlist(store, source, rows, width, *, targets=False, catalog_limit=None):
    frame, ids, truth, offsets = build(store, rows, targets=targets)
    prior = source.inplace_predict(frame, iteration_range=(0, 48), predict_type="margin")
    selected = []
    for tracks, start, stop in zip(ids, offsets[:-1], offsets[1:], strict=True):
        order = np.argsort(-prior[start:stop], kind="stable")
        if catalog_limit is not None:
            order = order[tracks[order] < catalog_limit]
        selected.append(start + order[:width])
    indices = np.concatenate(selected)
    kept = [tracks[choice - offsets[i]] for i, (tracks, choice) in enumerate(zip(ids, selected, strict=True))]
    ptr = np.r_[0, np.cumsum([len(choice) for choice in selected])]
    return frame[indices], kept, truth[indices] if targets else None, ptr, prior[indices]


def prepare(store, source, rows, width):
    count = len(rows) * width
    features = np.empty((count, 52), dtype=np.float32)
    labels = np.empty(count, dtype=np.uint8)
    margin = np.empty(count, dtype=np.float32)
    offsets = np.empty(len(rows) + 1, dtype=np.int64)
    hidden = np.empty(len(rows), dtype=np.int32)
    used = 0
    started = monotonic()
    for start in range(0, len(rows), 600):
        block = rows[start:start + 600]
        frame, _, truth, ptr, prior = shortlist(store, source, block, width, targets=True)
        end = used + len(frame)
        features[used:end] = frame
        labels[used:end] = truth
        margin[used:end] = prior
        offsets[start:start + len(block)] = used + ptr[:-1]
        hidden[start:start + len(block)] = [len(store.truth(row)) for row in block]
        used = end
        if (start // 600 + 1) % 5 == 0:
            print(f"Prepared {start + len(block):,}/{len(rows):,} queries in {monotonic() - started:.0f}s", flush=True)
    offsets[-1] = used
    if hidden.min() < 1 or np.min(np.diff(offsets)) < 50:
        raise ValueError("A training group has an empty truth or fewer than 50 candidates.")
    return features[:used], labels[:used], margin[:used], offsets, hidden


def fit(args, store, source):
    started = monotonic()
    pool = np.concatenate([np.arange(start, stop) for start, stop in FIT_WINDOWS])
    rows = np.sort(np.random.default_rng(SEED).choice(pool, args.fit, replace=False))
    features, labels, margins, offsets, hidden = prepare(store, source, rows, args.width)
    scenario = store.masks["scenario"][rows]
    counts = np.bincount(scenario, minlength=len(WEIGHTS))
    if not np.all(counts):
        raise ValueError("All six challenge scenarios must be represented in the fit.")
    weights = np.ascontiguousarray((WEIGHTS / counts)[scenario])
    qid = np.repeat(np.arange(len(rows), dtype=np.int32), np.diff(offsets))
    matrix = xgb.QuantileDMatrix(features, label=labels, qid=qid, weight=weights * len(rows),
                                 base_margin=margins, max_bin=64, nthread=args.threads)
    del features, margins, qid
    print(f"Prepared matrix for {matrix.num_row():,} candidates in {monotonic() - started:.0f}s", flush=True)
    params = dict(tree_method="hist", device=args.device, objective="rank:ndcg", eta=.075, max_depth=5,
                  max_bin=64, min_child_weight=12, reg_lambda=6., subsample=.90, colsample_bytree=.87,
                  nthread=args.threads, seed=SEED, base_score=0., boost_from_average=0,
                  lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=50)
    history = {}
    models = {}
    for arm in ARMS:
        objective = None if arm == "ndcg_native" else SwapObjective(
            args.library, labels, offsets, hidden, weights, args.threads, arm == "harmonic")
        model = xgb.train(params, matrix, num_boost_round=args.rounds, obj=objective)
        model.set_param({"device": "cpu", "nthread": args.threads})
        model.save_model(args.output / f"{arm}.ubj")
        models[arm] = model
        if objective is not None:
            history[arm] = objective.history
        print(f"Saved {arm} checkpoint at {monotonic() - started:.0f}s elapsed", flush=True)
    recipe = {"queries": len(rows), "windows": FIT_WINDOWS, "anchor_rows": [50_000, 56_000],
              "candidates": matrix.num_row(), "scenario_counts": counts.tolist(), "features": 52,
              "anchor_model": str(SOURCE), "anchor_trees": 48, "fit_rows_seed": SEED, "rounds": args.rounds,
              "cutoff": 50, "width": args.width, "tree_params": params, "native_history": history,
              "matched_sampling": {"ranks": [[1, 25], [26, 50], [51, 100], [101, args.width]],
                                   "positives_and_negatives_per_band": [5, 5, 4, 2],
                                   "normalization": "Official scenario prevalence and full unique hidden-set size"},
              "seconds": monotonic() - started}
    update_manifest(args.output / "training.json", recipe)
    return models, recipe


def booster_scores(model, frame, prior, _offsets):
    return model.inplace_predict(frame, base_margin=prior, predict_type="margin")


def ranks(store, source, models, panel, near, plans, *, original, heads=None, catalog_limit=None,
          predict=booster_scores):
    rows = panel["rows"]
    result = np.empty((len(plans), len(rows), 50), dtype=np.int32)
    arms = {arm for arm, strength in plans if strength}
    for start in range(0, len(rows), 256):
        block = rows[start:start + 256]
        frame, tracks, _, ptr, prior = shortlist(store, source, block, models["width"], catalog_limit=catalog_limit)
        learned = {arm: predict(models[arm], frame, prior, ptr) for arm in arms}
        for j, row in enumerate(block):
            i = start + j
            seeds = store.seeds(row)
            base = store.base(row, store.ranked(row, seeds), seeds, original)
            if catalog_limit is not None:
                keep = base[0] < catalog_limit
                base = base[0][keep], base[1][keep]
            bounds = slice(ptr[j], ptr[j + 1])
            variants = {arm: dense_blend(base, canonical(tracks[j], values[bounds], seeds, HEAD), ANCHOR_MIX)
                        for arm, values in learned.items()}
            length = panel["lengths"][i]
            parent = panel["ids"][i, :length], panel["scores"][i, :length]
            valid = panel["near_ids"][i] >= 0
            if catalog_limit is not None:
                valid &= panel["near_ids"][i] < catalog_limit
            weight = panel["near_weights"][i]
            for k, (arm, strength) in enumerate(plans):
                if not strength:
                    result[k, i] = panel["final_ids"][i]
                    continue
                ids, values = dense_blend(parent, variants[arm], strength)
                if heads is not None:
                    heads.append((ids, values))
                if weight:
                    ids = near.rank_candidates(ids, values, panel["near_ids"][i, valid], panel["near_scores"][i, valid], [weight])[0]
                result[k, i] = ids[:50]
        if start and (start // 256 + 1) % 10 == 0:
            print(f"Scored {min(start + len(block), len(rows)):,}/{len(rows):,} ranking groups", flush=True)
    return result


def metric_values(panel, predictions):
    ptr = panel["hid_ptr"]
    positions = np.arange(50)
    discount = 1 / np.log2(2 + positions)
    ideal = np.r_[0, np.cumsum(discount)]
    values = np.empty((len(predictions), 2), dtype=np.float64)
    for i, pred in enumerate(predictions):
        hidden = np.unique(panel["hid_idx"][ptr[i]:ptr[i + 1]])
        hits = np.isin(pred, hidden)
        values[i] = hits @ discount / ideal[min(len(hidden), 50)], hits.sum() / len(hidden)
    return values


def paired_interval(panel, reference, alternative):
    a = metric_values(panel, reference)
    b = metric_values(panel, alternative)
    rng = np.random.default_rng(SEED)
    base = np.zeros((1000, 2), dtype=np.float64)
    delta = np.zeros_like(base)
    for label, weight in enumerate(WEIGHTS):
        rows = np.flatnonzero(panel["scenario"] == label)
        for start in range(0, len(base), 50):
            chosen = rng.choice(rows, size=(50, len(rows)))
            base[start:start + 50] += weight * a[chosen].mean(axis=1)
            delta[start:start + 50] += weight * (b[chosen] - a[chosen]).mean(axis=1)
    def harmonic(arr):
        return 2 * arr[:, 0] * arr[:, 1] / arr.sum(axis=1)
    return np.quantile(harmonic(base + delta) - harmonic(base), [.025, .5, .975]).tolist()


def publish(args, store, source, models, near, report, selected):
    args.successor.mkdir(parents=True, exist_ok=False)
    parent_manifest = args.heads / "manifest.json"
    score_expected = report["validation"][selected[0]]["overall"]["score"]
    manifest = {"schema_version": 1, "parent_manifest": str(parent_manifest),
                "parent_manifest_sha256": digest(parent_manifest), "recipe": str(args.output / "metrics.json"),
                "selected": selected, "validation_score": score_expected, "attention_gate_fit_rows": [60_000, 62_000],
                "selection_rows": list(DEVELOPMENT[:2]), "confirmation_rows": list(DEVELOPMENT[1:]),
                "test_sha256": report["submission_sha256"], "sparse_actions": "exact frozen parent actions",
                "models": {str(path): digest(path) for path in (args.output / f"{selected[0]}.ubj", args.root / SOURCE)},
                "files": {}, "complete": False}
    for name in FILES:
        panel = read_panel(args.heads / name)
        is_test = name == "test.npz"
        if is_test:
            catalog, playlists, _ = test_store(args.root, store, args.threads)
            if not np.array_equal(panel["playlist_ids"], playlists):
                raise ValueError("Official test playlist IDs changed during publication.")
        heads = []
        final = ranks(store, source, models, panel, near, (selected,), original=is_test or name == "validation.npz", heads=heads)[0]
        validate_lists(panel, final)
        replace_heads(panel, heads, final)
        if is_test:
            expected = manifest["test_sha256"]
            if csv_digest(catalog, playlists, final) != expected:
                raise ValueError("The published test ranks disagree with the verified CSV digest.")
            panel["submission_sha256"] = np.asarray(expected)
        path = args.successor / name
        replay = write_panel(path, panel, near, None if is_test else store, score_expected if name == "validation.npz" else None)
        manifest["files"][name] = {"rows": [int(panel["rows"][0]), int(panel["rows"][-1]) + 1], "sha256": digest(path),
                                   "score": replay, "mode": "test" if is_test else "labelled"}
        if name.startswith("reserve_"):
            manifest["files"][name]["selection_allowed"] = False
        update_manifest(args.successor / "manifest.json", manifest)
        print(f"Verified successor {name}", flush=True)
        if is_test:
            store = WideInterestStore(args.root)
    manifest["complete"] = True
    update_manifest(args.successor / "manifest.json", manifest)


def run(args):
    started = monotonic()
    near = load_near(args.root)
    dev = select_rows(read_panel(args.heads / "development_60000_65000.npz"), DEVELOPMENT[0], DEVELOPMENT[2])
    fixed = read_panel(args.heads / "validation.npz")
    for panel in (dev, fixed):
        if not np.array_equal(replay_top50(panel, near), panel["final_ids"]):
            raise ValueError("The parent head does not reproduce its frozen ranks.")
    parent = score(fixed, fixed["final_ids"])
    if abs(parent["overall"]["score"] - args.parent_score) > 1e-12:
        raise ValueError("The parent fixed score changed.")
    store = WideInterestStore(args.root)
    source = xgb.Booster(model_file=str(args.root / SOURCE), params={"device": "cpu", "nthread": args.threads})
    if args.resume_fit:
        recipe = json.loads((args.output / "training.json").read_text())
        models = {arm: xgb.Booster(model_file=str(args.output / f"{arm}.ubj"),
                                   params={"device": "cpu", "nthread": args.threads}) for arm in ARMS}
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        models, recipe = fit(args, store, source)
    models["width"] = recipe["width"]
    choices = (("parent", 0.), *((arm, strength) for arm in ARMS for strength in MIXES))
    ranked = ranks(store, source, models, dev, near, choices, original=False)
    first = dev["rows"] < DEVELOPMENT[1]
    metrics = {plan: [score(dev, ids, part)["overall"] for part in (first, ~first)]
               for plan, ids in zip(choices, ranked, strict=True)}
    selected = max(choices[1:], key=lambda plan: (metrics[plan][0]["score"], -plan[1]))
    reference = metrics[choices[0]]
    confirmed = all(gain["score"] > base["score"] for gain, base in zip(metrics[selected], reference, strict=True))
    print(f"Development selected {selected}; positive on both development splits: {confirmed}", flush=True)
    comparisons = (choices[0], *((arm, selected[1]) for arm in ARMS))
    rank_fixed = ranks(store, source, models, fixed, near, comparisons, original=True)
    for prediction in rank_fixed:
        validate_lists(fixed, prediction)
    validation = {arm: score(fixed, ids) for (arm, _), ids in zip(comparisons, rank_fixed, strict=True)}
    interval = {arm: paired_interval(fixed, rank_fixed[0], ids)
                for (arm, _), ids in zip(comparisons[1:], rank_fixed[1:], strict=True)}
    interval["harmonic_minus_matched_ndcg"] = paired_interval(fixed, rank_fixed[1], rank_fixed[2])
    winner = validation[selected[0]]["overall"]["score"]
    promote = confirmed and winner > max(v["overall"]["score"] for arm, v in validation.items() if arm != selected[0])
    report = {"parent_score": args.parent_score, "parent_heads": str(args.heads), "training": recipe,
              "selection_rows": list(DEVELOPMENT[:2]), "confirmation_rows": list(DEVELOPMENT[1:]),
              "development": {str(plan): metrics[plan] for plan in choices}, "selected": selected, "confirmed": confirmed,
              "validation": validation, "paired_score_delta_bootstrap": interval, "promoted": promote,
              "split_note": "Both development windows are independent of challenger fit. Earlier ancestry has selected on these windows.",
              "seconds": monotonic() - started}
    path = args.output / "metrics.json"
    update_manifest(path, report)
    np.savez_compressed(args.output / "validation_top50.npz", rows=fixed["rows"],
                        **{arm: ids for (arm, _), ids in zip(comparisons, rank_fixed, strict=True)})
    print(json.dumps({arm: result["overall"] for arm, result in validation.items()}), flush=True)
    if promote:
        test = read_panel(args.heads / "test.npz")
        _, playlists, _ = test_store(args.root, store, args.threads)
        if not np.array_equal(test["playlist_ids"], playlists):
            raise ValueError("Official test playlist IDs do not match the parent cache.")
        prediction = ranks(store, source, models, test, near, (selected,), original=True)[0]
        validate_lists(test, prediction)
        report["submission_sha256"] = export(args.root, args.output / "submission.csv", test, prediction)
        update_manifest(path, report)
        if args.successor is not None:
            publish(args, WideInterestStore(args.root), source, models, near, report, selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--heads", type=Path, required=True)
    parser.add_argument("--parent-score", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--successor", type=Path)
    parser.add_argument("--resume-fit", action="store_true")
    parser.add_argument("--fit", type=int, default=18_000)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--rounds", type=int, default=80)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if not (1000 <= args.fit <= 70_000 and 101 <= args.width <= 300 and args.rounds > 0):
        parser.error("Invalid candidate width, number of fit groups or tree rounds")
    run(args)


if __name__ == "__main__":
    main()
