"""Blend frozen v3t3 with completed Thunder score sources on a disjoint holdout."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq

from audit_v3t3 import K, M, SCENARIOS, TAG, harmonic
from replay_v3t3 import (CANDIDATE_COUNT, EXTRAS, FEATURE_COUNT, MODEL_NAME, QUERY_COUNT, RANKER_HEAD,
                         candidate_matrix, complete_predictions, load_seed_arrays, prediction_range,
                         read_song_ids, valid_id, write_csv)


DEV_START, DEV_STOP = 50_000, 60_000
HEAD = 100
WEIGHTS = (0.0, 0.15, 0.25, 0.40, 0.60, 0.80)
SOURCE_NAMES = ("xenc3", "prf2", "runM", "sknn")
DISCOUNTS = 1 / np.log2(np.arange(2, K + 2))
IDEAL = np.r_[0.0, DISCOUNTS.cumsum()]


def mapped(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


@dataclass(frozen=True)
class Source:
    candidates: np.ndarray
    scores: np.ndarray
    order: np.ndarray | None = None

    def __post_init__(self):
        if (self.candidates.ndim != 2 or self.candidates.dtype.kind != "i"
                or self.scores.shape != self.candidates.shape or self.scores.dtype.kind != "f"
                or not len(self.candidates)):
            raise ValueError("Candidate and score arrays must have aligned playlist rows.")
        if self.order is not None:
            if (self.order.shape != self.candidates.shape or self.order.dtype.kind not in "iu"
                    or np.any(np.sort(self.order, axis=1) != np.arange(self.candidates.shape[1]))):
                raise ValueError("A saved source order does not match its candidate array.")

    def ordered(self, row):
        ids, values = self.candidates[row], self.scores[row]
        rank = self.order[row] if self.order is not None else np.argsort(-np.nan_to_num(values, nan=-np.inf))
        ids, values = ids[rank], values[rank]
        keep = (ids >= 0) & np.isfinite(values)
        ids, values = ids[keep], values[keep].astype(np.float64)
        if len(ids) != len(np.unique(ids)):
            raise ValueError(f"Source candidates contain duplicate track IDs in row {row}.")
        return ids, values


def saved_base(root, kind):
    feat = root / "feat"
    catalog = mapped(feat / f"{TAG}_{kind}_cand.npy")
    scores = mapped(feat / f"{TAG}_{kind}_pred.npy")
    order_path = root / "replay/v3t3_order.npz"
    order = None
    if order_path.is_file():
        with np.load(order_path, allow_pickle=False) as archive:
            order = archive["validation_order" if kind == "val" else "test_order"]
        if order.shape == scores.shape and order.dtype.kind in "iu" and order.min() >= 0 and order.max() < scores.shape[1]:
            ordered = np.take_along_axis(scores, order, axis=1)
            if np.any(ordered[:, 1:] > ordered[:, :-1]):
                raise ValueError("The archived validation order disagrees with the frozen booster scores.")
    return Source(catalog, scores, order)


def base_validation(root):
    return saved_base(root, "val")


def base_development(root, threads, batch):
    import xgboost as xgb

    feat = root / "feat"
    blocks = [mapped(feat / "v3_holdout_X.npy")]
    names = json.loads((feat / "v3_features.json").read_text(encoding="utf-8"))
    for name in EXTRAS:
        block = mapped(feat / f"v3_holdout_{name}.npy")
        features = json.loads((feat / f"v3_{name}_features.json").read_text(encoding="utf-8"))
        if block.ndim != 3 or block.shape[2] != len(features):
            raise ValueError(f"Feature schema mismatch for v3 holdout block {name}.")
        blocks.append(block)
        names += features
    candidates = mapped(feat / "v3_holdout_cand.npy")
    if (len(names) != FEATURE_COUNT or len(set(names)) != FEATURE_COUNT
            or sum(block.shape[2] for block in blocks) != FEATURE_COUNT
            or candidates.shape != (110_000, CANDIDATE_COUNT)
            or any(block.ndim != 3 or block.shape[0] < DEV_STOP or block.shape[1] != CANDIDATE_COUNT for block in blocks)):
        raise ValueError("The preserved feature blocks do not cover the independent v3t3 development windows.")
    booster = xgb.Booster(model_file=str(feat / MODEL_NAME), params={"nthread": threads, "device": "cpu"})
    booster.set_param({"nthread": threads, "device": "cpu"})
    rounds = prediction_range(booster, names)
    dev_ids = np.empty((M, RANKER_HEAD), dtype=np.int32)
    dev_scores = np.empty((M, RANKER_HEAD), dtype=np.float32)
    feature = names.index("xenc2_z")
    for start in range(DEV_START, DEV_STOP, batch):
        end = min(start + batch, DEV_STOP)
        rows, ordered = candidate_matrix(blocks, start, end, names, feature)
        selected = np.take_along_axis(candidates[start:end], ordered, axis=1)
        scores = booster.predict(xgb.DMatrix(rows, feature_names=names, nthread=threads), iteration_range=rounds)
        dev_ids[start - DEV_START:end - DEV_START] = selected
        dev_scores[start - DEV_START:end - DEV_START] = scores.reshape(selected.shape)
    return Source(dev_ids, dev_scores)


def verify_subset(base, raw):
    for row, (filtered, full) in enumerate(zip(base.candidates, raw.candidates, strict=True)):
        if not np.isin(filtered[filtered >= 0], full).all():
            raise ValueError(f"Frozen booster candidate IDs do not align with the raw v3 slate in row {row}.")


def xenc3_source(root):
    xenc, feat = root / "xenc", root / "feat"
    raw = mapped(feat / "v3_holdout_cand.npy")
    logits = np.zeros((M, CANDIDATE_COUNT), dtype=np.float32)
    folds, test_folds = [], []
    for fold in range(5):
        prefix = xenc / f"v3_x3a_f{fold}of5_s0"
        val = prefix.with_name(prefix.name + "_val.npy")
        if val.is_file():
            values = mapped(val)
            if values.shape != logits.shape or not np.array_equal(np.isfinite(values), raw[:M] >= 0):
                raise ValueError(f"Cross-encoder fold {fold} does not align with the v3 validation candidates.")
            logits += values
            folds.append(fold)
            if prefix.with_name(prefix.name + "_test.npy").is_file():
                test_folds.append(fold)
    if not folds:
        raise FileNotFoundError("No completed x3a validation score arrays were found.")
    dev = mapped(xenc / "v3_x3a_f2of5_s0_oof.npy")
    if dev.shape != (20_000, CANDIDATE_COUNT) or not np.array_equal(np.isfinite(dev[:M]), raw[DEV_START:DEV_STOP] >= 0):
        raise ValueError("The x3a fold-2 score array does not cover the independent development window.")
    if raw.shape != (110_000, CANDIDATE_COUNT):
        raise ValueError("The frozen raw v3 slate must contain 110,000 playlist rows.")
    return Source(raw[DEV_START:DEV_STOP], dev[:M]), Source(raw[:M], logits / len(folds)), {
        "validation_folds": folds, "available_test_folds": test_folds,
        "development_fold": 2, "complete": len(folds) == 5,
    }


def source_lists(root, name):
    if name == "runM":
        ids_path, scores_path = (root / f"nn/out_mm/holdout_{suffix}.npy" for suffix in ("ix", "sc"))
    else:
        ids_path, scores_path = (root / f"src/{name}_holdout_{suffix}.npy" for suffix in ("ix", "sc"))
    if ids_path.is_file() and scores_path.is_file():
        ids, scores = mapped(ids_path), mapped(scores_path)
        return Source(ids[DEV_START:DEV_STOP], scores[DEV_START:DEV_STOP]), Source(ids[:M], scores[:M]), {
            "path": str(ids_path.relative_to(root)),
        }
    if name == "runM":
        raise FileNotFoundError(ids_path)
    block_path = root / f"feat/v3_holdout_{name}.npy"
    schema = json.loads((root / f"feat/v3_{name}_features.json").read_text(encoding="utf-8"))
    block = mapped(block_path)
    ids = mapped(root / "feat/v3_holdout_cand.npy")
    if block.shape != (*ids.shape, len(schema)):
        raise ValueError(f"The preserved {name} block does not cover the v3 candidate rows.")
    scores = block[:, :, schema.index(f"{name}_sc")]
    return Source(ids[DEV_START:DEV_STOP], scores[DEV_START:DEV_STOP]), Source(ids[:M], scores[:M]), {
        "path": str(block_path.relative_to(root)),
    }


def head_scores(values):
    if not len(values):
        return values
    span = values[0] - values[min(K, len(values)) - 1]
    if span <= 1e-8:
        span = values[0] - values[-1]
    return ((values - values[-1]) / span if span > 1e-8 else
            (len(values) - np.arange(len(values))) / len(values))


def pair_head(base, other):
    base_ids, base_scores = base
    other_ids, other_scores = other
    ids, positions = np.unique(np.r_[base_ids[:HEAD], other_ids[:HEAD]], return_inverse=True)
    first, second = np.split(positions, (min(HEAD, len(base_ids)),))
    left, right = np.zeros(len(ids)), np.zeros(len(ids))
    left[first], right[second] = head_scores(base_scores[:HEAD]), head_scores(other_scores[:HEAD])
    precedence = np.full(len(ids), HEAD * 2, dtype=np.int32)
    precedence[second] = HEAD + np.arange(len(second))
    precedence[first] = np.arange(len(first))
    return ids, left, right, precedence


def summarize(result, scenarios):
    metrics = {}
    ndcg = recall = 0.
    for index, (name, share) in enumerate(SCENARIOS.items()):
        subset = result[scenarios == index]
        if not len(subset):
            raise ValueError(f"Evaluation is missing scenario {name}.")
        n, r = map(float, subset.mean(axis=0))
        ndcg += share / 7000 * n
        recall += share / 7000 * r
        metrics[name] = {"playlists": len(subset), "ndcg_at_50": n, "recall_at_50": r, "score": harmonic(n, r)}
    metrics["overall"] = {"playlists": len(result), "ndcg_at_50": ndcg, "recall_at_50": recall,
                          "score": harmonic(ndcg, recall)}
    return metrics


def blend_ranks(pair, base, other, weight):
    if not weight or not len(other):
        return base[:K]
    if weight == 1:
        return other[:K]
    ids, left, right, priority = pair
    order = np.lexsort((ids, priority, -((1 - weight) * left + weight * right)))[:K]
    return ids[order]


def evaluate(base, branch, masks, start, strengths):
    if len(base.candidates) != M or len(branch.candidates) != M:
        raise ValueError("Scoring requires a complete 10,000-playlist window for both sources.")
    results = {weight: np.empty((M, 2), dtype=np.float64) for weight in strengths}
    for row in range(M):
        base_ids, base_scores = base.ordered(row)
        source_ids, source_scores = branch.ordered(row)
        targets = masks["hid_idx"][masks["hid_ptr"][start + row]:masks["hid_ptr"][start + row + 1]]
        seeds = masks["seed_idx"][masks["seed_ptr"][start + row]:masks["seed_ptr"][start + row + 1]]
        valid = ~np.isin(source_ids, seeds)
        source_ids, source_scores = source_ids[valid], source_scores[valid]
        if not len(targets) or np.isin(base_ids[:K], seeds).any():
            raise ValueError(f"Frozen v3t3 scores no longer align with holdout row {start + row}.")
        pair = pair_head((base_ids, base_scores), (source_ids, source_scores))
        for weight in strengths:
            chosen = blend_ranks(pair, base_ids, source_ids, weight)
            hits = np.isin(chosen, targets)
            results[weight][row] = (DISCOUNTS[:len(hits)] @ hits / IDEAL[min(K, len(targets))], hits.sum() / len(targets))
    return {weight: summarize(result, masks["scenario"][start:start + M]) for weight, result in results.items()}


def run(args):
    root = args.root
    with np.load(root / "proc/holdout.npz", allow_pickle=False) as archive:
        masks = {name: archive[name] for name in ("scenario", "hid_idx", "hid_ptr", "seed_idx", "seed_ptr")}
    if (masks["scenario"].shape != (110_000,) or masks["hid_ptr"].shape != (110_001,)
            or masks["seed_ptr"].shape != (110_001,)):
        raise ValueError("The original split must contain 110,000 masks.")
    branches = {name: xenc3_source(root) if name == "xenc3" else source_lists(root, name) for name in args.source}
    started = monotonic()
    base = base_development(root, args.threads, args.batch)
    if "xenc3" in branches:
        verify_subset(base, branches["xenc3"][0])
    print(f"Scored the independent frozen-booster window in {monotonic() - started:.1f}s", flush=True)
    development = {name: evaluate(base, dev, masks, DEV_START, WEIGHTS) for name, (dev, _, _) in branches.items()}
    weights = {name: max(trials, key=lambda weight: (trials[weight]["overall"]["score"], -weight))
               for name, trials in development.items()}
    selected = max(weights, key=lambda name: (development[name][weights[name]]["overall"]["score"], -weights[name]))
    print(f"Independent development selected {selected} with weight {weights[selected]:.2f}", flush=True)

    validation_base = base_validation(root)
    if "xenc3" in branches:
        verify_subset(validation_base, branches["xenc3"][1])
    validation = {name: evaluate(validation_base, source, masks, 0, sorted({0.0, weights[name], 1.0}))
                  for name, (_, source, _) in branches.items()}
    baseline = validation[selected][0.0]["overall"]["score"]
    expected = json.loads((root / f"feat/{TAG}_r3_metrics.json").read_text(encoding="utf-8"))["score"]
    if not np.isclose(baseline, expected, rtol=0, atol=1e-12):
        raise ValueError(f"Expected frozen score {expected} but replay produced {baseline}. Use its archived tie order.")
    report = {"validation_window": [0, M], "development_window": [DEV_START, DEV_STOP],
              "scope": "Frozen v3t3 booster, separate retrieval score lists", "selected_source": selected,
              "selected_weight": weights[selected], "development": development, "validation": validation,
              "sources": {name: info for name, (_, _, info) in branches.items()}, "selected_validation": {
                  "base": baseline, "blend": validation[selected][weights[selected]]["overall"]["score"],
              }}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["selected_validation"], indent=2), flush=True)


def test_source(root, name, details):
    if name == "xenc3":
        raw = mapped(root / "feat/v3_test_cand.npy")
        folds = details["validation_folds"]
        logits = np.zeros((QUERY_COUNT, CANDIDATE_COUNT), dtype=np.float32)
        for fold in folds:
            values = mapped(root / f"xenc/v3_x3a_f{fold}of5_s0_test.npy")
            if values.shape != logits.shape or not np.array_equal(np.isfinite(values), raw >= 0):
                raise ValueError(f"The x3a test scores for fold {fold} do not match the test shortlist.")
            logits += values
        return Source(raw, logits / len(folds))
    origin = root / details["path"]
    path = origin.with_name(origin.name.replace("holdout", "test"))
    if origin.name.endswith("_ix.npy"):
        scores = path.with_name(path.name.replace("_ix.npy", "_sc.npy"))
        return Source(mapped(path), mapped(scores))
    schema = json.loads((root / f"feat/v3_{name}_features.json").read_text(encoding="utf-8"))
    ids = mapped(root / "feat/v3_test_cand.npy")
    block = mapped(path)
    if block.shape != (*ids.shape, len(schema)):
        raise ValueError(f"The {name} test block does not align with the v3 candidates.")
    return Source(ids, block[:, :, schema.index(f"{name}_sc")])


def export_policy(root, report_path, output):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    name, weight = report["selected_source"], report["selected_weight"]
    validation = report["selected_validation"]
    if (report["development_window"] != [DEV_START, DEV_STOP] or report["validation_window"] != [0, M]
            or name not in SOURCE_NAMES or weight not in WEIGHTS or not weight
            or validation["blend"] <= validation["base"]):
        raise ValueError("The supplied policy did not improve the independently evaluated frozen v3t3 score.")
    base, branch = saved_base(root, "test"), test_source(root, name, report["sources"][name])
    if len(base.candidates) != QUERY_COUNT or len(branch.candidates) != QUERY_COUNT:
        raise ValueError("Export needs the original 7,000-playlist test rows for both sources.")
    if name == "xenc3":
        verify_subset(base, branch)
    proc = root / "proc"
    catalog = pq.ParquetFile(proc / "track_ids.parquet")
    size = catalog.metadata.num_rows
    offsets, visible = load_seed_arrays(proc, size)
    playlist_ids = pq.read_table(proc / "test_meta.parquet", columns=["playlist_id"])["playlist_id"].to_pylist()
    if len(playlist_ids) != QUERY_COUNT or not all(map(valid_id, playlist_ids)) or len(set(playlist_ids)) != QUERY_COUNT:
        raise ValueError("The official playlist ID mapping is invalid.")
    tracks = np.full((QUERY_COUNT, K), -1, dtype=np.int32)
    for row in range(QUERY_COUNT):
        a, prior = base.ordered(row)
        b, scores = branch.ordered(row)
        keep = ~np.isin(b, visible[offsets[row]:offsets[row + 1]])
        b, scores = b[keep], scores[keep]
        ranked = blend_ranks(pair_head((a, prior), (b, scores)), a, b, weight)
        tracks[row, :len(ranked)] = ranked
    filled = complete_predictions(tracks, (offsets, visible), size, root / "feat/item_stats.npz")
    indices, reverse = np.unique(tracks, return_inverse=True)
    songs = read_song_ids(catalog, indices)
    if not all(map(valid_id, songs)):
        raise ValueError("The official song ID mapping is invalid.")
    digest = write_csv(output, playlist_ids, songs, reverse.reshape(tracks.shape), ())
    print(f"{output} | {tracks.size:,} predictions | {name} weight {weight:.2f} | {filled} fills | SHA-256 {digest}",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "dz")
    parser.add_argument("--source", choices=SOURCE_NAMES, nargs="+", default=["xenc3"])
    parser.add_argument("--output", type=Path, help="Validation report destination")
    parser.add_argument("--policy-report", type=Path, help="Export a previously inspected improving policy")
    parser.add_argument("--submission", type=Path, help="CSV destination for --policy-report")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.batch, args.threads) <= 0:
        parser.error("Use positive batch size and threads.")
    if args.policy_report is not None and args.submission is not None:
        export_policy(args.root, args.policy_report, args.submission)
    elif args.output is not None and args.policy_report is None and args.submission is None:
        run(args)
    else:
        parser.error("Use --output for validation or both --policy-report and --submission for export.")


if __name__ == "__main__":
    main()
