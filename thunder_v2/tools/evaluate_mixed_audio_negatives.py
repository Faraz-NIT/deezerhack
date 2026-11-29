"""Compare matched audio samplers and learn a candidate fusion ranker on the exact gate winner."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import xgboost as xgb

from evaluate_xmodal_audio_retrieval import equal_width, stable_unique
from near_duplicate_retrieval import rank_candidates
from replay_v3t3 import complete_predictions, read_song_ids, valid_id, write_csv
from tail_ceiling import DISCOUNT, IDEAL, SCENARIOS, WEIGHTS, load, summarize
from train_mixed_audio_negatives import ARMS, DEV, EVAL_ROWS, RESERVE, SOURCE, VAL, VIEWS


EXPECTED = .22753985597808288
MODES = tuple(f"{arm}_{view}" for arm in ARMS for view in VIEWS)
BINS = ("zero", "1–9", "10–99", "100–999", "1000+")
BIN_CUT = (1, 10, 100, 1000)
STRENGTH = (0., .06, .12, .20, .30, .45)
FIT_END, TUNE_END = 2000, 3500
WIDTH = 120
FEATURES = ("incumbent_score", "incumbent_rank", "popularity", "has_audio", "has_collab", "scenario",
            "near_weight", "near_confidence", "incumbent_top50", "shared_artist", "shared_album",
            *(f"{mode}_{feature}" for mode in MODES for feature in ("relative_score", "rank", "raw_score")))


class Source:
    def __init__(self, root):
        with load(root, "feat/item_stats.npz") as data:
            self.count = data["cnt"]
        self.audio = load(root, "proc/audio_has.npy")
        self.collab = load(root, "proc/collab_scale.npy") > 0
        self.artist = load(root, "proc/track_artist.npy")
        self.album = load(root, "proc/track_album.npy")
        self.primary = tuple(load(root, key) for key in ("feat/v3_holdout_cand.npy", "nn/out_v2/holdout_ix.npy",
                                                        "nn/out_mm/holdout_ix.npy", "nn/out_mm/tail_holdout_ix.npy"))


def cache(path, rows):
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data["rows"], rows):
            raise ValueError(f"The shared exact winner is not row-aligned for {path}.")
        return {name: data[name] for name in data.files}


def read_sources(path, rows=EVAL_ROWS, filename="candidates.npz"):
    output = {}
    for arm in ARMS:
        with np.load(path / arm / filename, allow_pickle=False) as data:
            if not np.array_equal(data["rows"], rows):
                raise ValueError(f"The source {arm} does not cover the benchmark masks.")
            for view in VIEWS:
                ids, scores = data[view + "_ids"], data[view + "_scores"]
                if ids.shape != scores.shape or len(ids) != len(rows) or ids.shape[1] < WIDTH:
                    raise ValueError(f"Unexpected candidate shape {arm}/{view}.")
                output[f"{arm}_{view}"] = (ids[:, :WIDTH], scores[:, :WIDTH])
    return output


def actual_metrics(top, truth):
    top = top[:50]
    hits = np.isin(top, truth)
    return hits @ DISCOUNT[:len(hits)] / IDEAL[min(len(truth), 50)], hits.sum() / len(truth)


def clipped_rank(ids, scores):
    keep = (ids >= 0) & np.isfinite(scores)
    ids, scores = ids[keep], scores[keep]
    first = np.sort(np.unique(ids, return_index=True)[1])
    return ids[first], scores[first]


def features(source, panel, i, modes, offset):
    length = panel["lengths"][i]
    anchor, baseline = panel["ids"][i, :length], panel["scores"][i, :length]
    a, b = panel["seed_ptr"][i:i+2]
    seeds = panel["seed_idx"][a:b]
    outputs = [clipped_rank(ids[offset], logits[offset]) for ids, logits in modes.values()]
    if any(np.isin(ids, seeds).any() for ids, _ in outputs):
        raise ValueError(f"A new retriever leaked a visible seed at {panel['rows'][i]}.")
    candidates, location = np.unique(np.concatenate([anchor, *[ids for ids, _ in outputs]]), return_inverse=True)
    matrix = np.full((len(candidates), len(FEATURES)), np.nan, dtype=np.float32)
    score_ref = np.full(len(candidates), baseline[min(length - 1, 83)], dtype=np.float64)
    base_position = location[:length]
    score_ref[base_position] = baseline
    scale = max(baseline[0] - baseline[49], 1e-4)
    matrix[base_position, 0] = (baseline - baseline[49]) / scale
    matrix[base_position, 1] = np.log1p(np.arange(length))
    matrix[:, 2] = np.log1p(source.count[candidates])
    matrix[:, 3] = source.audio[candidates]
    matrix[:, 4] = source.collab[candidates]
    matrix[:, 5] = panel["scenario"][i]
    matrix[:, 6] = panel["near_weights"][i]
    matrix[:, 7] = panel["near_confidence"][i]
    matrix[:, 8] = np.isin(candidates, panel["final_ids"][i])
    for col, groups in ((9, source.artist), (10, source.album)):
        seen_groups = groups[seeds]
        matrix[:, col] = np.isin(groups[candidates], seen_groups[seen_groups >= 0])
    start = length
    for j, (ids, scores) in enumerate(outputs):
        if not len(ids):
            continue
        sub = location[start:start+len(ids)]
        span = max(scores[0] - scores[-1], .05)
        matrix[sub, 11 + 3*j:14 + 3*j] = np.column_stack(((scores - scores[-1]) / span, np.log1p(np.arange(len(ids))), scores))
        start += len(ids)
    priority = np.full(len(candidates), len(candidates), dtype=np.int32)
    priority[base_position] = np.arange(length)
    return candidates, score_ref, scale, priority, matrix, outputs


def training(source, panel, modes):
    x, y, groups = [], [], []
    for i in range(FIT_END):
        ids, _, _, _, frame, _ = features(source, panel, i, modes, i)
        lo, hi = panel["hid_ptr"][i:i+2]
        x.append(frame)
        y.append(np.isin(ids, panel["hid_idx"][lo:hi]))
        groups.append(len(ids))
    return np.concatenate(x), np.concatenate(y), np.asarray(groups, dtype=np.int32)


def rerank(panel, i, ids, original, scale, priority, relative, weight):
    if not weight:
        return panel["final_ids"][i]
    scores = original + weight * scale * relative
    order = np.lexsort((ids, priority, -scores))
    track, ranked = ids[order], scores[order]
    near_weight = panel["near_weights"][i]
    if near_weight:
        near = panel["near_ids"][i]
        valid = near >= 0
        return rank_candidates(track, ranked, near[valid], panel["near_scores"][i, valid], [near_weight])[0]
    return track[:50]


def evaluate(source, panel, modes, model, first, strengths, *, detailed):
    scenarios = panel["scenario"]
    n = len(scenarios)
    rows = panel["rows"]
    labelled = "hid_ptr" in panel
    if detailed and not labelled:
        raise ValueError("Candidate novelty diagnostics require a labelled split.")
    value = np.zeros((len(strengths), n, 2), dtype=np.float64)
    ranked = np.empty((len(strengths), n, 50), dtype=np.int32)
    keys = tuple(modes)
    methods = ("frozen_BC", *keys)
    diagnostic = {mode: np.zeros((n, 2)) for mode in methods} if detailed else {}
    oracles = {mode: np.zeros((n, 2)) for mode in ("reference", *(f"{k}_{k2}" for k in keys for k2 in ("additive", "equal_width")))} if detailed else {}
    bins = {name: {"emitted": np.zeros(len(BINS), dtype=np.int64), "hit": np.zeros(len(BINS), dtype=np.int64),
                   "novel120": np.zeros(len(BINS), dtype=np.int64)} for name in methods} if detailed else {}
    targets = np.zeros(len(BINS), dtype=np.int64)

    def count(items):
        return np.bincount(np.searchsorted(BIN_CUT, source.count[items], side="right"), minlength=len(BINS))

    for lo in range(0, n, 128):
        window = range(lo, min(lo+128, n))
        data = [features(source, panel, i, modes, first+i) for i in window]
        frame = np.concatenate([row[4] for row in data])
        prediction = model.inplace_predict(frame)
        cursor = 0
        for i, row in zip(window, data, strict=True):
            ids, original, scale, priority, _, outputs = row
            if labelled:
                left, right = panel["hid_ptr"][i:i+2]
                truth = np.unique(panel["hid_idx"][left:right])
            raw = prediction[cursor:cursor + len(ids)].astype(np.float64)
            cursor += len(ids)
            known = priority < 50
            spread = max(float(np.percentile(raw, 90) - np.percentile(raw, 10)), .1)
            relative = np.clip((raw - np.median(raw[known])) / spread, -2.5, 2.5)
            a, b = panel["seed_ptr"][i:i+2]
            seeds = panel["seed_idx"][a:b]
            for j, strength in enumerate(strengths):
                top = rerank(panel, i, ids, original, scale, priority, relative, strength)
                if len(np.unique(top)) != 50 or np.isin(top, seeds).any():
                    raise ValueError("Mixed-negative fusion returned invalid predictions.")
                ranked[j, i] = top
                if labelled:
                    value[j, i] = actual_metrics(top, truth)
            if not detailed:
                continue
            targets += count(truth)
            source_row = rows[i]
            near = panel["near_ids"][i]
            anchored = stable_unique(np.r_[source.primary[0][source_row], near, panel["ids"][i]])
            tail = stable_unique(np.concatenate([layer[source_row] for layer in source.primary[1:]]))
            tail = tail[~np.isin(tail, anchored)]
            incumbent = np.r_[anchored, tail]
            denominator = IDEAL[min(len(truth), 50)]

            def candidate_score(pool):
                hits = min(50, np.isin(truth, pool).sum())
                return IDEAL[hits] / denominator, hits / len(truth)

            oracles["reference"][i] = candidate_score(incumbent)
            output = [("frozen_BC", stable_unique(source.primary[1][source_row])),
                      *((mode, retrieved[0]) for mode, retrieved in zip(keys, outputs, strict=True))]
            for mode, candidates in output:
                top = candidates[:50]
                diagnostic[mode][i] = actual_metrics(top, truth)
                bins[mode]["emitted"] += count(top)
                bins[mode]["hit"] += count(truth[np.isin(truth, top)])
                novel = truth[np.isin(truth, candidates[:WIDTH]) & ~np.isin(truth, incumbent)]
                bins[mode]["novel120"] += count(novel)
                if mode != "frozen_BC":
                    oracles[mode + "_additive"][i] = candidate_score(np.r_[incumbent, candidates])
                    oracles[mode + "_equal_width"][i] = candidate_score(equal_width(anchored, tail, candidates))
    popularity = {mode: {**{name: counts.tolist() for name, counts in distributions.items()},
                         "recall": (distributions["hit"] / targets.clip(min=1)).tolist(),
                         "precision": (distributions["hit"] / distributions["emitted"].clip(min=1)).tolist()}
                  for mode, distributions in bins.items()}
    stats = {"standalone": {mode: summarize(scores, scenarios)["overall"] for mode, scores in diagnostic.items()},
             "oracle": {mode: summarize(scores, scenarios)["overall"] for mode, scores in oracles.items()},
             "popularity_bin_labels": BINS, "hidden_tracks_by_popularity_bin": targets.tolist(),
             "popularity": popularity}
    return value, ranked, stats


def final_popularity(source, panel, ranked):
    counts = source.count
    predicted, hit, actual = [np.zeros(len(BINS), dtype=np.int64) for _ in range(3)]
    for i, picks in enumerate(ranked):
        lo, hi = panel["hid_ptr"][i:i+2]
        truth = np.unique(panel["hid_idx"][lo:hi])
        found = picks[np.isin(picks, truth)]
        for accumulator, items in ((predicted, picks), (hit, found), (actual, truth)):
            accumulator += np.bincount(np.searchsorted(BIN_CUT, counts[items], side="right"), minlength=len(BINS))
    return {"ranked_tracks": predicted.tolist(), "hidden_tracks": actual.tolist(), "hits": hit.tolist(),
            "recall": (hit / actual.clip(min=1)).tolist(), "precision": (hit / predicted.clip(min=1)).tolist()}


def run(args):
    start = monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    data = Source(args.root)
    sources = read_sources(args.sources)
    dev = cache(args.reference / "development_60000_65000.npz", DEV)
    fit, truth, sizes = training(data, dev, sources)
    objective = xgb.QuantileDMatrix(fit, label=truth, qid=np.repeat(np.arange(len(sizes)), sizes),
                                    nthread=args.threads, max_bin=64, feature_names=list(FEATURES))
    del fit, truth, sizes
    parameters = {"objective": "rank:ndcg", "tree_method": "hist", "eta": .085, "max_depth": 4,
                  "min_child_weight": 65, "max_bin": 64, "reg_lambda": 8, "nthread": args.threads,
                  "subsample": .85, "colsample_bytree": .9, "lambdarank_pair_method": "topk", "lambdarank_num_pair_per_sample": 20,
                  "seed": 20267}
    ranker = xgb.train(parameters, objective, num_boost_round=45)
    ranker.save_model(args.output / "fusion.ubj")
    result, _, dev_diag = evaluate(data, dev, sources, ranker, 0, STRENGTH, detailed=True)
    hold = slice(FIT_END, TUNE_END)
    confirm = slice(TUNE_END, None)
    tune_score = [summarize(row[hold], dev["scenario"][hold])["overall"] for row in result]
    confirm_score = [summarize(row[confirm], dev["scenario"][confirm])["overall"] for row in result]
    choice = max(range(len(STRENGTH)), key=lambda i: (tune_score[i]["score"], -i))
    frozen = choice if confirm_score[choice]["score"] > confirm_score[0]["score"] else 0
    strength = STRENGTH[frozen]
    print(f"Tuning chose {STRENGTH[choice]:.2f}; independent confirmation froze {strength:.2f} | {monotonic()-start:.1f}s", flush=True)
    weights = tuple(dict.fromkeys((0., strength)))
    reserve = cache(args.reference / "reserve_65000_70000.npz", RESERVE)
    reserved, _, _ = evaluate(data, reserve, sources, ranker, len(DEV), weights, detailed=False)
    diagnostics = [summarize(row, reserve["scenario"])["overall"] for row in reserved]
    validation = cache(args.reference / "validation.npz", VAL)
    actual, ranked, val_stats = evaluate(data, validation, sources, ranker, len(DEV)+len(RESERVE), weights, detailed=True)
    control, selected = (summarize(values, validation["scenario"]) for values in (actual[0], actual[-1]))
    if abs(control["overall"]["score"] - EXPECTED) > 1e-10 or not np.array_equal(ranked[0], validation["final_ids"]):
        raise ValueError("The exact promoted attention gate did not replay.")
    np.savez_compressed(args.output / "validation_rankings.npz", rows=VAL, frozen_ids=ranked[0], selected_ids=ranked[-1])
    report = {"source_paper": SOURCE, "fit_rows": [60000, 62000], "selection_rows": [62000, 63500],
              "confirmation_rows": [63500, 65000], "reserve_rows_diagnostic_only": [65000, 70000], "validation_rows": [0, 10000],
              "selection": tune_score, "confirmation": confirm_score, "strengths": STRENGTH, "selected_strength": strength,
              "development_diagnostic": dev_diag, "reserve_diagnostic": diagnostics, "validation_diagnostic": val_stats,
              "validation_ranked_tracks_by_popularity": {"frozen": final_popularity(data, validation, ranked[0]),
                                                         "fusion": final_popularity(data, validation, ranked[-1])},
              "feature_gain": ranker.get_score(importance_type="gain"),
              "validation": {"frozen": control, "fusion": selected},
              "promoted": bool(strength and selected["overall"]["score"] > EXPECTED), "seconds": monotonic() - start}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: score["overall"] for key, score in report["validation"].items()}), flush=True)


def export(args):
    report = json.loads((args.output / "metrics.json").read_text())
    if not report["promoted"]:
        raise ValueError("Only an improvement repeated on the fixed validation can be exported.")
    rows = np.arange(7000)
    test = cache(args.reference / "test.npz", rows)
    incumbent = json.loads((args.reference / "manifest.json").read_text())["test_sha256"]
    if test["submission_sha256"].item() != incumbent:
        raise ValueError("The frozen gate test roster failed its archive checksum check.")
    source = Source(args.root)
    models = read_sources(args.sources, rows, "test_candidates.npz")
    ranker = xgb.Booster(model_file=str(args.output / "fusion.ubj"), params={"device": "cpu", "nthread": args.threads})
    _, result, _ = evaluate(source, test, models, ranker, 0, (report["selected_strength"],), detailed=False)
    ranked = result[0]
    parquet = pq.ParquetFile(args.root / "proc/track_ids.parquet")
    fills = complete_predictions(ranked, (test["seed_ptr"], test["seed_idx"]), parquet.metadata.num_rows,
                                 args.root / "feat/item_stats.npz")
    unique, codes = np.unique(ranked, return_inverse=True)
    tracks = read_song_ids(parquet, unique)
    playlist_ids = test["playlist_ids"].tolist()
    if not all(map(valid_id, tracks)) or not all(map(valid_id, playlist_ids)) or len(set(playlist_ids)) != 7000:
        raise ValueError("Mixed-negative submission does not match the official ID mapping.")
    result_sha = write_csv(args.submission, playlist_ids, tracks, codes.reshape(ranked.shape), ())
    print(f"{args.submission} | {ranked.size:,} predictions | {fills} fills | SHA-256 {result_sha}", flush=True)
    report["submission_sha256"] = result_sha
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--submission", type=Path, help="Export the already promoted ranker with rendered test candidates.")
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if args.submission:
        export(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
