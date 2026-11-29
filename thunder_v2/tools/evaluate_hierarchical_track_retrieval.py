"""Measure hierarchical leaf retrieval, then calibrate its exact Top 50 fusion."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import xgboost as xgb

from evaluate_privileged_rank_distillation import paired_bootstrap, score_rows, validated_parent
from evaluate_xmodal_audio_retrieval import equal_width, stable_unique
from hierarchical_track_retrieval import ARMS, PANELS, SOURCES, WIDTH
from near_duplicate_retrieval import rank_candidates
from replay_v3t3 import read_song_ids, valid_id, write_csv
from tail_ceiling import DISCOUNT, IDEAL, load, summarize


METHODS = ("flat", *ARMS)
REFERENCE = {"development": "development_60000_65000", "validation": "validation", "reserve": "reserve_65000_70000", "test": "test"}
FIT_END, SELECT_END = 2000, 3500
AMOUNTS = (0., .05, .10, .18, .28, .40, .60)
DEFAULT = .18


class Inputs:
    def __init__(self, args):
        self.dirs = args.reference, args.proposals
        self.size = pq.ParquetFile(args.root / "proc/track_text.parquet").metadata.num_rows
        with load(args.root, "feat/item_stats.npz") as archive:
            self.count = archive["cnt"][:self.size]
        self.artists, self.albums = (load(args.root, f"proc/track_{key}.npy") for key in ("artist", "album"))
        with np.load(args.checkpoint / "hierarchies.npz", allow_pickle=False) as materialized:
            vocab = materialized["vocabulary"]
            self.code = {}
            for arm in ARMS:
                groups = materialized[arm]
                lookup = np.full(self.size, -1, dtype=np.int32)
                lookup[vocab[groups.ravel()]] = np.repeat(np.arange(len(groups), dtype=np.int32), groups.shape[1])
                self.code[arm] = lookup
        self.anchor = load(args.root, "feat/v3_holdout_cand.npy")
        self.optional = [load(args.root, key) for key in ("nn/out_v2/holdout_ix.npy", "nn/out_mm/holdout_ix.npy", "nn/out_mm/tail_holdout_ix.npy")]

    def read(self, name):
        expected = PANELS[name] if name in PANELS else np.arange(7000)
        with np.load(self.dirs[0] / f"{REFERENCE[name]}.npz", allow_pickle=False) as archive:
            panel = {key: archive[key] for key in archive.files}
        with np.load(self.dirs[1] / f"{name}.npz", allow_pickle=False) as archive:
            source = {key: archive[key] for key in archive.files}
        if not np.array_equal(panel["rows"], expected) or not np.array_equal(source["rows"], expected):
            raise ValueError("Conditional leaf and incumbent query rows disagree.")
        if any(np.any(panel[key] >= self.size) for key in ("ids", "near_ids", "final_ids")):
            raise ValueError("The parent is outside the official metadata candidate universe.")
        for arm in METHODS:
            ids, scores = source[f"{arm}_ids"], source[f"{arm}_scores"]
            if (ids.shape != (len(expected), WIDTH) or scores.shape != ids.shape or np.any(ids < 0)
                    or np.any(ids >= self.size) or not np.isfinite(scores).all() or np.any(np.diff(np.sort(ids, axis=1), axis=1) <= 0)):
                raise ValueError(f"Invalid or unequal-width leaf candidates in {arm} for {name}.")
        return panel, source


def slate(data, panel, source, i, method):
    size = panel["lengths"][i]
    anchor, anchor_scores = panel["ids"][i, :size], panel["scores"][i, :size]
    proposed, proposed_scores = source[f"{method}_ids"][i], source[f"{method}_scores"][i]
    a, b = panel["seed_ptr"][i:i+2]
    seen = panel["seed_idx"][a:b]
    if np.isin(proposed, seen).any():
        raise ValueError("The hierarchical source proposed an observed track.")
    ids, loc = np.unique(np.r_[anchor, proposed], return_inverse=True)
    frozen, shortlist = loc[:size], loc[size:]
    prior = np.full(len(ids), anchor_scores[min(size - 1, 83)], dtype=np.float64)
    prior[frozen] = anchor_scores
    anchor_scale = max(anchor_scores[0] - anchor_scores[49], 1e-4)
    source_scale = max(proposed_scores[0] - proposed_scores[49], .10)
    feature = np.full((len(ids), 13), np.nan, dtype=np.float32)
    feature[frozen, 0] = (anchor_scores - anchor_scores[49]) / anchor_scale
    feature[frozen, 1] = np.log1p(np.arange(size))
    feature[shortlist, 2] = (proposed_scores - proposed_scores[49]) / source_scale
    feature[shortlist, 3] = np.log1p(np.arange(WIDTH))
    feature[:, 4] = np.log1p(data.count[ids])
    feature[:, 5] = panel["scenario"][i]
    feature[:, 6] = panel["near_weights"][i]
    feature[:, 7] = np.isin(ids, panel["final_ids"][i])
    for offset, table in ((8, data.artists), (10, data.albums)):
        names = table[seen]
        match = (table[ids, None] == names[None, :]) & (names[None, :] >= 0)
        feature[:, offset] = match.any(1)
        feature[:, offset+1] = match.sum(1)
    feature[:, 12] = np.count_nonzero(np.isin(proposed, anchor)) / WIDTH
    priority = np.full(len(ids), len(ids), dtype=np.int32)
    priority[frozen] = np.arange(size)
    return ids, prior, anchor_scale, priority, feature


def train_fusion(args, data, panel, source, methods=METHODS, fit_rows=None):
    values, labels, group = [], [], []
    for i in range(FIT_END) if fit_rows is None else fit_rows:
        lo, hi = panel["hid_ptr"][i:i+2]
        hidden = panel["hid_idx"][lo:hi]
        for arm in methods:
            ids, _, _, _, frame = slate(data, panel, source, i, arm)
            values.append(frame)
            labels.append(np.isin(ids, hidden))
            group.append(len(ids))
    count = np.asarray(group, dtype=np.int32)
    matrix = xgb.QuantileDMatrix(np.concatenate(values), label=np.concatenate(labels), group=count, max_bin=64, nthread=args.threads)
    ranker = xgb.train({"objective": "rank:ndcg", "tree_method": "hist", "eta": .085, "max_depth": 4, "min_child_weight": 75,
                       "max_bin": 64, "reg_lambda": 7, "nthread": args.threads, "lambdarank_pair_method": "topk", "lambdarank_num_pair_per_sample": 20},
                      matrix, num_boost_round=36)
    ranker.save_model(args.output / "fusion.ubj")
    return ranker


def rankings(data, panel, source, arm, ranker, strengths):
    result = np.repeat(panel["final_ids"][None], len(strengths), axis=0)
    selected = getattr(data, "active_scenarios", None)
    rows = np.arange(len(panel["rows"])) if selected is None else np.flatnonzero(np.isin(panel["scenario"], selected))
    for start in range(0, len(rows), 256):
        batch = rows[start:start+256]
        packed = [slate(data, panel, source, i, arm) for i in batch]
        models = ranker.inplace_predict(np.concatenate([row[4] for row in packed]))
        position = 0
        for i, (ids, prior, scale, priority, _) in zip(batch, packed, strict=True):
            value = models[position:position+len(ids)]
            position += len(ids)
            width = max(np.diff(np.percentile(value, [10, 90]))[0], .1)
            relative = ((value - np.median(value[priority < 50])) / width).clip(-2.5, 2.5)
            for j, strength in enumerate(strengths):
                if not strength:
                    continue
                corrected = prior + strength * scale * relative
                order = np.lexsort((ids, priority, -corrected))
                track, score = ids[order], corrected[order]
                near = panel["near_weights"][i]
                if near:
                    eligible = panel["near_ids"][i] >= 0
                    track = rank_candidates(track, score, panel["near_ids"][i, eligible], panel["near_scores"][i, eligible], [near])[0]
                result[j, i] = track[:50]
    return result


def diagnostic(data, panel, source):
    n = len(panel["rows"])
    per = {name: np.empty((n, 2)) for name in METHODS}
    oracle = {name: np.empty((n, 2)) for name in ("anchor", *(f"{name}_{kind}" for name in METHODS for kind in ("additive", "equal_width")))}
    counts = {name: np.zeros((6, 5), dtype=np.int64) for name in METHODS}
    for i, row in enumerate(panel["rows"]):
        lo, hi = panel["hid_ptr"][i:i+2]
        truth = np.unique(panel["hid_idx"][lo:hi])
        scene = panel["scenario"][i]
        checked = truth[truth < data.size]
        ideal = IDEAL[min(50, len(truth))]
        first = np.r_[data.anchor[row], panel["ids"][i], panel["near_ids"][i]]
        first = stable_unique(first[first < data.size])
        second = np.concatenate([pool[row] for pool in data.optional])
        second = stable_unique(second[(second < data.size) & ~np.isin(second, first)])
        union = np.r_[first, second]

        def capped(proposed):
            hit = min(50, np.count_nonzero(np.isin(truth, proposed)))
            return IDEAL[hit] / ideal, hit / len(truth)

        oracle["anchor"][i] = capped(union)
        for arm in METHODS:
            ids = source[f"{arm}_ids"][i]
            found = np.isin(ids[:50], truth)
            per[arm][i] = found @ DISCOUNT / ideal, found.sum() / len(truth)
            group = data.code[arm if arm in ARMS else ARMS[0]][checked]
            in_vocab = group >= 0
            beam = np.isin(group, source[f"{arm}_beam"][i]) if arm in ARMS else in_vocab
            got = np.isin(truth, ids)
            counts[arm][scene] += [len(truth), in_vocab.sum(), beam.sum(), got.sum(), (got & ~np.isin(truth, union)).sum()]
            oracle[f"{arm}_additive"][i] = capped(np.r_[union, ids])
            oracle[f"{arm}_equal_width"][i] = capped(equal_width(first, second, ids))
    return {"standalone": {name: summarize(y, panel["scenario"]) for name, y in per.items()},
            "oracle": {name: summarize(y, panel["scenario"]) for name, y in oracle.items()},
            "counts_columns": ["all_hidden", "in_catalog", "in_beam", "retrieved_at_120", "novel_in_retrieval"],
            "counts_by_scenario": {name: value.tolist() for name, value in counts.items()},
            "count_ratios": {name: {"catalog_recall": x[1] / x[0], "beam_recall_given_catalog": x[2] / max(1, x[1]),
                                    "rank_recall_given_beam": x[3] / max(1, x[2]), "recall_at_120": x[3] / x[0]}
                             for name, value in counts.items() for x in [value.sum(0)]}}


def compare(args, data):
    began = monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    dev, source = data.read("development")
    _, control = validated_parent(dev)
    ranker = train_fusion(args, data, dev, source)
    print(f"Shared calibration completed in {monotonic()-began:.1f}s", flush=True)
    windows = (slice(FIT_END, SELECT_END), slice(SELECT_END, None))

    def slice_metrics(values):
        return [summarize(values[p], dev["scenario"][p])["overall"] for p in windows]

    base = slice_metrics(control)
    sweep = {}
    for name in METHODS:
        ranks = rankings(data, dev, source, name, ranker, AMOUNTS)
        sweep[name] = {amount: slice_metrics(score_rows(dev, rows)) for amount, rows in zip(AMOUNTS, ranks, strict=True)}
    chosen, amount = max(((name, a) for name in METHODS for a in AMOUNTS), key=lambda p: (sweep[p[0]][p[1]][0]["score"], -p[1]))
    confirmed = bool(amount and sweep[chosen][amount][1]["score"] > base[1]["score"])
    frozen_amount = amount or DEFAULT
    print(f"Frozen calibration {chosen} {amount}, confirmed {confirmed}; fixed comparison {frozen_amount}", flush=True)
    fixed, proposals = data.read("validation")
    parent, raw = validated_parent(fixed)
    scores, tracks = {"parent": raw}, {"parent": parent}
    for name in METHODS:
        tracks[name] = rankings(data, fixed, proposals, name, ranker, (frozen_amount,))[0]
        scores[name] = score_rows(fixed, tracks[name])
    published = {key: summarize(value, fixed["scenario"]) for key, value in scores.items()}
    if abs(published["parent"]["overall"]["score"] - args.expected) > 1e-12:
        raise ValueError("The frozen metadata-clean parent score changed.")
    accepted = bool(confirmed and published[chosen]["overall"]["score"] > args.expected)
    before = {"fit": [60000, 62000], "selection": [62000, 63500], "confirmation": [63500, 65000], "auxiliary_reserve": [65000, 70000]}
    intervals = paired_bootstrap(scores, fixed["scenario"], tuple((n, "parent") for n in METHODS) + (("semantic", "shuffled"), ("semantic", "flat")))
    report = {"papers": SOURCES, "split_rows": before, "expected_parent": args.expected, "official_metadata_count": data.size,
              "selected": [chosen, amount], "confirmed": confirmed, "promoted": accepted, "matched_amount": frozen_amount,
              "development": sweep, "validation": published, "retrieval": diagnostic(data, fixed, proposals), "bootstrap_95_ci": intervals,
              "seconds": monotonic() - began}
    if (args.reference / "reserve_65000_70000.npz").exists():
        panel, source = data.read("reserve")
        _, raw = validated_parent(panel)
        report["reserve"] = {"parent": summarize(raw, panel["scenario"])}
        for name in METHODS:
            ranks = rankings(data, panel, source, name, ranker, (frozen_amount,))[0]
            report["reserve"][name] = summarize(score_rows(panel, ranks), panel["scenario"])
    np.savez_compressed(args.output / "validation_top50.npz", rows=fixed["rows"], selected=tracks[chosen if accepted else "parent"], **tracks)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: value["overall"] for name, value in published.items()}), flush=True)


def export(args, data):
    path = args.output / "metrics.json"
    metrics = json.loads(path.read_text(encoding="utf-8"))
    if not metrics["promoted"] or metrics["official_metadata_count"] != data.size:
        raise ValueError("A verified gain is required before test export.")
    arm, strength = metrics["selected"]
    panel, source = data.read("test")
    validated_parent(panel)
    model = xgb.Booster(model_file=str(args.output / "fusion.ubj"), params={"nthread": args.threads})
    prediction = rankings(data, panel, source, arm, model, (strength,))[0]
    score_rows(panel, prediction)
    ids, order = np.unique(prediction, return_inverse=True)
    if ids.min() < 0 or ids.max() >= data.size:
        raise ValueError("A final prediction is absent from official track metadata.")
    names = read_song_ids(pq.ParquetFile(args.root / "proc/track_ids.parquet"), ids)
    rows = panel["playlist_ids"].tolist()
    if len(set(rows)) != 7000 or not all(map(valid_id, names)) or not all(map(valid_id, rows)):
        raise ValueError("The official roster or track identifier mapping is invalid.")
    value = write_csv(args.submission, rows, names, order.reshape(7000, 50), ())
    metrics["submission_sha256"] = value
    path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Verified 350,000 official results | SHA-256 {value}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--proposals", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected", type=float, required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--submission", type=Path)
    args = parser.parse_args()
    data = Inputs(args)
    if args.submission:
        export(args, data)
    else:
        compare(args, data)


if __name__ == "__main__":
    main()
