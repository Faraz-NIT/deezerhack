"""Evaluate exact candidate retrieval and equal-budget Top 50 fusion for spectral edits."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import xgboost as xgb

from evaluate_hierarchical_track_retrieval import AMOUNTS, DEFAULT, FIT_END, REFERENCE, SELECT_END, rankings, train_fusion
from evaluate_privileged_rank_distillation import paired_bootstrap, panel_at, score_rows, validated_parent
from evaluate_xmodal_audio_retrieval import equal_width, stable_unique
from popularity_subspace_retrieval import METHODS, PANELS, SOURCE, WIDTH
from replay_v3t3 import read_song_ids, valid_id, write_csv
from tail_ceiling import DISCOUNT, IDEAL, load, summarize


FREQUENCIES = (1, 10, 100, 1000)
BANDS = ["zero", "1–9", "10–99", "100–999", "1000+", "playlist_only"]


class Inputs:
    methods = METHODS
    reference_papers = SOURCE
    comparisons = (("frequency_axes", "native"), ("frequency_axes", "random_axes"), ("partial_whitening", "random_axes"))
    active_scenarios = None

    def __init__(self, args):
        self.reference, self.proposals = args.reference, args.proposals
        self.size = pq.ParquetFile(args.root / "proc/track_text.parquet").metadata.num_rows
        with load(args.root, "feat/item_stats.npz") as archive:
            self.count = archive["cnt"][:self.size]
        self.artists, self.albums = (load(args.root, f"proc/track_{key}.npy") for key in ("artist", "album"))
        self.anchor = load(args.root, "feat/v3_holdout_cand.npy")
        self.optional = [load(args.root, key) for key in ("nn/out_v2/holdout_ix.npy", "nn/out_mm/holdout_ix.npy", "nn/out_mm/tail_holdout_ix.npy")]

    def read(self, name):
        rows = PANELS[name] if name in PANELS else np.arange(7000)
        panel = panel_at(self.reference / f"{REFERENCE[name]}.npz", rows)
        if any(np.any(panel[key] >= self.size) for key in ("ids", "near_ids", "final_ids")):
            raise ValueError("Frozen parent proposes tracks outside official metadata.")
        with np.load(self.proposals / f"{name}.npz", allow_pickle=False) as archive:
            result = {key: archive[key] for key in archive.files}
        if not np.array_equal(result["rows"], rows) or int(result["eligible_catalog"]) != self.size:
            raise ValueError("Frozen parent and retrieval query rows or catalogs disagree.")
        for method in self.methods:
            ids, scores = result[f"{method}_ids"], result[f"{method}_scores"]
            if (ids.shape != (len(rows), WIDTH) or scores.shape != ids.shape or ids.min() < 0 or ids.max() >= self.size
                    or not np.isfinite(scores).all() or np.any(np.diff(np.sort(ids, axis=1), axis=1) <= 0)):
                raise ValueError("An intervention returned illegal or unequal-width candidates.")
        return panel, result


def diagnostics(data, panel, result):
    n = len(panel["rows"])
    standalone = {k: np.zeros((n, 2)) for k in data.methods}
    oracle = {key: np.zeros((n, 2)) for key in ("parent", *(f"{m}_{suffix}" for m in data.methods for suffix in ("equal_width", "additive")))}
    frequencies = {k: np.zeros((6, len(BANDS), 4), dtype=np.int64) for k in data.methods}
    totals = np.zeros((6, len(BANDS)), dtype=np.int64)

    def histogram(ids):
        official = ids < data.size
        lookup = np.searchsorted(FREQUENCIES, data.count[ids[official]], side="right")
        return np.r_[np.bincount(lookup, minlength=len(FREQUENCIES)+1), np.count_nonzero(~official)]

    for i, row in enumerate(panel["rows"]):
        left, right = panel["hid_ptr"][i:i+2]
        truth = np.unique(panel["hid_idx"][left:right])
        scene = panel["scenario"][i]
        if not len(truth):
            raise ValueError("Fixed playlist has no hidden targets.")
        ideal = IDEAL[min(50,len(truth))]
        totals[scene] += histogram(truth)
        first = np.r_[data.anchor[row], panel["ids"][i], panel["near_ids"][i]]
        fixed = stable_unique(first[first < data.size])
        second = np.concatenate([pool[row] for pool in data.optional])
        tail = stable_unique(second[(second < data.size) & ~np.isin(second, fixed)])
        union = np.r_[fixed, tail]

        def upper(picks):
            hits = min(50,np.count_nonzero(np.isin(truth, picks)))
            return IDEAL[hits] / ideal, hits / len(truth)

        oracle["parent"][i] = upper(union)
        for name in data.methods:
            candidates = result[f"{name}_ids"][i]
            picked = candidates[:50]
            hit = np.isin(picked, truth)
            standalone[name][i] = hit @ DISCOUNT / ideal, hit.sum() / len(truth)
            seen = np.isin(truth, candidates)
            counts = frequencies[name][scene]
            counts[:, 0] += histogram(candidates)
            counts[:, 1] += histogram(truth[seen])
            counts[:, 2] += histogram(picked[hit])
            counts[:, 3] += histogram(truth[seen & ~np.isin(truth, union)])
            oracle[name+"_equal_width"][i] = upper(equal_width(fixed, tail, candidates))
            oracle[name+"_additive"][i] = upper(np.r_[union, candidates])
    return {"standalone": {k: summarize(v, panel["scenario"]) for k,v in standalone.items()},
            "oracle": {k: summarize(v, panel["scenario"]) for k,v in oracle.items()},
            "frequency_bands": BANDS, "hidden_by_scenario_and_band": totals.tolist(),
            "frequency_columns": ["emitted_at_120", "retrieved_at_120", "retrieved_at_50", "novel_hidden_at_120"],
            "frequency_by_scenario": {k: values.tolist() for k,values in frequencies.items()},
            "recall_at_120_by_frequency": {k: (values.sum(0)[:,1] / totals.sum(0).clip(min=1)).tolist() for k,values in frequencies.items()}}


def compare(args, data):
    started = monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    dev, discovery = data.read("development")
    _, raw = validated_parent(dev)
    fit_rows = None if data.active_scenarios is None else np.flatnonzero(np.isin(dev["scenario"][:FIT_END], data.active_scenarios))
    fusion = train_fusion(args, data, dev, discovery, data.methods, fit_rows=fit_rows)
    print(f"Shared ranker fit complete at {monotonic()-started:.1f}s", flush=True)
    windows = (slice(FIT_END, SELECT_END), slice(SELECT_END, None))

    def slice_scores(value):
        return [summarize(value[cut], dev["scenario"][cut])["overall"] for cut in windows]

    base = slice_scores(raw)
    curve = {}
    for method in data.methods:
        candidates = rankings(data, dev, discovery, method, fusion, AMOUNTS)
        curve[method] = {weight: slice_scores(score_rows(dev, ranks)) for weight, ranks in zip(AMOUNTS,candidates,strict=True)}
    method, amount = max(((k,w) for k in data.methods for w in AMOUNTS), key=lambda p:(curve[p[0]][p[1]][0]["score"],-p[1]))
    confirmed = bool(amount and curve[method][amount][1]["score"] > base[1]["score"])
    matched = amount or DEFAULT
    print(f"Selection {method}/{amount}, confirmation {confirmed}, fixed diagnostic {matched}", flush=True)
    fixed, discovery = data.read("validation")
    parent, raw = validated_parent(fixed)
    output, measured = {"parent": parent}, {"parent": raw}
    for name in data.methods:
        output[name] = rankings(data, fixed, discovery, name, fusion, (matched,))[0]
        measured[name] = score_rows(fixed, output[name])
    results = {k: summarize(v,fixed["scenario"]) for k,v in measured.items()}
    if abs(results["parent"]["overall"]["score"] - args.expected) > 1e-12:
        raise ValueError("The fixed metadata-clean parent did not replay exactly.")
    promoted = bool(confirmed and results[method]["overall"]["score"] > args.expected)
    report = {"paper": data.reference_papers,"expected_parent": args.expected,"metadata_track_count": data.size,
              "selected": [method,amount],"confirmed":confirmed,"promoted":promoted,"matched_diagnostic_strength":matched,
              "fit_rows":[60000,62000],"active_scenarios":data.active_scenarios,
              "selection_rows":[62000,63500],"confirmation_rows":[63500,65000],
              "reserve_rows_diagnostic_only":[65000,70000],"fixed_rows":[0,10000],"calibration":curve,"validation":results,
              "fixed_retrieval":diagnostics(data,fixed,discovery),
              "paired_bootstrap_95_ci":paired_bootstrap(measured,fixed["scenario"],
                                                        tuple((m,"parent") for m in data.methods) + data.comparisons),
              "seconds":monotonic()-started}
    if (args.reference / "reserve_65000_70000.npz").exists():
        panel, discovery = data.read("reserve")
        _, raw = validated_parent(panel)
        report["reserve"] = {"parent": summarize(raw,panel["scenario"])}
        for name in data.methods:
            picks = rankings(data,panel,discovery,name,fusion,(matched,))[0]
            report["reserve"][name] = summarize(score_rows(panel,picks),panel["scenario"])
    np.savez_compressed(args.output / "validation_top50.npz", rows=fixed["rows"], selected=output[method if promoted else "parent"], **output)
    (args.output / "metrics.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v["overall"] for k,v in results.items()}),flush=True)


def export(args, data):
    path = args.output / "metrics.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    if not report["promoted"] or report["metadata_track_count"] != data.size:
        raise ValueError("A verified score gain is required before official export.")
    arm, amount = report["selected"]
    panel, discovery = data.read("test")
    validated_parent(panel)
    fusion = xgb.Booster(model_file=str(args.output / "fusion.ubj"), params={"nthread": args.threads})
    picks = rankings(data,panel,discovery,arm,fusion,(amount,))[0]
    score_rows(panel,picks)
    ids, index = np.unique(picks,return_inverse=True)
    if ids.min()<0 or ids.max()>=data.size:
        raise ValueError("An official prediction is outside the metadata catalog.")
    songs = read_song_ids(pq.ParquetFile(args.root/"proc/track_ids.parquet"),ids)
    playlists = panel["playlist_ids"].tolist()
    if len(set(playlists))!=7000 or not all(map(valid_id,songs)) or not all(map(valid_id,playlists)):
        raise ValueError("Test track or playlist identifiers are malformed.")
    report["submission_sha256"] = write_csv(args.submission,playlists,songs,index.reshape(7000,50),())
    path.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(f"Verified 350,000 official predictions, SHA-256 {report['submission_sha256']}", flush=True)


def main(inputs=Inputs, description=__doc__):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--proposals",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--expected",type=float,required=True)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--submission",type=Path)
    args=p.parse_args()
    data=inputs(args)
    if args.submission:
        export(args,data)
    else:
        compare(args,data)


if __name__=="__main__":
    main()
