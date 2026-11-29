"""Evaluate trained neighborhood embeddings on the native checkpoint's exact heads."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from entity_collaboration_ranker import Panel
from export_interest_union import load_near
from paired_playlist_score import evaluate
from poisson_playlist_benchmark import SLICES, valid
from poisson_playlist_graph import PANELS
from spectral_playlist_benchmark import benchmark
from tail_ceiling import summarize
from train_sampled_item_graph import ARMS


GRID = (.005, .010, .025, .050, .100)
FIXED = .2278138917706327


def read(path, panel, limit):
    with np.load(path, allow_pickle=False) as data:
        out = {name:data[name] for name in data.files}
    if (not np.array_equal(out["rows"], panel.raw["rows"]) or not np.array_equal(out["heads"], panel.frozen)
            or tuple(out["sources"]) != ARMS or not np.isfinite(out["projection"]).all() or np.any(out["ids"] >= limit)):
        raise ValueError("A graph evidence panel does not align with the exact native checkpoint and metadata.")
    return out


def name(case):
    return case if case == "parent" else f"{ARMS[case[0]]}_{case[1]:.3f}"


def coverage(panel, signal, subset):
    hit = np.zeros(len(ARMS), dtype=np.int64)
    shared = np.zeros(len(ARMS), dtype=np.int64)
    matched_slots = 0
    for i in np.arange(len(panel.frozen))[subset]:
        base, _ = panel.head(i)
        sparse, _, _ = panel.sparse(i)
        candidates = signal["ids"][:, i]
        transparent = np.r_[base, sparse, panel.seeds[i]]
        unseen = [row[(row >= 0) & ~np.isin(row, transparent)][:100] for row in candidates]
        width = min(map(len, unseen))
        if width:
            relevant = panel.hidden[i]
            matched_slots += width
            hit += [np.isin(row[:width], relevant).sum() for row in unseen]
            shared += [np.isin(row[:width], unseen[0][:width]).sum() for row in unseen]
    return {"queries_with_visible_graph_tracks":int(np.count_nonzero(signal["support"][subset])),
            "queries":len(signal["support"][subset]), "matched_novel_slots":matched_slots,
            "matched_novel_hits":dict(zip(ARMS, hit.tolist(), strict=True)),
            "matched_slots_also_in_graph":dict(zip(ARMS, shared.tolist(), strict=True))}


def score(panel, signal, near, choices, capture=None):
    neutral = np.zeros(panel.frozen.shape, dtype=np.float32)
    return benchmark(panel, signal, neutral, near, choices, capture=capture)


def run(args):
    names = ("development_60000_65000", "validation", "reserve_65000_70000")
    paths = (args.heads / f"{names[0]}.npz", args.heads / f"{names[1]}.npz", args.reserve)
    panels = [Panel(path, PANELS[stem]) for path, stem in zip(paths, names, strict=True)]
    limit = pq.ParquetFile(args.root / "proc/track_text.parquet").metadata.num_rows
    signals = [read(args.graph / f"{stem}.npz", panel, limit) for stem, panel in zip(names, panels, strict=True)]
    near = load_near(args.root)
    options = [(arm, strength) for arm in range(len(ARMS)) for strength in GRID]
    obs, changes = score(panels[0], signals[0], near, ("parent", *options))
    dev = {name(case): {fold:{"metrics":summarize(series[region], panels[0].raw["scenario"][region])["overall"],
                                   "changed_rows":int(changes[case][region].sum())} for fold, region in SLICES}
           for case, series in obs.items()}

    def selection(case):
        return dev[name(case)]["selection"]["metrics"]["score"], case == "parent", -(case[1] if case != "parent" else 0.)

    winners = [max([case for case in options if case[0] == i], key=selection) for i in range(len(ARMS))]
    selected = max(("parent", *winners), key=selection)
    graph = winners[0]
    matched = tuple((i, graph[1]) for i in range(1, len(ARMS)))
    choices = tuple(dict.fromkeys(("parent", *winners, *matched)))
    report = {"selected":name(selected), "graph_selected":name(graph), "arm_selection_winners":[name(case) for case in winners],
              "matched_graph_strength":[name(case) for case in matched], "development":dev,
              "selection_rows":[62000, 63500], "confirmation_rows":[63500, 65000],
              "coverage":{fold:coverage(panels[0], signals[0], region) for fold, region in SLICES}}
    args.output.mkdir(parents=True, exist_ok=True)
    for fold, panel, signal in zip(("validation", "reserve"), panels[1:], signals[1:], strict=True):
        ranks = {case:np.empty((len(panel.frozen), 50), dtype=np.int32) for case in choices}
        obs, changes = score(panel, signal, near, choices, capture=ranks)
        valid(panel, ranks, limit)
        report[fold] = {name(case):{"metrics":summarize(obs[case], panel.raw["scenario"]),
                                     "changed_rows":int(changes[case].sum()), "paired":evaluate(panel.raw, ranks[case])} for case in ranks}
        report["coverage"][fold] = coverage(panel, signal, slice(None))
        np.savez_compressed(args.output / f"{fold}_top50.npz", rows=panel.raw["rows"], parent=ranks["parent"],
                            names=np.asarray([name(c) for c in choices[1:]]), predictions=np.stack([ranks[c] for c in choices[1:]]))
    ref = report["validation"]["parent"]["metrics"]["overall"]["score"]
    if abs(ref - FIXED) > 1e-10:
        raise ValueError("The fixed native champion did not replay on the same 10,000 playlists.")
    select_name = name(selected)
    report["promoted"] = (selected not in ("parent", winners[2]) and selection(selected)[0] > selection("parent")[0]
                          and dev[select_name]["confirmation"]["metrics"]["score"] > dev["parent"]["confirmation"]["metrics"]["score"]
                          and report["validation"][select_name]["metrics"]["overall"]["score"] > ref)
    report["training"] = json.loads((args.graph / "recipe.json").read_text())
    assets = ["topology.npz", *(f"{arm}.pt" for arm in ARMS)]
    report["asset_sha256"] = {}
    for asset in assets:
        with (args.graph / asset).open("rb") as opened:
            report["asset_sha256"][asset] = file_digest(opened, "sha256").hexdigest()
    stage = args.output / "metrics.part.json"
    stage.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    stage.replace(args.output / "metrics.json")
    print(json.dumps({"selected":select_name, "promoted":report["promoted"], "fixed":{k:v["metrics"]["overall"]
                      for k, v in report["validation"].items()}, "coverage":report["coverage"]}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    for key in ("heads", "graph", "reserve", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
