"""Check the confirmed graph treatment on the stronger dense-plus-neighbor ranker."""

import argparse
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from higher_order_graph import pair, target_metrics
from near_duplicate_retrieval import rank_candidates
from scenario_union import DEV, NEIGHBOR, SOURCE, VAL, dense_blend, predictions
from tail_ceiling import SCENARIOS, WEIGHTS, score
from train_neural_union import Store


def graph_head(ids, scores, extra, affinity, strength):
    keep = (extra >= 0) & (affinity > 0)
    if not keep.any():
        return ids, scores
    candidates, base, graph, priority = pair(extra[keep], affinity[keep], ids[:150], scores[:150])
    blend = (1 - strength) * base + strength * graph
    order = np.lexsort((candidates, priority, -blend))
    return candidates[order], blend[order]


def run(args):
    root = args.root
    scenario = 1
    variant = 2
    strength = .12
    store = Store(root, dense=True)
    model = xgb.Booster(model_file=str(root / SOURCE / "model.ubj"), params={"nthread": args.threads, "device": "cpu"})
    path = root / NEIGHBOR / "near_duplicate_expanded_shortlists.npz"
    graph_path = root / "experiment_parallel/research_next/graph/development_validation.npz"
    required = np.r_[DEV, VAL]
    with np.load(path, allow_pickle=False) as exact, np.load(graph_path, allow_pickle=False) as graph:
        if not np.array_equal(exact["rows"], required) or not np.array_equal(graph["rows"], required):
            raise ValueError("Graph and exact-playlist shortlists must use the same original rows.")
        if not np.isclose(graph["propagation_mixes"][variant], .62):
            raise ValueError("The confirmed graph mode did not match the graph cache.")
        active = store.masks["scenario"][required] == scenario
        source = [exact[key][active] for key in ("ids", "scores", "confidence")]
        graph_candidate, graph_score = [graph[key][variant, active] for key in ("candidates", "graph_scores")]
    rule = json.loads((root / NEIGHBOR / "near_duplicate_expanded_results.json").read_text())["policy"][SCENARIOS[scenario]]
    rows = required[active]
    results = np.empty((len(rows), 2, 2), dtype=np.float64)
    novel = 0
    for group, original in ((rows[rows >= 70_000], False), (rows[rows < 10_000], True)):
        for row, base, other in predictions(store, model, group, use_checkpoint=original):
            ids, scores = dense_blend(base, other, .70)
            i = int(np.searchsorted(group, row)) + (len(rows) - len(group) if original else 0)
            strengths = [rule["blend_weight"] if source[2][i] >= rule["min_confidence"] else 0.0]
            truth = store.truth(row)
            plain = rank_candidates(ids, scores, source[0][i], source[1][i], strengths)[0] if strengths[0] else ids[:50]
            tracks, values = graph_head(ids, scores, graph_candidate[i], graph_score[i], strength)
            chosen = rank_candidates(tracks, values, source[0][i], source[1][i], strengths)[0] if strengths[0] else tracks[:50]
            results[i] = (target_metrics(plain, truth), target_metrics(chosen, truth))
            novel += int(original and not np.array_equal(plain, chosen))
    baseline = json.loads(args.dense_report.read_text())["validation"]["near_duplicate_addon"]
    data = {"scenario": SCENARIOS[scenario], "propagation_mix": .62, "strength": strength,
            "changed_validation_rankings": novel, "dev": {}}
    for name, mask in (("selection", (rows >= 70_000) & (rows < 75_000)), ("confirmation", rows >= 75_000),
                       ("validation", rows < 10_000)):
        plain, augmented = results[mask].mean(axis=0)
        data["dev"][name] = {"control": score(plain), "graph": score(augmented)}
    plain, augmented = results[rows < 10_000].mean(axis=0)
    if abs(score(plain)["score"] - baseline[SCENARIOS[scenario]]["score"]) > 1e-8:
        raise ValueError("The incumbent did not replay exactly for the graph experiment.")
    reference = baseline["overall"]
    delta = (augmented - plain) * WEIGHTS[scenario]
    data["overall"] = {"control": reference, "graph": score(np.array([reference["ndcg"], reference["recall"]]) + delta)}
    args.output.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--dense-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
