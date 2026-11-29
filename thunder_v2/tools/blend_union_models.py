"""Blend different union rankers under the already-frozen adaptive playlist gate."""

import argparse
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import xgboost as xgb

from adaptive_near_blend import STRENGTHS, decisions, features, frozen_action, gains
from export_interest_union import load_near, scored
from interest_union import InterestStore
from scenario_union import DEV, NEIGHBOR, VAL, dense_blend, predictions, test_store, write_submission
from train_neural_union import Store
from train_union_scale import WideInterestStore, WideStore


WEIGHTS = (0.0, .15, .3, .5, .7, 1.0)
INTEREST = "experiment_parallel/research_next/multiinterest"


class Ensemble:
    def __init__(self, root, challenger, threads):
        self.root = root
        self.threads = threads
        base = root / INTEREST
        alt = root / "experiment_parallel/research_next" / challenger
        self.base = InterestStore(root)
        detail = json.loads((alt / "metrics.json").read_text())
        if detail.get("interest"):
            self.alt = WideInterestStore(root) if detail.get("wide") else InterestStore(root)
        else:
            self.alt = (WideStore if detail.get("wide") else Store)(root, dense=True)
        self.alt_trees, weight = detail["selected"].split("_")
        self.alt_trees = int(self.alt_trees)
        self.alt_strength = float(weight)
        gate = json.loads((base / "adaptive-near/metrics.json").read_text())
        self.check = gate["challenger"]["overall"]["score"]
        self.threshold = gate["selected"]["threshold"]
        self.max_jump = gate["selected"]["max_action_jump"]
        settings = {"device": "cpu", "nthread": threads}
        self.old = xgb.Booster(model_file=str(base / "ablation/model.ubj"), params=settings)
        self.new = xgb.Booster(model_file=str(alt / "model.ubj"), params=settings)
        self.gate = xgb.Booster(model_file=str(base / "adaptive-near/gate.ubj"), params=settings)
        self.near = load_near(root)
        self.policy = json.loads((root / NEIGHBOR / "near_duplicate_expanded_results.json").read_text())["policy"]

    def heads(self, rows, nearby, *, original):
        """Yield the two dense heads and the incumbent sparse action before applying it."""
        base_rows = predictions(self.base, self.old, rows, use_checkpoint=original, trees=48)
        alt_rows = predictions(self.alt, self.new, rows, use_checkpoint=original, trees=self.alt_trees)
        for i, ((row, prior, trained), (alt_row, prior_alt, trained_alt)) in enumerate(zip(base_rows, alt_rows, strict=True)):
            if alt_row != row:
                raise ValueError("Candidate rankers returned different playlist rows.")
            main = dense_blend(prior, trained, .70)
            other = dense_blend(prior_alt, trained_alt, self.alt_strength)
            nids, nscores, confidence, exact = (data[i] for data in nearby)
            valid = nids >= 0
            nids, nscores = nids[valid], nscores[valid]
            action = 0
            if len(nids) and nscores[0] > 0:
                fixed = frozen_action(self.policy, self.base.masks["scenario"][row], confidence)
                context = features(self.base, row, *main, nids, nscores, confidence, exact, fixed)[None, :]
                action = decisions(gains(self.gate, context, np.array([fixed])), np.array([fixed]), self.threshold, self.max_jump)[0]
            yield main, other, nids, nscores, STRENGTHS[action]

    def score(self, rows, nearby, strengths, *, original):
        output = np.empty((len(strengths), len(rows), 50), dtype=np.int32)
        t0 = monotonic()
        for i, (main, other, nids, nscores, sparse_weight) in enumerate(self.heads(rows, nearby, original=original)):
            for j, strength in enumerate(strengths):
                ids, scores = dense_blend(main, other, strength) if strength else main
                if sparse_weight:
                    ids = self.near.rank_candidates(ids, scores, nids, nscores, [sparse_weight])[0]
                output[j, i] = ids[:50]
            if i and i % 2500 == 0:
                print(f"Scored {i:,}/{len(rows):,} queries in {monotonic()-t0:.0f}s", flush=True)
        return output

    def export(self, weight, output):
        root = self.root
        catalog, playlist_ids, title = test_store(root, self.base, self.threads)
        test_store(root, self.alt, self.threads)
        with np.load(root / "proc/holdout.npz", allow_pickle=False) as holdout:
            excluded = holdout["pl"][np.r_[VAL, DEV]]
        dll = self.near.library(root / NEIGHBOR / "near_duplicate_retrieval.so")
        graph = self.near.build_graph(root, excluded, dll, extra_titles=title)
        offsets = np.ascontiguousarray(self.base.masks["seed_ptr"], dtype=np.int64)
        visible = np.ascontiguousarray(self.base.masks["seed_idx"], dtype=np.int32)
        rows = np.arange(len(playlist_ids))
        nearby = self.near.retrieve_queries(dll, graph, SimpleNamespace(threads=self.threads), offsets, visible,
                                            self.base.masks["scenario"], graph[-1])[:4]
        del graph
        ranked = self.score(rows, nearby, (weight,), original=True)[0]
        return write_submission(root, output, self.base, catalog, playlist_ids, ranked)


def run(args):
    ensemble = Ensemble(args.root, args.challenger, args.threads)
    path = args.root / NEIGHBOR / "near_duplicate_expanded_shortlists.npz"
    with np.load(path, allow_pickle=False) as archive:
        if not np.array_equal(archive["rows"], np.r_[DEV, VAL]):
            raise ValueError("Playlist match rows no longer align.")
        nearby = [archive[name] for name in ("ids", "scores", "confidence", "exact")]
    dev = ensemble.score(DEV, [data[:len(DEV)] for data in nearby], WEIGHTS, original=False)
    choice_rows = DEV < 75000
    first = [scored(ensemble.base, DEV[choice_rows], values[choice_rows])["overall"] for values in dev]
    second = [scored(ensemble.base, DEV[~choice_rows], values[~choice_rows])["overall"] for values in dev]
    best = max(range(len(WEIGHTS)), key=lambda i: (first[i]["score"], -i))
    selected = best if second[best]["score"] > second[0]["score"] else 0
    print(f"Independent partitions selected weight {WEIGHTS[selected]:.2f} after calibration winner {WEIGHTS[best]:.2f}", flush=True)
    controls = tuple(dict.fromkeys((0., WEIGHTS[selected])))
    valid = ensemble.score(VAL, [data[len(DEV):] for data in nearby], controls, original=True)
    base, test = (scored(ensemble.base, VAL, values) for values in (valid[0], valid[-1]))
    if not np.isclose(base["overall"]["score"], ensemble.check, rtol=0, atol=1e-10):
        raise ValueError(f"Expected adaptive incumbent {ensemble.check:.12f} but found {base['overall']['score']:.12f}.")
    results = {"challenger": args.challenger, "development": {"first": first, "confirmation": second}, "choices": WEIGHTS,
               "selected_weight": WEIGHTS[selected], "validation": {"incumbent": base, "blended": test}}
    args.report.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({key: item["overall"] for key, item in results["validation"].items()}), flush=True)
    if args.submission and test["overall"]["score"] > max(base["overall"]["score"], args.min_score):
        results["submission_sha256"] = ensemble.export(WEIGHTS[selected], args.submission)
        args.report.write_text(json.dumps(results, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--challenger", choices=("wider-union", "larger-union", "wider-interest"), default="wider-union")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--submission", type=Path)
    parser.add_argument("--min-score", type=float, default=0., help="Export only when the result also exceeds this score")
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
