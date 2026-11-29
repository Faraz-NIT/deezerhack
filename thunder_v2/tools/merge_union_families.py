"""Validate mixtures of the larger and wider rankers under one frozen playlist gate."""

import argparse
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np

from blend_union_models import Ensemble
from export_interest_union import scored
from scenario_union import DEV, NEIGHBOR, VAL, dense_blend, predictions, test_store, write_submission


EXPECTED = .22682528422653145
WEIGHTS = (.15, .30, .50, .70, 1.0)


def candidates(reference, options, rows, nearby, plans, *, original):
    head_stream = reference.heads(rows, nearby, original=original)
    additional = [predictions(item.alt, item.new, rows, use_checkpoint=original, trees=item.alt_trees) for item in options]
    output = np.empty((len(plans), len(rows), 50), dtype=np.int32)
    t0 = monotonic()
    for i, (known, *variants) in enumerate(zip(head_stream, *additional, strict=True)):
        _, base, nids, nscores, sparse_weight = known
        heads = [dense_blend(old, prediction, item.alt_strength)
                 for item, (_, old, prediction) in zip(options, variants, strict=True)]
        for j, (index, weight) in enumerate(plans):
            ids, scores = dense_blend(base, heads[index], weight) if weight else base
            if sparse_weight:
                ids = reference.near.rank_candidates(ids, scores, nids, nscores, [sparse_weight])[0]
            output[j, i] = ids[:50]
        if i and i % 2500 == 0:
            print(f"Scored {i:,}/{len(rows):,} queries in {monotonic() - t0:.0f}s", flush=True)
    return output


def run(args):
    root = args.root
    base = Ensemble(root, "larger-union", args.threads)
    options = [Ensemble(root, family, args.threads) for family in args.compare]
    plans = [(0, 0.)] + [(i, weight) for i in range(len(options)) for weight in WEIGHTS]
    with np.load(root / NEIGHBOR / "near_duplicate_expanded_shortlists.npz", allow_pickle=False) as archive:
        if not np.array_equal(archive["rows"], np.r_[DEV, VAL]):
            raise ValueError("The stored matches do not use the shared development and validation rows.")
        nearby = [archive[name] for name in ("ids", "scores", "confidence", "exact")]
    development = candidates(base, options, DEV, [v[:len(DEV)] for v in nearby], plans, original=False)
    mask = DEV < 75000
    tune = [scored(base.base, DEV[mask], rows[mask])["overall"] for rows in development]
    check = [scored(base.base, DEV[~mask], rows[~mask])["overall"] for rows in development]
    best = max(range(len(plans)), key=lambda choice: (tune[choice]["score"], -choice))
    if check[best]["score"] <= check[0]["score"]:
        best = 0
    index, weight = plans[best]
    print(f"Development selected {args.compare[index]} at {weight:.2f}", flush=True)
    trial = tuple(dict.fromkeys(((0, 0.), plans[best])))
    fixed = candidates(base, options, VAL, [v[len(DEV):] for v in nearby], trial, original=True)
    control, selected = [scored(base.base, VAL, rows) for rows in (fixed[0], fixed[-1])]
    if not np.isclose(control["overall"]["score"], EXPECTED, atol=1e-10, rtol=0):
        raise ValueError(f"Expected large-model reference {EXPECTED:.12f}, saw {control['overall']['score']:.12f}.")
    report = {"baseline": "larger-union", "comparisons": args.compare, "trials": plans,
              "selection": {"family": args.compare[index], "weight": weight},
              "development": {"tune": tune, "confirm": check}, "validation": {"reference": control, "selected": selected}}
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v["overall"] for k, v in report["validation"].items()}), flush=True)
    if args.submission and selected["overall"]["score"] > max(EXPECTED, args.min_score):
        catalog, playlists, title = test_store(root, base.base, args.threads)
        test_store(root, base.alt, args.threads)
        test_store(root, options[index].alt, args.threads)
        near = base.near
        with np.load(root / "proc/holdout.npz", allow_pickle=False) as holdout:
            excluded = holdout["pl"][np.r_[VAL, DEV]]
        library = near.library(root / NEIGHBOR / "near_duplicate_retrieval.so")
        graph = near.build_graph(root, excluded, library, extra_titles=title)
        ptr = np.ascontiguousarray(base.base.masks["seed_ptr"], dtype=np.int64)
        seeds = np.ascontiguousarray(base.base.masks["seed_idx"], dtype=np.int32)
        sparse = near.retrieve_queries(library, graph, SimpleNamespace(threads=args.threads), ptr, seeds,
                                       base.base.masks["scenario"], graph[-1])[:4]
        del graph
        rows = np.arange(len(playlists))
        ranks = candidates(base, [options[index]], rows, sparse, ((0, weight),), original=True)[0]
        report["submission_sha256"] = write_submission(root, args.submission, base.base, catalog, playlists, ranks)
        args.report.write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--compare", nargs="+", choices=("wider-union", "wider-interest"), default=["wider-union"])
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--submission", type=Path)
    parser.add_argument("--min-score", type=float, default=EXPECTED)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
