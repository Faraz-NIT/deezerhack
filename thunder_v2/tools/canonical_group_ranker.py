"""Learn which canonical songs belong in the slate, keeping version order intact."""

import argparse
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import xgboost as xgb

from adaptive_near_blend import STRENGTHS, decisions, features, frozen_action, gains
from blend_union_models import Ensemble
from export_interest_union import scored
from scenario_union import DEV, NEIGHBOR, VAL, dense_blend, predictions, test_store, write_submission


FIT = np.arange(60_000, 66_000)
TUNE = np.arange(66_000, 70_000)
AMOUNTS = (0., .04, .08, .15, .24)


def aggregate(ids, values, store, row, song, catalog_counts):
    keys, member, count = np.unique(song[ids], return_inverse=True, return_counts=True)
    n = len(keys)
    rank = np.arange(len(ids), dtype=np.float32)
    span = max(values[0] - values[49], 1e-4)
    adjusted = (values - values[49]) / span
    first = np.full(n, len(ids), dtype=np.int32)
    np.minimum.at(first, member, np.arange(len(ids)))
    second = np.full(n, -2., dtype=np.float32)
    others = rank != first[member]
    np.maximum.at(second, member[others], adjusted[others])
    sums = np.bincount(member, adjusted, minlength=n)
    evidence = np.bincount(member, np.exp(np.clip(adjusted, -6, 2)), minlength=n)
    seen = store.seeds(row)
    context = []
    for mapping in (song, store.artist, store.album):
        seed = mapping[seen]
        seed = seed[seed >= 0]
        relation = np.isin(mapping[ids], seed)
        context.append(np.bincount(member, relation, minlength=n) / count)
    frame = np.column_stack((adjusted[first], np.log1p(first), np.log1p(count), second,
                             sums / count, np.log1p(evidence), np.log1p(catalog_counts[keys]),
                             np.log1p(store.count[ids[first]]), np.log1p(store.pop[ids[first]]),
                             np.full(n, store.masks["scenario"][row]), *context)).astype(np.float32)
    margin = np.clip(adjusted[first] * 3 - .9, -7, 4).astype(np.float32)
    return keys, member, count, frame, margin, span


def runs(ensemble, rows, nearby, *, original):
    base_rows = predictions(ensemble.base, ensemble.old, rows, use_checkpoint=original, trees=48)
    alternative = predictions(ensemble.alt, ensemble.new, rows, use_checkpoint=original, trees=ensemble.alt_trees)
    for i, ((row, anchor, estimate), (other, prior, learnt)) in enumerate(zip(base_rows, alternative, strict=True)):
        if row != other:
            raise ValueError("Candidate heads do not align.")
        nids, scores, confidence, exact = [value[i] for value in nearby]
        valid = nids >= 0
        nids, scores = nids[valid], scores[valid]
        strength = 0
        if len(nids) and scores[0] > 0:
            main = dense_blend(anchor, estimate, .70)
            action = frozen_action(ensemble.policy, ensemble.base.masks["scenario"][row], confidence)
            context = features(ensemble.base, row, *main, nids, scores, confidence, exact, action)[None]
            chosen = decisions(gains(ensemble.gate, context, np.array([action])), np.array([action]), ensemble.threshold, ensemble.max_jump)
            strength = STRENGTHS[chosen[0]]
        head = dense_blend(prior, learnt, ensemble.alt_strength)
        yield i, row, head, nids, scores, strength


def infer(ensemble, model, rows, sparse, song, counts, amounts, *, original):
    predictions = np.empty((len(amounts), len(rows), 50), dtype=np.int32)
    for i, row, (ids, scores), near, affinity, near_strength in runs(ensemble, rows, sparse, original=original):
        _, member, members, frame, margin, span = aggregate(ids, scores, ensemble.alt, row, song, counts)
        corrected = model.inplace_predict(frame, predict_type="margin", base_margin=margin) - margin
        residual = np.clip(corrected, -1.5, 1.5)[member] * (members[member] > 1)
        for j, amount in enumerate(amounts):
            revised = scores + amount * span * residual if amount else scores
            if near_strength:
                rank = ensemble.near.rank_candidates(ids, revised, near, affinity, [near_strength])[0]
            elif amount:
                rank = ids[np.argsort(-revised, kind="stable")[:50]]
            else:
                rank = ids[:50]
            predictions[j, i] = rank
    return predictions


def development_matches(ensemble, masks, threads):
    near = ensemble.near
    root = ensemble.root
    withheld = masks["pl"][np.r_[VAL, DEV, FIT, TUNE]]
    dll = near.library(root / NEIGHBOR / "near_duplicate_retrieval.so")
    graph = near.build_graph(root, withheld, dll)
    rows = np.r_[FIT, TUNE]
    lengths = np.diff(masks["seed_ptr"])[rows]
    ptr = np.r_[0, lengths.cumsum()].astype(np.int64)
    visible = np.concatenate([ensemble.base.seeds(row) for row in rows]).astype(np.int32)
    scenario = masks["scenario"][rows].astype(np.uint8)
    titles = np.where(near.HAS_TITLE[scenario], graph[3][masks["pl"][rows]], -1).astype(np.int32)
    return near.retrieve_queries(dll, graph, SimpleNamespace(threads=threads), ptr, visible, scenario, titles)[:4]


def run(args):
    start = monotonic()
    root = args.root
    ensemble = Ensemble(root, args.challenger, args.threads)
    song = np.load(root / "feat/track_song2.npy", mmap_mode="r", allow_pickle=False)
    counts = np.bincount(song)
    if len(song) != len(ensemble.base.artist):
        raise ValueError("Canonical groups do not align with the track catalog.")
    with np.load(root / "proc/holdout.npz", allow_pickle=False) as archive:
        masks = {key: archive[key] for key in ("pl", "scenario", "seed_ptr")}
    dev = development_matches(ensemble, masks, args.threads)
    numeric, labels, prior, weights = [], [], [], []
    for _, row, (ids, scores), *_ in runs(ensemble, FIT, [v[:len(FIT)] for v in dev], original=False):
        keys, _, _, frame, margin, _ = aggregate(ids, scores, ensemble.alt, row, song, counts)
        truth = ensemble.base.truth(row)
        numeric.append(frame)
        labels.append(np.isin(keys, song[truth]))
        prior.append(margin)
        weights.append(np.full(len(keys), 180 / len(keys) * np.clip((35 / len(truth)) ** .30, .4, 2.5)))
    dm = xgb.DMatrix(np.concatenate(numeric), label=np.concatenate(labels), base_margin=np.concatenate(prior),
                     weight=np.concatenate(weights), nthread=args.threads)
    model = xgb.train(dict(tree_method="hist", objective="binary:logitraw", max_depth=3, reg_lambda=12,
                           min_child_weight=75, max_bin=96, eta=.075, subsample=.86, colsample_bytree=.85,
                           nthread=args.threads, seed=911), dm, num_boost_round=80)
    args.output.mkdir(parents=True, exist_ok=False)
    model.save_model(args.output / "group.ubj")
    print(f"Grouped and fitted {len(FIT):,} queries in {monotonic()-start:.0f}s", flush=True)
    test = infer(ensemble, model, TUNE, [v[len(FIT):] for v in dev], song, counts, AMOUNTS, original=False)
    first = TUNE < 68000
    calibration = [scored(ensemble.base, TUNE[first], a[first])["overall"] for a in test]
    confirmation = [scored(ensemble.base, TUNE[~first], a[~first])["overall"] for a in test]
    picked = max(range(len(AMOUNTS)), key=lambda k: (calibration[k]["score"], -k))
    if confirmation[picked]["score"] <= confirmation[0]["score"]:
        picked = 0
    amount = AMOUNTS[picked]
    near_path = root / NEIGHBOR / "near_duplicate_expanded_shortlists.npz"
    with np.load(near_path, allow_pickle=False) as archive:
        if not np.array_equal(archive["rows"][-len(VAL):], VAL):
            raise ValueError("The archived candidate matches no longer align.")
        matches = [archive[name][-len(VAL):] for name in ("ids", "scores", "confidence", "exact")]
    valid = infer(ensemble, model, VAL, matches, song, counts, (0., amount), original=True)
    old, new = [scored(ensemble.base, VAL, a) for a in valid]
    expected = {"larger-union": .22682528422653145, "wider-union": .226758719868173}[args.challenger]
    if not np.isclose(old["overall"]["score"], expected, atol=1e-10, rtol=0):
        raise ValueError(f"Expected the archived {expected:.12f} replay, saw {old['overall']['score']:.12f}")
    report = {"base_model": args.challenger, "train_rows": [60000, 66000], "calibration_rows": [66000, 70000],
              "weights": AMOUNTS, "calibration": calibration, "confirmation": confirmation, "selected_weight": amount,
              "validation": {"incumbent": old, "canonical_group": new}}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value["overall"] for key, value in report["validation"].items()}), flush=True)
    if args.submission and new["overall"]["score"] > expected:
        catalog, ids, title = test_store(root, ensemble.base, args.threads)
        test_store(root, ensemble.alt, args.threads)
        near = ensemble.near
        graph = near.build_graph(root, masks["pl"][np.r_[VAL, DEV]], near.library(root / NEIGHBOR / "near_duplicate_retrieval.so"), extra_titles=title)
        offsets = np.ascontiguousarray(ensemble.base.masks["seed_ptr"], dtype=np.int64)
        visible = np.ascontiguousarray(ensemble.base.masks["seed_idx"], dtype=np.int32)
        sparse = near.retrieve_queries(near.library(root / NEIGHBOR / "near_duplicate_retrieval.so"), graph, args,
                                       offsets, visible, ensemble.base.masks["scenario"], graph[-1])[:4]
        rows = np.arange(len(ids))
        ranks = infer(ensemble, model, rows, sparse, song, counts, (amount,), original=True)[0]
        report["submission_sha256"] = write_submission(root, args.submission, ensemble.base, catalog, ids, ranks)
        (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--submission", type=Path)
    parser.add_argument("--challenger", choices=("larger-union", "wider-union"), default="larger-union")
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
