"""Resolve predicted code buckets by exact B+C score and evaluate at equal width."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import xgboost as xgb

import adaptive_near_blend as adaptive
from export_interest_union import load_near, rank, scored
from interest_union import InterestStore
from scenario_union import DEV as NEAR_DEV, NEIGHBOR
from tail_ceiling import DISCOUNT, IDEAL, load, summarize
from train_masked_codes import CODES, DEV, TOP, VAL


WIDTH = 120
BIASES = (0.0, 0.75)
STRENGTHS = (0.0, .04, .08, .12, .18)
FROZEN = .2266774409714323


def resolve(root, codes, masks, rows, chosen, certainty):
    started = monotonic()
    queries = load(root, "nn/out_v2/q_holdout.npy")
    items = load(root, "nn/out_v2/item_emb.npy")
    bias = load(root, "nn/out_v2/item_bias.npy")
    coded = np.flatnonzero(codes >= 0).astype(np.int32)
    catalog = coded[np.argsort(codes[coded], kind="stable")]
    bounds = np.r_[0, np.bincount(codes[catalog], minlength=CODES).cumsum()]
    flats = chosen.ravel()
    requests = np.argsort(flats, kind="stable")
    splits = np.r_[0, np.bincount(flats, minlength=CODES).cumsum()]
    visible = [masks["seed_idx"][masks["seed_ptr"][row]:masks["seed_ptr"][row + 1]] for row in rows]
    scores = np.full((len(rows), TOP, WIDTH), -np.inf, dtype=np.float32)
    indices = np.full(scores.shape, -1, dtype=np.int32)
    for code in np.flatnonzero(np.diff(splits)):
        pool = catalog[bounds[code]:bounds[code + 1]]
        if not len(pool):
            continue
        positions = requests[splits[code]:splits[code + 1]]
        vectors = items[pool].astype(np.float32)
        item_bias = bias[pool]
        limit = min(WIDTH, len(pool))
        for first in range(0, len(positions), 80):
            request = positions[first:first + 80]
            slot, column = request // TOP, request % TOP
            factual = queries[rows[slot]] @ vectors.T + item_bias
            for i, lookup in enumerate(slot):
                if len(visible[lookup]):
                    hit = np.searchsorted(pool, visible[lookup])
                    valid = hit < len(pool)
                    valid[valid] &= pool[hit[valid]] == visible[lookup][valid]
                    factual[i, hit[valid]] = -np.inf
            top = np.argpartition(-factual, limit - 1, axis=1)[:, :limit]
            values = np.take_along_axis(factual, top, axis=1)
            scores[slot, column, :limit] = values
            indices[slot, column, :limit] = np.where(np.isfinite(values), pool[top], -1)
    ids = np.full((len(BIASES), len(rows), WIDTH), -1, dtype=np.int32)
    values = np.zeros(ids.shape, dtype=np.float32)
    relative = certainty - certainty[:, :1]
    for i, (factual, track) in enumerate(zip(scores, indices, strict=True)):
        track = track.ravel()
        for j, mix in enumerate(BIASES):
            strength = (factual + mix * relative[i, :, None]).ravel()
            shortlist = np.argpartition(-strength, WIDTH - 1)[:WIDTH]
            shortlist = shortlist[np.isfinite(strength[shortlist])]
            order = shortlist[np.lexsort((track[shortlist], -strength[shortlist]))]
            if len(order):
                raw = strength[order]
                values[j, i, :len(order)] = np.exp((raw - raw[0]) / max(.1, raw[0] - raw[-1]) * 2.4)
                ids[j, i, :len(order)] = track[order]
    print(f"Exact B+C resolution of {len(chosen):,} playlists took {monotonic() - started:.1f}s", flush=True)
    for i in range(len(rows)):
        if np.isin(ids[:, i], visible[i]).any():
            raise ValueError("Resolver returned a visible song.")
    return ids, values


def stable_unique(items):
    items = items[items >= 0]
    return items[np.sort(np.unique(items, return_index=True)[1])]


def oracle(masks, raw, latent, generated, rows, graph=None):
    modes = ("v3_and_BC", "equal_width", "additive") + (("old_code_transitions",) if graph is not None else ())
    values = np.empty((len(modes), len(rows), 2), dtype=np.float64)
    novel = 0
    for i, row in enumerate(rows):
        truth = np.unique(masks["hid_idx"][masks["hid_ptr"][row]:masks["hid_ptr"][row + 1]])
        base = stable_unique(raw[row])
        tail = stable_unique(latent[row, :500])
        tail = tail[~np.isin(tail, base)]
        keep = max(0, len(tail) - WIDTH)
        old = np.r_[base, tail]
        preserved = np.r_[base, tail[:keep]]
        novel_count = np.isin(truth, generated[i]) & ~np.isin(truth, old)
        novel += int(novel_count.sum())
        candidate = np.r_[generated[i], tail[keep:]]
        candidate = stable_unique(candidate)
        candidate = candidate[~np.isin(candidate, preserved)][:len(tail) - keep]
        equal = np.r_[preserved, candidate]
        if len(equal) != len(old) or len(np.unique(equal)) != len(equal):
            raise ValueError("The candidate experiment changed the equal-width retrieval budget.")
        candidates = (old, equal, np.r_[old, generated[i]])
        if graph is not None:
            candidates = (*candidates, np.r_[old, graph[i]])
        for j, ranked in enumerate(candidates):
            n = min(50, np.isin(truth, ranked).sum())
            values[j, i] = (IDEAL[n] / IDEAL[min(50, len(truth))], n / len(truth))
    scenarios = masks["scenario"][rows]
    return {"oracle": {key: summarize(value, scenarios) for key, value in zip(modes, values, strict=True)},
            "novel_hidden_track_hits": novel}


def frozen_reference(root, rows, args, *, original):
    checkpoint = root / "experiment_parallel/research_next/multiinterest/ablation"
    gate_path = checkpoint.parent / "adaptive-near"
    recipe = json.loads((checkpoint / "recipe.json").read_text())
    gate_recipe = json.loads((gate_path / "metrics.json").read_text())["selected"]
    near = load_near(root)
    folder = root / NEIGHBOR
    policy = json.loads((folder / "near_duplicate_expanded_results.json").read_text())["policy"]
    store = InterestStore(root)
    settings = {"device": "cpu", "nthread": args.threads}
    ranker = xgb.Booster(model_file=str(checkpoint / "model.ubj"), params=settings)
    gate = xgb.Booster(model_file=str(gate_path / "gate.ubj"), params=settings)
    trees, weight = recipe["trees"], recipe["dense_union_weight"]
    if original:
        with load(root, folder.relative_to(root) / "near_duplicate_expanded_shortlists.npz") as archive:
            if not np.array_equal(archive["rows"], np.r_[NEAR_DEV, VAL]):
                raise ValueError("Frozen near-duplicate validation rows changed.")
            source = [archive[name][-len(VAL):] for name in ("ids", "scores", "confidence", "exact")]
        with np.load(checkpoint / "validation_ranks.npz", allow_pickle=False) as archive:
            if not np.array_equal(archive["rows"], rows):
                raise ValueError("Frozen multi-interest validation rankings changed.")
            predictions = archive["ids"][:, :50].copy()
    else:
        with load(root, "proc/holdout.npz") as archive:
            held = archive["pl"]
            lengths = archive["seed_ptr"][rows + 1] - archive["seed_ptr"][rows]
        dll = near.library(folder / "near_duplicate_retrieval.so")
        excluded = np.unique(np.r_[VAL, NEAR_DEV, rows])
        graph = near.build_graph(root, held[excluded], dll)
        ptr = np.r_[0, lengths.cumsum()].astype(np.int64)
        seeds = np.concatenate([store.seeds(row) for row in rows]).astype(np.int32)
        scenario = store.masks["scenario"][rows].astype(np.uint8)
        titles = np.where(near.HAS_TITLE[scenario], graph[3][held[rows]], -1).astype(np.int32)
        source = near.retrieve_queries(dll, graph, args, ptr, seeds, scenario, titles)[:4]
        del graph
        predictions, _ = rank(store, ranker, rows, trees, weight, original=False, width=50)
    for i, _, fixed, features, slates in adaptive.slate_iterator(store, ranker, rows, source, policy, near, trees, weight,
                                                                 original=original):
        prior = np.array([fixed])
        gains = adaptive.gains(gate, features[None, :], prior)
        selected = adaptive.decisions(gains, prior, gate_recipe["threshold"], gate_recipe["max_action_jump"])[0]
        predictions[i] = slates[selected]
    return store, predictions


def evaluate(store, rows, frozen, extra, confidence, pairs):
    metrics = np.empty((len(pairs), len(rows), 2), dtype=np.float64)
    prior = (1 + np.arange(50)) ** -.7
    for i, row in enumerate(rows):
        truth = store.truth(row)
        for j, (mode, weight) in enumerate(pairs):
            if weight:
                tracks = extra[mode, i]
                valid = tracks >= 0
                ids, positions = np.unique(np.r_[frozen[i], tracks[valid]], return_inverse=True)
                votes = np.zeros(len(ids), dtype=np.float64)
                votes[positions[:50]] = (1 - weight) * prior
                votes[positions[50:]] += weight * confidence[mode, i, valid]
                order = np.lexsort((ids, -votes))[:50]
                selected = ids[order]
            else:
                selected = frozen[i]
            hits = np.isin(selected, truth)
            metrics[j, i] = (hits @ DISCOUNT / IDEAL[min(50, len(truth))], hits.sum() / len(truth))
    return {pair: summarize(value, store.masks["scenario"][rows]) for pair, value in zip(pairs, metrics, strict=True)}


def run(args):
    tick = monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    root = args.root
    rows = np.r_[DEV, VAL]
    with np.load(args.predictions, allow_pickle=False) as archive:
        chosen, certainty = archive["codes"], archive["scores"]
        if (not np.array_equal(rows, archive["rows"]) or chosen.shape != (len(rows), TOP)
                or np.any((chosen < 0) | (chosen >= CODES)) or certainty.shape != chosen.shape):
            raise ValueError("Code predictions do not align with expected split rows.")
    codes = np.load(args.catalog, mmap_mode="r", allow_pickle=False)
    with load(root, "proc/holdout.npz") as archive:
        masks = {key: archive[key] for key in ("hid_ptr", "hid_idx", "seed_ptr", "seed_idx", "scenario")}
    ids, values = resolve(root, codes, masks, rows, chosen, certainty)
    np.savez_compressed(args.output / "candidates.npz", rows=rows, ids=ids, scores=values)
    raw = load(root, "feat/v3_holdout_cand.npy")
    latent = load(root, "nn/out_v2/holdout_ix.npy")
    old = root / "experiment_parallel/research_next/semantic_ids/results/development_validation.npz"
    with np.load(old, allow_pickle=False) as archive:
        if not np.array_equal(archive["rows"][-len(VAL):], VAL):
            raise ValueError("Transition-code validation rows changed.")
        graph = archive["candidates"][1, -len(VAL):]
    split = len(DEV)
    report = {"development_rows": [66000, 70000], "validation_rows": [0, len(VAL)], "candidate_width": WIDTH,
              "development_oracle": {str(BIASES[i]): oracle(masks, raw, latent, mode[:split], DEV) for i, mode in enumerate(ids)},
              "validation_oracle": {str(BIASES[i]): oracle(masks, raw, latent, mode[split:], VAL, graph) for i, mode in enumerate(ids)}}
    (args.output / "oracle.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Equal-width oracle comparison ready in {monotonic() - tick:.1f}s", flush=True)
    store, dev = frozen_reference(root, DEV, args, original=False)
    options = tuple((mode, weight) for mode in range(len(BIASES)) for weight in STRENGTHS if mode == 0 or weight > 0)
    development = evaluate(store, DEV, dev, ids[:, :split], values[:, :split], options)
    choice = max(development, key=lambda a: (development[a]["overall"]["score"], -a[1], -a[0]))
    print(f"Independent top50 development selected {choice} after {monotonic() - tick:.1f}s", flush=True)
    store, validation = frozen_reference(root, VAL, args, original=True)
    control = scored(store, VAL, validation)
    if not np.isclose(control["overall"]["score"], FROZEN, atol=1e-12, rtol=0):
        raise ValueError(f"Expected frozen adaptive-near {FROZEN:.12f} but replay got {control['overall']['score']:.12f}.")
    validation_results = evaluate(store, VAL, validation, ids[:, split:], values[:, split:], tuple(dict.fromkeys(((0, 0.0), choice))))
    report.update(selected={"semantic_bias": BIASES[choice[0]], "weight": choice[1]},
                  development={f"{BIASES[a]:.2f}_{b:.2f}": r for (a, b), r in development.items()},
                  baseline=control, challenger=validation_results[choice], seconds=monotonic() - tick)
    del store
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key]["overall"] for key in ("baseline", "challenger")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
