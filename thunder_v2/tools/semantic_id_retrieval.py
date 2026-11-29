"""Predict collaborative code pairs, then resolve buckets with the frozen two-tower model."""

import argparse
import ctypes
import json
from pathlib import Path
from time import monotonic

import numpy as np

from higher_order_graph import BASE_SCORE, DEV, HEAD, VAL, benchmark, policy
from tail_ceiling import SCENARIOS, load, summarize


COARSE = 192
FINE = 32
CODES = COARSE * FINE
SEMANTIC_BIASES = (0.0, 0.75, 1.5)


def unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-7)


def assignment(values, centers, bias):
    return (values @ centers.T + bias).argmax(axis=1)


def fit_codebook(values, size, rng, *, spherical):
    centers = values[rng.choice(len(values), size=size, replace=False)].copy()
    for _ in range(9):
        bias = 0 if spherical else -.5 * (centers * centers).sum(axis=1)
        member = assignment(values, centers, bias)
        count = np.bincount(member, minlength=size)
        center_sum = np.zeros_like(centers)
        np.add.at(center_sum, member, values)
        centers = center_sum / np.maximum(count, 1)[:, None].astype(np.float32)
        empty = count == 0
        if empty.any():
            centers[empty] = values[rng.choice(len(values), size=empty.sum(), replace=False)]
        if spherical:
            centers = unit(centers)
    return centers


def quantize(root, output, count, seed):
    rng = np.random.default_rng(seed)
    vectors = load(root, "proc/collab_i8.npy")
    available = load(root, "proc/collab_scale.npy") > 0
    if vectors.shape != (len(count), 128) or available.shape != count.shape:
        raise ValueError("The collaborator embedding catalog is out of alignment.")
    eligible = np.flatnonzero(available & (count > 0))
    sample_ids = rng.choice(eligible, min(65_536, len(eligible)), replace=False)
    sample = unit(vectors[sample_ids].astype(np.float32))
    coarse = fit_codebook(sample, COARSE, rng, spherical=True)
    first = assignment(sample, coarse, 0)
    fine = fit_codebook(sample - coarse[first], FINE, rng, spherical=False)
    fine_bias = -.5 * (fine * fine).sum(axis=1)
    codes = np.full(len(vectors), -1, dtype=np.int32)
    for start in range(0, len(vectors), 65_536):
        stop = min(start + 65_536, len(vectors))
        item = np.flatnonzero(available[start:stop]) + start
        vec = unit(vectors[item].astype(np.float32))
        a = assignment(vec, coarse, 0)
        b = assignment(vec - coarse[a], fine, fine_bias)
        codes[item] = (a * FINE + b).astype(np.int32)
    np.savez(output / "codebooks.npz", coarse=coarse, residual=fine)
    np.save(output / "catalog_codes.npy", codes, allow_pickle=False)
    return codes


def transitions(root, library, codes, hidden, threads):
    offsets = np.ascontiguousarray(load(root, "proc/train_indptr.npy"), dtype=np.int64)
    items = np.ascontiguousarray(load(root, "proc/train_indices.npy"), dtype=np.int32)
    include = np.ones(len(offsets) - 1, dtype=np.uint8)
    held = hidden["pl"]
    if (np.any(held < 0) or np.any(held >= len(include)) or len(np.unique(held)) != len(held)
            or offsets[0] != 0 or offsets[-1] != len(items) or np.any(np.diff(offsets) < 0)
            or np.any(items < 0) or np.any(items >= len(codes))):
        raise ValueError("Invalid playlist CSR or holdout IDs.")
    include[held] = 0
    matrix = np.zeros((CODES, CODES), dtype=np.float32)
    train = ctypes.CDLL(str(library.resolve())).train_code_transitions
    nd = lambda t: np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS")
    train.argtypes = [ctypes.c_int] * 4 + [nd(t) for t in (np.int64, np.int32, np.uint8, np.int32, np.float32)]
    train.restype = None
    train(len(include), CODES, 10, threads, offsets, items, include, codes, matrix)
    return matrix


def buckets(codes, count):
    tracks = np.flatnonzero(codes >= 0)
    order = np.lexsort((tracks, -count[tracks], codes[tracks]))
    tracks = tracks[order].astype(np.int32)
    offsets = np.r_[0, np.cumsum(np.bincount(codes[tracks], minlength=CODES))]
    return [tracks[start:min(stop, start + 1350)] for start, stop in zip(offsets[:-1], offsets[1:], strict=True)]


def candidates(root, rows, codes, matrix, catalog, masks, latent):
    queries = load(root, "nn/out_v2/q_holdout.npy")
    embedding = load(root, "nn/out_v2/item_emb.npy")
    bias = load(root, "nn/out_v2/item_bias.npy")
    if len(embedding) != len(bias) or len(bias) != len(codes) or queries.shape != (110_000, embedding.shape[1]):
        raise ValueError("Two-tower arrays must align with query and track IDs.")
    popularity = matrix.sum(axis=0) + 1.
    regularizer = popularity ** -.32
    forward = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1.)
    backward = (matrix / np.maximum(matrix.sum(axis=0, keepdims=True), 1.)).T
    ambient = popularity / popularity.sum()
    base_groups = np.asarray([len(group) > 0 for group in catalog])
    chosen_count = min(12, int(base_groups.sum()))
    if not chosen_count:
        raise ValueError("The semantic catalog contains no usable code bucket.")
    requested = [[] for _ in catalog]
    code_offset = np.zeros((len(rows), chosen_count), dtype=np.float32)
    visible_sets = []
    ids = np.full((len(SEMANTIC_BIASES), len(rows), HEAD), -1, dtype=np.int32)
    scores = np.zeros(ids.shape, dtype=np.float32)
    for slot, row in enumerate(rows):
        visible = masks["seed_idx"][masks["seed_ptr"][row]:masks["seed_ptr"][row + 1]]
        visible_sets.append(visible)
        selected = codes[visible]
        weights = .94 ** np.arange(len(visible) - 1, -1, -1, dtype=np.float32)
        scenario = masks["scenario"][row]
        if scenario == 5:
            weights.fill(1.)
        if not np.any(selected >= 0):
            native = latent[row, :20]
            native = native[native >= 0]
            selected = codes[native]
            weights = np.exp(-.14 * np.arange(len(selected), dtype=np.float32))
        okay = selected >= 0
        if not okay.any():
            continue
        selected, weights = selected[okay], weights[okay]
        p = np.average(forward[selected], weights=weights, axis=0)
        other = np.average(backward[selected], weights=weights, axis=0)
        mix = .5 if scenario in (0, 5) else .18
        likelihood = np.maximum((1 - mix) * p + mix * other + .08 * ambient, 1e-12) * regularizer
        likelihood[~base_groups] = 0
        chosen = np.argsort(-likelihood, kind="stable")[:chosen_count]
        code_score = np.log(np.maximum(likelihood[chosen], 1e-12))
        code_offset[slot] = code_score - code_score[0]
        for position, index in enumerate(chosen):
            requested[index].append((slot, position))
    bucket_ids = np.full((len(rows), chosen_count, HEAD), -1, dtype=np.int32)
    bucket_scores = np.full(bucket_ids.shape, -np.inf, dtype=np.float32)
    for code, request in enumerate(requested):
        if not request:
            continue
        pool = catalog[code]
        position = np.asarray(request, dtype=np.int64)
        item_vectors = embedding[pool].astype(np.float32)
        item_bias = bias[pool]
        take = min(HEAD, len(pool))
        for start in range(0, len(position), 128):
            slots, columns = position[start:start + 128].T
            factual = queries[rows[slots]] @ item_vectors.T + item_bias
            for j, slot in enumerate(slots):
                factual[j, np.isin(pool, visible_sets[slot])] = -np.inf
            top = np.argpartition(-factual, take - 1, axis=1)[:, :take]
            top_scores = np.take_along_axis(factual, top, axis=1)
            bucket_scores[slots, columns, :take] = top_scores
            bucket_ids[slots, columns, :take] = np.where(np.isfinite(top_scores), pool[top], -1)
        if code % 1500 == 1499:
            print(f"Scored {code + 1:,} semantic buckets", flush=True)
    for slot, (pool, factual) in enumerate(zip(bucket_ids, bucket_scores, strict=True)):
        for i, scale in enumerate(SEMANTIC_BIASES):
            raw = (factual + scale * code_offset[slot, :, None]).ravel()
            pool_flat = pool.ravel()
            order = np.argpartition(-raw, HEAD - 1)[:HEAD]
            order = order[np.isfinite(raw[order])]
            if len(order):
                order = order[np.lexsort((pool_flat[order], -raw[order]))]
                ids[i, slot, :len(order)] = pool_flat[order]
                logits = raw[order]
                scores[i, slot, :len(order)] = np.exp((logits - logits[0]) / max(float(logits[0] - logits[-1]), .1) * 2.4)
    return ids, scores


def run(args):
    start = monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    with load(args.root, "proc/holdout.npz") as archive:
        masks = {name: archive[name] for name in ("pl", "seed_ptr", "seed_idx", "hid_ptr", "hid_idx", "scenario")}
    with load(args.root, "feat/item_stats.npz") as stats:
        count = stats["cnt"]
    cached = args.output / "catalog_codes.npy"
    codes = np.load(cached, allow_pickle=False) if args.reuse_codes and cached.is_file() else quantize(args.root, args.output, count, 260)
    print(f"Quantized {int((codes >= 0).sum()):,} tracks after {monotonic() - start:.1f}s", flush=True)
    matrix = transitions(args.root, args.library, codes, masks, args.threads)
    print(f"Counted non-holdout code transitions after {monotonic() - start:.1f}s", flush=True)
    latent = load(args.root, "nn/out_v2/holdout_ix.npy")
    rows = np.r_[DEV, VAL]
    ids, scores = candidates(args.root, rows, codes, matrix, buckets(codes, count), masks, latent)
    np.savez_compressed(args.output / "development_validation.npz", rows=rows, candidates=ids, scores=scores,
                        semantic_biases=np.asarray(SEMANTIC_BIASES))
    raw = load(args.root, "feat/v3_holdout_cand.npy")
    oof = load(args.root, "xenc/v3_x3a_f3of5_s0_oof.npy")
    dev, _, _ = benchmark(DEV, masks, raw, latent, (raw[DEV], oof[DEV - 70_000]), (ids[:, :len(DEV)], scores[:, :len(DEV)]))
    recipe = policy(dev, masks["scenario"][DEV])
    for selection in recipe.values():
        selection.pop("propagation_mix")
        selection["semantic_bias"] = SEMANTIC_BIASES[selection["variant"]]
    path = "experiment_parallel/residual-xenc3/validation_"
    refs = (load(args.root, path + "ids.npy"), load(args.root, path + "scores.npy"))
    values, _, upper = benchmark(VAL, masks, raw, latent, refs, (ids[:, len(DEV):], scores[:, len(DEV):]), oracle=True)
    scenarios = masks["scenario"][VAL]
    baseline = summarize(values[:, 0, 0], scenarios)
    if abs(baseline["overall"]["score"] - BASE_SCORE) > 1e-10:
        raise ValueError("The frozen XGBoost checkpoint failed to reproduce.")
    selected = values[:, 0, 0].copy()
    for scenario, name in enumerate(SCENARIOS):
        selection = recipe[name]
        keep = scenarios == scenario
        selected[keep] = values[keep, selection["variant"], selection["weight"]]
    variants = ["baseline", *(f"semantic_bias_{weight:.2f}" for weight in SEMANTIC_BIASES)]
    report = {"baseline": baseline, "selected": summarize(selected, scenarios), "policy": recipe,
              "oracle": {source: {variant: summarize(upper[:, i, j], scenarios) for j, variant in enumerate(variants)}
                         for i, source in enumerate(("v3", "v3+neural500"))},
              "development_rows": [int(DEV[0]), int(DEV[-1] + 1)], "validation_rows": [0, len(VAL)],
              "catalog_tracks_with_code": int((codes >= 0).sum()), "seconds": monotonic() - start}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key]["overall"] for key in ("baseline", "selected")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--reuse-codes", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
