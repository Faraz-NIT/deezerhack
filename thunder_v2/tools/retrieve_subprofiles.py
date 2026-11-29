"""Expand Deezer candidates using subprofiles of diverse visible tracks."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from adapt_neural_retrieval import oracle, retrieve, seed_matrix


DEV = np.arange(63_000, 67_000)
VALIDATION = np.arange(10_000)
MAIN = 400
EXTRA = 100
PROBE = 240


def branch_queries(q, seed, items, mode):
    visible = seed >= 0
    song = F.normalize(items[seed.clamp_min(0)].float(), dim=2)
    first = torch.arange(len(seed), device=seed.device)
    size = visible.sum(dim=1)
    has_profile = size >= 5
    if mode == "temporal":
        position = torch.arange(seed.shape[1], device=seed.device).expand_as(visible)
        group = position >= (size[:, None] // 2)
    else:
        pairs = song @ song.transpose(1, 2)
        allowed = visible[:, :, None] & visible[:, None, :]
        remote = pairs.masked_fill(~allowed, 2).flatten(1).argmin(dim=1)
        left = song[first, remote // seed.shape[1]]
        right = song[first, remote % seed.shape[1]]
        group = (song * (left - right)[:, None, :]).sum(dim=2) > 0
    groups = [visible & group, visible & ~group]
    good = has_profile & (groups[0].sum(dim=1) > 1) & (groups[1].sum(dim=1) > 1)
    centroid = (song * visible[:, :, None]).sum(dim=1) / size[:, None].clamp_min(1)
    norm = q.norm(dim=1, keepdim=True)
    for mask in groups:
        prototype = (song * mask[:, :, None]).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
        difference = (prototype - centroid) * norm * 0.52
        yield q + difference * good[:, None]


def mixed(old, a, b, extra):
    keep = old.shape[1] - extra
    combined = np.empty_like(old)
    combined[:, :keep] = old[:, :keep]
    for i, (origin, x, y) in enumerate(zip(old, a, b, strict=True)):
        selected = set(origin[:keep].tolist())
        pool = np.r_[np.column_stack((x, y)).reshape(-1), origin[keep:]]
        appended = []
        for track in pool:
            if track >= 0 and track not in selected:
                selected.add(track)
                appended.append(track)
                if len(appended) == extra:
                    break
        if len(appended) != extra:
            raise ValueError("Not enough distinct candidates to fill the profile budget.")
        combined[i, keep:] = appended
    return combined


def run(args):
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    start = monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.root / "nn/out_v2"
    queries = np.load(source / "q_holdout.npy", mmap_mode="r", allow_pickle=False)
    old_candidates = np.load(source / "holdout_ix.npy", mmap_mode="r", allow_pickle=False)
    raw = np.load(args.root / "feat/v3_holdout_cand.npy", mmap_mode="r", allow_pickle=False)
    with np.load(args.root / "proc/holdout.npz", allow_pickle=False) as archive:
        h = {name: archive[name] for name in ("seed_ptr", "seed_idx", "hid_ptr", "hid_idx", "scenario")}
    embeddings = torch.as_tensor(np.load(source / "item_emb.npy", mmap_mode="c", allow_pickle=False), device="cuda")
    bias = torch.as_tensor(np.load(source / "item_bias.npy", allow_pickle=False), device="cuda").half()

    def candidates(rows, mode):
        seeds = seed_matrix(rows, h["seed_ptr"], h["seed_idx"])
        active = (seeds >= 0).sum(axis=1) >= 5
        if mode == "temporal":
            active &= h["scenario"][rows] != 5
        subset = torch.as_tensor(seeds[active], device="cuda")
        q = torch.as_tensor(queries[rows[active]], device="cuda")
        archived = old_candidates[rows, :MAIN + EXTRA]
        branches, candidate_scores = [], []
        for q_alt in branch_queries(q, subset, embeddings, mode):
            ids, scores = retrieve(q_alt, embeddings, bias, seeds[active], PROBE, args.batch)
            branches.append(ids)
            candidate_scores.append(scores)
        return active, archived, branches, candidate_scores

    report = {"development": {"reference": oracle(raw, old_candidates[DEV, :MAIN + EXTRA], DEV, h)}}
    best = report["development"]["reference"]["oracle_recall"], None, 0
    for mode in ("temporal", "clustered"):
        active, archived, ids, _ = candidates(DEV, mode)
        any_union = archived.copy()
        for count in (50, 100, 150):
            any_union[active] = mixed(archived[active], *ids, count)
            result = oracle(raw, any_union, DEV, h)
            report["development"][f"{mode}_{count}"] = result
            if result["oracle_recall"] > best[0]:
                best = result["oracle_recall"], mode, count
        print(mode, {k: v for k, v in report["development"].items() if k.startswith(mode)}, flush=True)
    _, mode, count = best
    report["mode"], report["extra"] = mode, count
    report["validation"] = {"reference": oracle(raw, old_candidates[VALIDATION, :MAIN + EXTRA], VALIDATION, h)}
    if mode is not None:
        active, archived, ids, scores = candidates(VALIDATION, mode)
        chosen = archived.copy()
        chosen[active] = mixed(archived[active], *ids, count)
        report["validation"]["selected"] = oracle(raw, chosen, VALIDATION, h)
        comprehensive = np.full((len(VALIDATION), archived.shape[1] + sum(value.shape[1] for value in ids)), -1, np.int32)
        comprehensive[:, :archived.shape[1]] = archived
        comprehensive[active, archived.shape[1]:] = np.column_stack(ids)
        report["validation"]["comprehensive"] = oracle(raw, comprehensive, VALIDATION, h)
        np.savez_compressed(args.output / "validation_candidates.npz", rows=VALIDATION[active],
                            left_ids=ids[0], left_scores=scores[0], right_ids=ids[1], right_scores=scores[1], selected=chosen)
    report["seconds"] = monotonic() - start
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=192)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.batch, args.threads) < 1:
        parser.error("Batch size and thread count must be positive.")
    run(args)


if __name__ == "__main__":
    main()
