"""Recover new tracks by feeding independent cross-encoder predictions into dense retrieval."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from adapt_neural_retrieval import retrieve, seed_matrix
from tail_ceiling import IDEAL, summarize


DEV = np.arange(70_000, 80_000)
VAL = np.arange(10_000)
NATIVE = "experiment_parallel/research_next/artist_layer/native_depth.npz"
NEAR = "experiment_parallel/goal026/retrieval/near_duplicate_expanded_shortlists.npz"
BUDGET = 100
PLANS = ((.18, 0.), (.33, 0.), (.18, .35), (.33, .35))


def feedback_tracks(raw, logits, native):
    rank = np.argsort(-np.where(np.isfinite(logits) & (raw >= 0), logits, -np.inf), axis=1, kind="stable")
    ordered = np.take_along_axis(raw, rank, axis=1)
    positives = ordered[:, :12]
    neg = np.full_like(positives, -1)
    for i, (prior, sequence) in enumerate(zip(native, ordered, strict=True)):
        removed = prior[np.isin(prior, sequence[150:]) & (prior >= 0)][:neg.shape[1]]
        neg[i, :len(removed)] = removed
    return positives, neg


def directions(tracks, items, decay):
    ids = torch.as_tensor(tracks, device=items.device)
    weights = torch.exp(-decay * torch.arange(ids.shape[1], device=items.device))[None, :] * (ids >= 0)
    embeddings = F.normalize(items[ids.clamp_min(0)].float(), dim=2, eps=1e-5)
    return (embeddings * weights[:, :, None]).sum(dim=1) / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)


def adjusted_queries(queries, items, scores, raw, native, plan):
    beta, gamma = plan
    positive, negative = feedback_tracks(raw, scores, native[:, :160])
    combined = directions(positive, items, .19) - gamma * directions(negative, items, .08)
    query_axis = F.normalize(queries, dim=1, eps=1e-6)
    tangent = combined - (combined * query_axis).sum(1, keepdim=True) * query_axis
    return queries + beta * queries.norm(dim=1, keepdim=True) * tangent


def infer(queries, items, bias, scores, raw, native, seeds, depth, batch, plan):
    queries = adjusted_queries(queries, items, scores, raw, native, plan)
    return retrieve(queries, items, bias, seeds, depth, batch)


def evaluate(rows, fixed, primary, filler, masks):
    values = np.empty((len(rows), 2), dtype=np.float64)
    added = 0
    ics = np.full((len(rows), BUDGET), -1, dtype=np.int32)
    for i, row in enumerate(rows):
        hidden = np.unique(masks["hid_idx"][masks["hid_ptr"][row]:masks["hid_ptr"][row + 1]])
        visited = set(fixed[i][fixed[i] >= 0].tolist())
        novel = []
        for track in np.r_[primary[i], filler[i]]:
            if track >= 0 and track not in visited:
                visited.add(track)
                novel.append(track)
                if len(novel) == BUDGET:
                    break
        ics[i, :len(novel)] = novel
        hit = np.isin(hidden, fixed[i])
        extra = np.isin(hidden, novel) & ~hit
        added += int(extra.sum())
        number = min(50, int((hit | extra).sum()))
        values[i] = IDEAL[number] / IDEAL[min(50, len(hidden))], number / len(hidden)
    return values, added, ics


def run(args):
    start = monotonic()
    root = args.root
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=False)
    expected = np.r_[DEV, VAL]
    with np.load(root / NATIVE, allow_pickle=False) as archive:
        if not np.array_equal(archive["rows"], expected):
            raise ValueError("Native-depth query rows do not align with the fixed splits.")
        native = archive["ids"]
    with np.load(root / NEAR, allow_pickle=False) as archive:
        if not np.array_equal(archive["rows"], expected):
            raise ValueError("Playlist matching uses a different split.")
        near = archive["ids"]
    with np.load(root / "proc/holdout.npz", allow_pickle=False) as archive:
        masks = {name: archive[name] for name in ("seed_ptr", "seed_idx", "hid_ptr", "hid_idx", "scenario")}

    def load(path):
        return np.load(root / path, mmap_mode="c", allow_pickle=False)

    source = "nn/out_v2"
    queries = load(f"{source}/q_holdout.npy")
    items = torch.as_tensor(load(f"{source}/item_emb.npy"), device="cuda")
    bias = torch.as_tensor(load(f"{source}/item_bias.npy"), device="cuda").half()
    candidate_tables = [load(f) for f in ("feat/v3_holdout_cand.npy", f"{source}/holdout_ix.npy",
                                           "nn/out_mm/holdout_ix.npy", "nn/out_mm/tail_holdout_ix.npy")]
    fixed = np.column_stack([*(table[expected] for table in candidate_tables), near])
    raw = candidate_tables[0]
    logits = load("xenc/v3_holdout_xenc3.npy")[:, :, 0]

    def predict(rows, plan, native_rows):
        q = torch.as_tensor(queries[rows], device="cuda")
        known = seed_matrix(rows, masks["seed_ptr"], masks["seed_idx"])
        return infer(q, items, bias, logits[rows], raw[rows], native_rows, known, 700, args.batch, plan)

    def record(scores, rows, novel):
        return {"selection": summarize(scores[:len(rows)//2], masks["scenario"][rows[:len(rows)//2]]),
                "confirmation": summarize(scores[len(rows)//2:], masks["scenario"][rows[len(rows)//2:]]),
                "overall": summarize(scores, masks["scenario"][rows]), "novel_hidden_tracks": novel}

    original, count, _ = evaluate(DEV, fixed[:len(DEV)], native[:len(DEV)], native[:len(DEV)], masks)
    development = {"native": record(original, DEV, count)}
    winner = None
    best = development["native"]["selection"]["overall"]["recall"]
    for plan in PLANS:
        ix, _ = predict(DEV, plan, native[:len(DEV)])
        values, count, _ = evaluate(DEV, fixed[:len(DEV)], ix, native[:len(DEV)], masks)
        case = record(values, DEV, count)
        development[str(plan)] = case
        recall = case["selection"]["overall"]["recall"]
        if recall > best:
            winner, best = plan, recall
        print(f"dev {plan}: {case['overall']['overall']} in {monotonic()-start:.1f}s", flush=True)
    if winner is not None and development[str(winner)]["confirmation"]["overall"]["recall"] <= development["native"]["confirmation"]["overall"]["recall"]:
        winner = None
    held = slice(len(DEV), None)
    values, hit, incumbent = evaluate(VAL, fixed[held], native[held], native[held], masks)
    validation = {"native": summarize(values, masks["scenario"][VAL]), "native_novel_hidden_tracks": hit}
    if winner is not None:
        indices, scores = predict(VAL, winner, native[held])
        values, hit, new = evaluate(VAL, fixed[held], indices, native[held], masks)
        validation.update(feedback=summarize(values, masks["scenario"][VAL]), feedback_novel_hidden_tracks=hit)
        np.savez_compressed(args.output / "validation_candidates.npz", rows=VAL, native=incumbent, feedback=new,
                            retrieved=indices, scores=scores)
    payload = {"extra_slots": BUDGET, "selected": winner, "development": development, "validation": validation,
               "seconds": monotonic()-start}
    (args.output / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({key: value.get("overall", value) if isinstance(value, dict) else value for key, value in validation.items()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.batch, args.threads) < 1:
        parser.error("Batch and thread counts must be positive.")
    run(args)


if __name__ == "__main__":
    main()
