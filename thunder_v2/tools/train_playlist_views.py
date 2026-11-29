"""Align masked playlist queries to full training playlists and semantic neighbors."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from adapt_neural_retrieval import Adapter, oracle, retrieve, seed_matrix
from retrieve_subprofiles import mixed
from thunder_residual import rank_metrics


DEV = np.arange(66_000, 69_000)
VALIDATION = np.arange(10_000)
FIT = np.r_[10_000:50_000, 80_000:110_000]


def train_phase(model, optimizer, inputs, teacher, scenarios, epochs, batch, seed, label, start):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    for epoch in range(epochs):
        losses = torch.zeros((), device="cuda")
        model.train()
        for ids in torch.randperm(len(inputs), generator=rng, device="cuda").split(batch):
            anchor = inputs[ids].float()
            target = F.normalize(teacher[ids].float(), dim=1)
            guess = model(anchor, scenarios[ids])
            candidate = F.normalize(anchor + guess, dim=1)
            logits = candidate @ target.T / 0.08
            pair = torch.arange(len(ids), device="cuda")
            semantic = (target @ target.T).masked_fill(torch.eye(len(ids), dtype=torch.bool, device="cuda"), -1.0)
            similarity, neighbor = semantic.max(dim=1)
            weak = ((similarity - 0.70) / 0.25).clamp(0.0, 1.0) * 0.25
            log_prob = F.log_softmax(logits, dim=1)
            loss = (-log_prob[pair, pair] * (1 - weak) - log_prob[pair, neighbor] * weak).mean()
            loss += 0.35 * (1 - (candidate * target).sum(1)).mean()
            loss += 0.55 * (guess.norm(dim=1) / anchor.norm(dim=1).clamp_min(1e-5)).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            losses += loss.detach()
        print(f"{label} epoch {epoch+1} | loss {float(losses) / int(np.ceil(len(inputs) / batch)):.5f} | {monotonic() - start:.0f}s", flush=True)


def tensor(path, indices=None):
    values = np.load(path, mmap_mode="c", allow_pickle=False)
    return torch.as_tensor(values if indices is None else values[indices], device="cuda")


def run(args):
    t0 = monotonic()
    rng = np.random.default_rng(4752)
    torch.manual_seed(4752)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=False)
    root = args.root
    source = root / "nn/out_v2"
    with np.load(root / "proc/holdout.npz", allow_pickle=False) as archive:
        h = {key: archive[key] for key in ("pl", "scenario", "hid_ptr", "hid_idx", "seed_ptr", "seed_idx")}
    ptr = np.load(root / "proc/train_indptr.npy", mmap_mode="r", allow_pickle=False)
    keep = np.diff(ptr) > 10
    keep[h["pl"]] = False
    pair = np.sort(rng.choice(np.flatnonzero(keep), args.pairs, replace=False))
    if np.isin(pair, h["pl"]).any() or np.isin(FIT, np.r_[DEV, VALIDATION]).any():
        raise ValueError("Playlist-view training intersects a frozen evaluation set.")
    fit = np.sort(rng.choice(FIT, args.fit, replace=False))
    early, full, visible_path = [source / name for name in ("p_train_pref10.npy", "p_train_full.npy", "q_holdout.npy")]
    prefix = tensor(early, pair)
    teacher = tensor(full, pair)
    model = Adapter(prefix.shape[1]).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00055, weight_decay=.02)
    train_phase(model, optimizer, prefix, teacher, torch.full((len(pair),), 4, device="cuda", dtype=torch.int64),
                args.pretrain_epochs, args.train_batch, 4752, "official training prefix/full views", t0)
    del prefix, teacher
    for group in optimizer.param_groups:
        group["lr"] = .0003
    fit_scenario = torch.as_tensor(h["scenario"][fit], device="cuda", dtype=torch.int64)
    train_phase(model, optimizer, tensor(visible_path, fit), tensor(full, h["pl"][fit]), fit_scenario,
                args.tune_epochs, args.train_batch, 4753, "scenario mask/full views", t0)
    model.eval()
    emb = tensor(source / "item_emb.npy")
    bias = tensor(source / "item_bias.npy").half()
    old = np.load(source / "holdout_ix.npy", mmap_mode="r", allow_pickle=False)
    raw = np.load(root / "feat/v3_holdout_cand.npy", mmap_mode="r", allow_pickle=False)

    @torch.no_grad()
    def score_queries(rows, weight):
        q = tensor(visible_path, rows)
        context = torch.as_tensor(h["scenario"][rows], device="cuda", dtype=torch.int64)
        delta = model(q, context)
        return retrieve(q + weight * delta, emb, bias, seed_matrix(rows, h["seed_ptr"], h["seed_idx"]), 500, args.query_batch)

    def report(rows, results):
        retrieved, scores = results
        keep_old = old[rows, :500]
        combined = mixed(keep_old, retrieved[:, :300], retrieved[:, :300], 100)
        return {"standalone": rank_metrics(retrieved, scores, h, rows)["overall"],
                "equal_budget": oracle(raw, combined, rows, h),
                "full_union": oracle(raw, np.column_stack((keep_old, retrieved)), rows, h)}

    development = {"reference": oracle(raw, old[DEV, :500], DEV, h)}
    best = (development["reference"]["oracle_recall"], 0.0)
    for weight in (.25, .5, .75, 1.0):
        result = report(DEV, score_queries(DEV, weight))
        development[str(weight)] = result
        if result["equal_budget"]["oracle_recall"] > best[0]:
            best = (result["equal_budget"]["oracle_recall"], weight)
        print(f"development {weight} | {result} | {monotonic() - t0:.0f}s", flush=True)
    _, weight = best
    valid = {"reference": oracle(raw, old[VALIDATION, :500], VALIDATION, h)}
    if weight:
        ids, scores = score_queries(VALIDATION, weight)
        valid["selected"] = report(VALIDATION, (ids, scores))
        np.savez_compressed(args.output / "validation_candidates.npz", rows=VALIDATION, ids=ids, scores=scores)
    torch.save({"state": model.state_dict(), "weight": weight, "pairs": len(pair), "fit": len(fit)}, args.output / "playlist_views.pt")
    payload = {"pairs": len(pair), "tuning_masks": len(fit), "chosen_weight": weight,
               "development_rows": [66000, 69000], "development": development, "validation": valid, "seconds": monotonic() - t0}
    (args.output / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(valid), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=300_000)
    parser.add_argument("--fit", type=int, default=55_000)
    parser.add_argument("--pretrain-epochs", type=int, default=2)
    parser.add_argument("--tune-epochs", type=int, default=3)
    parser.add_argument("--train-batch", type=int, default=512)
    parser.add_argument("--query-batch", type=int, default=192)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if not 0 < args.fit <= len(FIT) or min(args.pairs, args.pretrain_epochs, args.tune_epochs, args.train_batch, args.query_batch, args.threads) < 1:
        parser.error("Use positive counts and a valid number of fit playlists.")
    run(args)


if __name__ == "__main__":
    main()
