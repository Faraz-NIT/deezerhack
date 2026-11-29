"""Fine-tune the frozen Deezer two-tower queries with hard ranking negatives."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from thunder_residual import IDEAL, WEIGHTS, rank_metrics


DEV = np.arange(60_000, 63_000)
FIXED = np.arange(10_000)
FIT = np.r_[10_000:50_000, 70_000:110_000]
STRENGTHS = (0.25, 0.5, 1.0)


class Adapter(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(d + 6, 384), nn.LayerNorm(384), nn.GELU(), nn.Dropout(0.12), nn.Linear(384, d))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, query, scenario):
        components = torch.cat((F.layer_norm(query, (query.shape[1],)), F.one_hot(scenario, 6)), dim=1)
        direction = torch.tanh(self.layers(components))
        norm = query.norm(dim=1, keepdim=True) / np.sqrt(query.shape[1])
        return direction * norm * 0.65


def sampled_ids(rows, hidden, neighbors, positives, negatives, rng):
    p = np.full((len(rows), positives), -1, dtype=np.int32)
    n = np.full((len(rows), negatives), -1, dtype=np.int32)
    for i, row in enumerate(rows):
        known = hidden["hid_idx"][hidden["hid_ptr"][row]:hidden["hid_ptr"][row + 1]]
        hit = np.unique(known)
        p[i, :min(len(hit), positives)] = rng.choice(hit, min(len(hit), positives), replace=False)
        ranked = neighbors[row]
        pool = ranked[(ranked >= 0) & ~np.isin(ranked, hit)]
        prominent = min(negatives // 2, len(pool))
        n[i, :prominent] = pool[:prominent]
        tail = min(negatives - prominent, len(pool) - prominent)
        n[i, prominent:prominent + tail] = rng.choice(pool[prominent:], tail, replace=False)
    return p, n


def seed_matrix(rows, offsets, tracks):
    sizes = offsets[rows + 1] - offsets[rows]
    seeds = np.full((len(rows), int(sizes.max(initial=0))), -1, dtype=np.int32)
    for i, row in enumerate(rows):
        seeds[i, :sizes[i]] = tracks[offsets[row]:offsets[row + 1]]
    return seeds


@torch.no_grad()
def retrieve(query, embeddings, bias, seeds, k, batch, block=131072):
    ids, scores = [], []
    for lo in range(0, len(query), batch):
        q = query[lo:lo + batch].half()
        visible = torch.as_tensor(seeds[lo:lo + len(q)], device=q.device)
        r = torch.arange(len(q), device=q.device)[:, None].expand_as(visible)
        best = torch.full((len(q), k), -torch.inf, dtype=q.dtype, device=q.device)
        indices = torch.full_like(best, -1, dtype=torch.int32)
        for start in range(0, len(embeddings), block):
            stop = min(start + block, len(embeddings))
            values = torch.addmm(bias[start:stop][None, :], q, embeddings[start:stop].T)
            inside = (visible >= start) & (visible < stop)
            values[r[inside], visible[inside] - start] = -torch.inf
            lane, match = values.topk(k, dim=1, sorted=False)
            best, order = torch.cat((best, lane), dim=1).topk(k, dim=1, sorted=True)
            indices = torch.cat((indices, (match + start).int()), dim=1).gather(1, order)
        ids.append(indices.cpu().numpy())
        scores.append(best.float().cpu().numpy())
    return np.concatenate(ids), np.concatenate(scores)


def oracle(raw, extra, rows, h):
    values = np.empty((len(rows), 2))
    for i, row in enumerate(rows):
        targets = h["hid_idx"][h["hid_ptr"][row]:h["hid_ptr"][row + 1]]
        hits = np.isin(targets, np.r_[raw[row], extra[i]]).sum()
        cap = min(hits, 50)
        values[i] = IDEAL[cap] / IDEAL[min(50, len(targets))], cap / len(targets)
    means = np.array([values[h["scenario"][rows] == i].mean(axis=0) for i in range(6)])
    ndcg, recall = WEIGHTS @ means
    return {"oracle_score": float(2 * ndcg * recall / (ndcg + recall)), "oracle_recall": float(recall)}


def run(args):
    rng = np.random.default_rng(26008)
    torch.manual_seed(26008)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    start = monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.root / "nn/out_v2"
    holdout = np.load(source / "q_holdout.npy", allow_pickle=False)
    cached = np.load(source / "holdout_ix.npy", mmap_mode="r", allow_pickle=False)
    raw = np.load(args.root / "feat/v3_holdout_cand.npy", mmap_mode="r", allow_pickle=False)
    with np.load(args.root / "proc/holdout.npz", allow_pickle=False) as archive:
        h = {field: archive[field] for field in ("seed_ptr", "seed_idx", "hid_ptr", "hid_idx", "scenario")}
    embeddings = np.load(source / "item_emb.npy", mmap_mode="c", allow_pickle=False)
    if (len(holdout) != 110_000 or len(cached) != len(holdout) or raw.shape != (110_000, 600)
            or embeddings.shape[1] != holdout.shape[1]):
        raise ValueError("The archived two-tower arrays and v3 slates do not align.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for catalog-scale retrieval.")
    items = torch.as_tensor(embeddings, device="cuda")
    bias = torch.as_tensor(np.load(source / "item_bias.npy", allow_pickle=False), device="cuda").half()
    queries = torch.as_tensor(holdout, device="cuda")
    scenario = torch.as_tensor(h["scenario"], dtype=torch.int64, device="cuda")
    fit = rng.choice(FIT, args.fit, replace=False)
    fit.sort()
    adapter = Adapter(queries.shape[1]).cuda()
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.0007, weight_decay=0.02)
    print(f"Loaded {len(items):,} catalog vectors and {len(fit):,} training queries in {monotonic()-start:.1f}s", flush=True)
    for epoch in range(args.epochs):
        p, n = sampled_ids(fit, h, cached, 16, 144, rng)
        ids = torch.as_tensor(np.column_stack((p, n)), dtype=torch.int64, device="cuda")
        fit_rows = torch.as_tensor(fit, device="cuda")
        losses = torch.zeros((), device="cuda")
        adapter.train()
        for sample in torch.randperm(len(fit), device="cuda").split(args.train_batch):
            rows = fit_rows[sample]
            pool = ids[sample]
            features = items[pool.clamp_min(0)]
            anchor = queries[rows]
            delta = adapter(anchor, scenario[rows])
            q = anchor + delta
            logits = (features.half() @ q.half().unsqueeze(-1)).squeeze(-1).float() + bias[pool.clamp_min(0)]
            eligible = pool >= 0
            logits = logits.masked_fill(~eligible, -1e5)
            log_probability = F.log_softmax(logits / 1.4, dim=1)[:, :16]
            loss = (-(log_probability * eligible[:, :16]).sum(1) / eligible[:, :16].sum(1).clamp_min(1)).mean()
            loss += 0.07 * (delta.norm(dim=1) / anchor.norm(dim=1).clamp_min(0.01)).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            optimizer.step()
            losses += loss.detach()
        print(f"epoch {epoch+1} | loss {float(losses) / int(np.ceil(len(fit) / args.train_batch)):.5f} | {monotonic()-start:.1f}s", flush=True)

    adapter.eval()
    def get_predictions(rows, weight, seed_ids):
        with torch.no_grad():
            q = queries[rows]
            adjusted = q + weight * adapter(q, scenario[rows])
        return retrieve(adjusted, items, bias, seed_ids, args.k, args.retrieval_batch)

    original_union = oracle(raw, cached[DEV, :args.k], DEV, h)
    original = {"standalone": rank_metrics(cached[DEV, :50], np.broadcast_to(-np.arange(50), (len(DEV), 50)), h, DEV)["overall"],
                "union": original_union, "equal_budget_union": original_union}
    dev_results = {"0": original}
    strength = 0
    seeds = seed_matrix(DEV, h["seed_ptr"], h["seed_idx"])
    for w in STRENGTHS:
        ix, score = get_predictions(DEV, w, seeds)
        retained = args.k * 3 // 5
        mixed = np.column_stack((cached[DEV, :retained], ix[:, :args.k - retained]))
        record = {"standalone": rank_metrics(ix, score, h, DEV)["overall"], "union": oracle(raw, ix, DEV, h),
                  "equal_budget_union": oracle(raw, mixed, DEV, h)}
        dev_results[str(w)] = record
        if record["equal_budget_union"]["oracle_recall"] > dev_results[str(strength)]["equal_budget_union"]["oracle_recall"]:
            strength = w
        print(f"development {w} | {record} | {monotonic()-start:.1f}s", flush=True)
    torch.save({"state": adapter.state_dict(), "strength": strength, "fit": args.fit, "k": args.k,
                "source": "nn/out_v2", "development": [60000, 63000]}, args.output / "adapter.pt")
    valid_seeds = seed_matrix(FIXED, h["seed_ptr"], h["seed_idx"])
    old = cached[FIXED, :args.k]
    valid = {"original_union": oracle(raw, old, FIXED, h)}
    if strength:
        ix, scores = get_predictions(FIXED, strength, valid_seeds)
        valid["union"] = oracle(raw, ix, FIXED, h)
        valid["all_union"] = oracle(raw, np.column_stack((old, ix)), FIXED, h)
        valid["standalone"] = rank_metrics(ix, scores, h, FIXED)["overall"]
        np.savez_compressed(args.output / "validation_candidates.npz", ids=ix, scores=scores)
    result = {"strength": strength, "development": dev_results, "validation": valid, "seconds": monotonic() - start}
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(valid), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit", type=int, default=65000)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--k", type=int, default=500)
    parser.add_argument("--train-batch", type=int, default=384)
    parser.add_argument("--retrieval-batch", type=int, default=192)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if not (0 < args.fit <= len(FIT) and 50 <= args.k <= 500 and min(args.epochs, args.train_batch, args.retrieval_batch, args.threads) > 0):
        parser.error("Invalid sample size, epochs, shortlist, or batch.")
    run(args)


if __name__ == "__main__":
    main()
