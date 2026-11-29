"""Fit SynGR-inspired confidence gates to the frozen Deezer candidate union."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import xgboost as xgb

from scenario_union import NEIGHBOR, SOURCE, dense_blend
from tail_ceiling import DISCOUNT, IDEAL, SCENARIOS, summarize
from train_neural_union import HEAD, Store, canonical, head_scores, unit


FIT = np.arange(80_000, 88_000)
DEV = np.arange(90_000, 95_000)
VAL = np.arange(10_000)
WIDTH = 160
STRENGTHS = (0.0, 0.12, 0.25, 0.45, 0.70)
MODALITIES = ("collaborative", "audio", "title", "metadata")
EXPERT_COLS = ((0, 1, 3, 5, 7, 15, 19, 26, 27, 28, 33, 34),
               (9, 11, 13, 15, 20, 21, 29, 30, 31, 36, 37),
               (38, 39), (16, 17, 22, 23, 24, 25))


def consistency(table, flags, seeds):
    known = seeds[flags[seeds]]
    ratio = len(known) / max(len(seeds), 1)
    if len(known) < 2:
        return ratio, 0.0
    embedding = unit(table[known].astype(np.float32))
    pairs = embedding @ embedding.T
    return ratio, float(pairs[np.triu_indices(len(known), k=1)].mean())


class PanelBuilder:
    def __init__(self, root, threads):
        self.store = Store(root, dense=True)
        self.model = xgb.Booster(model_file=str(root / SOURCE / "model.ubj"),
                                 params={"device": "cpu", "nthread": threads})
        self.title_ids = np.load(root / "src/title_holdout_ix.npy", mmap_mode="r", allow_pickle=False)
        self.title_scores = np.load(root / "src/title_holdout_sc.npy", mmap_mode="r", allow_pickle=False)
        if self.title_ids.shape != self.title_scores.shape or len(self.title_ids) != 110_000:
            raise ValueError("Archived title retrieval does not align with the masked playlist rows.")

    def row_features(self, row, candidates, frame, seeds):
        scenario = self.store.masks["scenario"][row]
        titled = canonical(self.title_ids[row], self.title_scores[row], seeds, 160)
        title = np.full((len(candidates), 2), np.nan, dtype=np.float32)
        ids, scores = titled
        if len(ids):
            j = np.searchsorted(candidates, ids)
            found = j < len(candidates)
            found[found] &= candidates[j[found]] == ids[found]
            title[j[found], 0] = head_scores(scores)[found]
            title[j[found], 1] = 1 / (1 + 0.1 * np.flatnonzero(found))
        col_cover, col_coherence = consistency(self.store.collab, self.store.has_collab, seeds)
        audio_cover, audio_coherence = consistency(self.store.audio, self.store.has_audio, seeds)
        gap = float(scores[0] - scores[-1]) if len(scores) > 1 else 0.0
        context = np.r_[np.eye(6, dtype=np.float32)[scenario], col_cover, col_coherence,
                        audio_cover, audio_coherence, len(np.unique(self.store.artist[seeds])) / max(len(seeds), 1),
                        min(len(scores) / 160, 1), np.log1p(max(gap, 0)), np.log1p(len(seeds))]
        return np.column_stack((frame, title)), context.astype(np.float32), (True, audio_cover > 0, len(ids) > 0, len(seeds) > 0)

    def read(self, rows, *, original):
        slates = np.full((len(rows), WIDTH), -1, dtype=np.int32)
        scores = np.full((len(rows), WIDTH), -1e3, dtype=np.float32)
        labels = np.zeros((len(rows), WIDTH), dtype=bool)
        features = np.full((len(rows), WIDTH, 40), np.nan, dtype=np.float32)
        context = np.zeros((len(rows), 14), dtype=np.float32)
        availability = np.zeros((len(rows), len(MODALITIES)), dtype=bool)
        anchors = []
        tick = monotonic()
        for start in range(0, len(rows), 128):
            batch = rows[start:start + 128]
            entries = []
            for row in batch:
                seeds = self.store.seeds(row)
                ranked = self.store.ranked(row, seeds)
                ids, frame = self.store.features(ranked, seeds, row)
                entries.append((seeds, ranked, ids, frame))
            raw = self.model.inplace_predict(np.concatenate([entry[-1] for entry in entries]), iteration_range=(0, 96))
            ptr = 0
            for j, (row, entry) in enumerate(zip(batch, entries, strict=True), start):
                seeds, ranked, ids, frame = entry
                neural = canonical(ids, raw[ptr:ptr + len(ids)], seeds, HEAD)
                ptr += len(ids)
                prior = self.store.base(row, ranked, seeds, original)
                combined, evidence = dense_blend(prior, neural, 0.70)
                kept = combined[:WIDTH]
                n = len(kept)
                if n < 50:
                    raise ValueError(f"Too few dense union candidates on playlist row {row}.")
                extra, context[j], availability[j] = self.row_features(row, ids, frame, seeds)
                positions = np.searchsorted(ids, kept)
                found = positions < len(ids)
                found[found] &= ids[positions[found]] == kept[found]
                features[j, np.flatnonzero(found)] = extra[positions[found]]
                slates[j, :n] = kept
                scores[j, :n] = evidence[:n]
                labels[j, :n] = np.isin(kept, self.store.truth(row))
                anchors.append((combined, evidence))
            if start and start % 2048 == 0:
                print(f"Prepared {start:,}/{len(rows):,} query features in {monotonic() - tick:.1f}s", flush=True)
        return slates, scores, labels, features, context, availability, anchors


class GatedResidual(nn.Module):
    def __init__(self, mean, scale, dropout):
        super().__init__()
        self.register_buffer("center", torch.from_numpy(mean))
        self.register_buffer("scale", torch.from_numpy(scale))
        self.experts = nn.ModuleList(nn.Sequential(nn.Linear(2 * len(cols), 18), nn.SiLU(), nn.Linear(18, 1))
                                     for cols in EXPERT_COLS)
        self.gate = nn.Sequential(nn.Linear(14, 24), nn.SiLU(), nn.Linear(24, len(MODALITIES)))
        self.interact = nn.Linear(len(MODALITIES) ** 2, 1, bias=False)
        nn.init.zeros_(self.interact.weight)
        for expert in self.experts:
            nn.init.zeros_(expert[-1].weight)
            nn.init.zeros_(expert[-1].bias)
        self.dropout = dropout

    def forward(self, frame, context, available):
        exists = frame.isfinite()
        frame = torch.where(exists, ((frame - self.center) / self.scale).clamp(-7.0, 7.0), 0.0)
        logits = self.gate(context).masked_fill(~available, -1000)
        if self.training and self.dropout > 0:
            drop_one = (torch.rand(len(frame), device=frame.device) < self.dropout) & (available.sum(1) > 1)
            remove = F.one_hot(logits.argmax(1), len(MODALITIES)).bool() & drop_one[:, None]
            logits = logits.masked_fill(remove, -1000)
        weights = logits.softmax(1)
        evidence = []
        for expert, cols in zip(self.experts, EXPERT_COLS, strict=True):
            present = exists[..., cols]
            values = torch.cat((frame[..., cols], present.float()), dim=-1)
            evidence.append(expert(values).squeeze(-1) * present.any(-1))
        features = torch.stack(evidence, dim=-1) * weights[:, None, :]
        product = (features[..., :, None] * features[..., None, :]).flatten(start_dim=-2)
        delta = (features.sum(-1) + self.interact(product).squeeze(-1)).tanh()
        return delta, weights


def train_tensors(panel):
    ids, scores, targets, feature, ctx, present, _ = panel
    scale = (scores[:, :1] - scores[:, 49:50]).clip(min=0.08)
    prior = ((scores - scores[:, 49:50]) / scale).clip(-5, 4)
    return (torch.from_numpy(feature), torch.from_numpy(ctx), torch.from_numpy(present),
            torch.from_numpy(prior), torch.from_numpy(ids >= 0), torch.from_numpy(targets))


@torch.no_grad()
def predict(model, panel):
    model.eval()
    features, context, available, _, _, _ = train_tensors(panel)
    results = [model(features[i:i + 160], context[i:i + 160], available[i:i + 160]) for i in range(0, len(features), 160)]
    deltas, gates = zip(*results, strict=True)
    return torch.cat(deltas).numpy(), torch.cat(gates).numpy()


def evaluate(store, panel, rows, delta, strengths, near=None):
    if near is not None:
        from near_duplicate_retrieval import rank_candidates

    scenarios = store.masks["scenario"][rows]
    cube = np.zeros((len(strengths), len(rows), 2), dtype=np.float64)
    for index, row in enumerate(rows):
        ids, old_scores = panel[-1][index]
        scale = max(old_scores[0] - old_scores[49], 0.08)
        truth = store.truth(row)
        for j, weight in enumerate(strengths):
            values = old_scores.copy()
            n = min(len(values), WIDTH)
            values[:n] += weight * scale * delta[index, :n]
            order = np.argsort(-values, kind="stable")
            if near is not None:
                policy, sparse = near
                rule = policy[SCENARIOS[scenarios[index]]]
                near_weight = rule["blend_weight"] if sparse[2][index] >= rule["min_confidence"] else 0
                if near_weight:
                    top = rank_candidates(ids[order], values[order], sparse[0][index], sparse[1][index], [near_weight])[0]
                else:
                    top = ids[order[:50]]
            else:
                top = ids[order[:50]]
            hits = np.isin(top, truth)
            cube[j, index] = (DISCOUNT @ hits / IDEAL[min(50, len(truth))], hits.sum() / len(truth))
    return {weight: summarize(entry, scenarios) for weight, entry in zip(strengths, cube, strict=True)}


def run(args):
    timer = monotonic()
    torch.set_num_threads(args.threads)
    torch.manual_seed(2026)
    args.output.mkdir(parents=True, exist_ok=False)
    builder = PanelBuilder(args.root, args.threads)
    rows = np.sort(np.random.default_rng(2026).choice(FIT, args.fit, replace=False))
    train = builder.read(rows, original=False)
    dev = builder.read(DEV, original=False)
    sampled_features = train[3][::8, ::5].reshape(-1, 40)
    center = np.nan_to_num(np.nanmean(sampled_features, axis=0))
    scale = np.nan_to_num(np.nanstd(sampled_features, axis=0), nan=1.0).clip(min=0.02)
    model = GatedResidual(center, scale, args.dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.025)
    source = train_tensors(train)
    del train
    zeros = np.zeros((len(DEV), WIDTH), dtype=np.float32)
    reference = evaluate(builder.store, dev, DEV, zeros, (0.0,))[0.0]
    best = reference["overall"]["score"], 0, 0.0
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    development = {"reference": reference}
    print(f"Prepared {len(rows):,} fitting and {len(DEV):,} independent development playlists | ref {best[0]:.8f}", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        for sample in torch.randperm(len(rows)).split(120):
            features, context, available, prior, valid, truth = (value[sample] for value in source)
            delta, _ = model(features, context, available)
            logits = (1.6 * prior + delta).masked_fill(~valid, -1000.0)
            loss = -(logits.log_softmax(1) * truth).sum(1) / truth.sum(1).clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        delta, _ = predict(model, dev)
        reports = evaluate(builder.store, dev, DEV, delta, STRENGTHS[1:])
        for weight, report in reports.items():
            development[f"{epoch}_{weight:.2f}"] = report
            if report["overall"]["score"] > best[0]:
                best = report["overall"]["score"], epoch, weight
                state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        print(f"Epoch {epoch} | best {best} | {monotonic() - timer:.1f}s", flush=True)
    del dev, source
    model.load_state_dict(state)
    torch.save({"state": state, "strength": best[2], "modalities": MODALITIES}, args.output / "model.pt")
    validate = builder.read(VAL, original=True)
    delta, gate = predict(model, validate)
    sparse_dir = args.root / NEIGHBOR
    policy = json.loads((sparse_dir / "near_duplicate_expanded_results.json").read_text())["policy"]
    with np.load(sparse_dir / "near_duplicate_expanded_shortlists.npz", allow_pickle=False) as archive:
        if not np.array_equal(archive["rows"][-len(VAL):], VAL):
            raise ValueError("Archived near-duplicate arrays do not align with the fixed validation split.")
        sparse = [archive[key][-len(VAL):] for key in ("ids", "scores", "confidence")]
    options = tuple(dict.fromkeys([0.0, best[2]]))
    raw = evaluate(builder.store, validate, VAL, delta, options)
    near = evaluate(builder.store, validate, VAL, delta, options, (policy, sparse))
    scenarios = builder.store.masks["scenario"][VAL]
    if not np.isclose(raw[0.0]["overall"]["score"], .22571674711265, atol=1e-8, rtol=0):
        raise ValueError(f"Frozen dense union changed: {raw[0.0]['overall']['score']}")
    report = {"source_paper": "https://proceedings.mlr.press/v306/chen26ak.html", "fit_window": [80000, 88000],
              "development_window": [90000, 95000], "fit_queries": len(rows), "selected_epoch": best[1], "weight": best[2],
              "development": development, "drop_probability": args.dropout,
              "validation": {"frozen_dense": raw[0.0], "gated_dense": raw[best[2]],
                             "frozen_dense_near": near[0.0], "gated_dense_near": near[best[2]]},
              "mean_gates": {name: dict(zip(MODALITIES, gate[scenarios == k].mean(0).tolist(), strict=True))
                             for k, name in enumerate(SCENARIOS)}, "seconds": monotonic() - timer}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v["overall"] for k, v in report["validation"].items()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--fit", type=int, default=8000)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.20)
    args = parser.parse_args()
    if not (0 < args.fit <= len(FIT) and min(args.threads, args.epochs) > 0 and 0 <= args.dropout < 1):
        parser.error("Invalid fit size, epoch count, thread limit or modality dropout.")
    run(args)


if __name__ == "__main__":
    main()
