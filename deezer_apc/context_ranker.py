"""Fit a contextual neural reranker over the frozen PatternKNN top candidates."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .__main__ import DISCOUNTS, IDEAL, K
from .boosted_search import write_json
from .ranker_search import CachedSplit, validation_metrics
from .wide_ranker import PRIOR_FEATURES, FeaturePlan, ranker_head, replace_head


class ContextHead(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.rows = nn.Sequential(nn.Linear(width * 2, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                                  nn.Linear(hidden, hidden), nn.SiLU())
        self.context_weights = nn.Linear(hidden, 3)
        self.context = nn.Sequential(nn.Linear(4 * hidden, hidden), nn.SiLU())
        self.residual = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, values, valid):
        transformed = values.sign() * values.abs().log1p()
        standardized = ((transformed - self.mean) / self.scale).clamp(-8, 8)
        count = valid.sum(dim=1, keepdim=True).clamp_min(1)[..., None]
        mask = valid[..., None]
        mean = (standardized * mask).sum(dim=1, keepdim=True) / count
        relative = standardized - mean
        spread = ((relative.square() * mask).sum(dim=1, keepdim=True) / count + 0.05).sqrt()
        local = self.rows(torch.cat((standardized, (relative / spread).clamp(-5, 5)), dim=-1))
        position = torch.arange(local.shape[1], device=local.device, dtype=local.dtype) + 1
        gate = self.context_weights(local) - 0.55 * position.log()[None, :, None]
        distribution = gate.masked_fill(~mask, -1e5).softmax(dim=1)
        pooled = torch.einsum("bsk,bsh->bkh", distribution, local).flatten(1)
        average = (local * mask).sum(dim=1) / count[:, 0]
        context = self.context(torch.cat((average, pooled), dim=-1))
        return self.residual(torch.cat((local, context[:, None, :].expand_as(local)), dim=-1)).squeeze(-1)


def signed_log(values):
    return np.sign(values) * np.log1p(np.abs(values))


@dataclass
class HeadSlates:
    groups: np.ndarray
    values: np.ndarray
    positions: np.ndarray
    prior: np.ndarray
    valid: np.ndarray
    labels: np.ndarray
    targets: np.ndarray


def pack(split, plan, top, prior_scale, first=0, training=False):
    groups = np.arange(first, len(split.target_count))
    width = len(plan.feature_names) + len(PRIOR_FEATURES)
    values = np.zeros((len(groups), top, width), dtype=np.float32)
    positions = np.zeros((len(groups), top), dtype=np.int32)
    prior = np.zeros((len(groups), top), dtype=np.float64)
    valid = np.zeros((len(groups), top), dtype=bool)
    labels = np.zeros((len(groups), top), dtype=bool)
    chosen = []
    for row, group in enumerate(groups):
        lo, hi = split.offsets[group:group + 2]
        if hi <= lo:
            raise ValueError("The cache contains an empty candidate group.")
        order, features, baseline = ranker_head(split.ids[lo:hi], split.features[lo:hi], split.reference[lo:hi],
                                                plan, top, prior_scale)
        target = split.labels[lo:hi][order]
        if training and (not target.any() or target.all()):
            continue
        chosen.append(group)
        count = len(order)
        pos = len(chosen) - 1
        positions[pos, :count] = order
        values[pos, :count] = features
        prior[pos, :count] = baseline
        valid[pos, :count] = True
        labels[pos, :count] = target
    if not chosen:
        raise ValueError("No appended rank-training groups contain a candidate pair in the head.")
    chosen = np.asarray(chosen, dtype=np.int64)
    size = len(chosen)
    return HeadSlates(chosen, values[:size], positions[:size], prior[:size], valid[:size], labels[:size],
                      split.target_count[chosen])


def discounted_loss(residual, prior, labels, valid, target_count, discounts, ideals):
    logits = (prior + residual).masked_fill(~valid, -1e5)
    positive_count = labels.sum(dim=1)
    listwise = -(logits.log_softmax(dim=1) * labels).sum(dim=1) / positive_count
    order = logits.detach().argsort(dim=1, descending=True, stable=True)
    ranks = torch.empty_like(order)
    positions = torch.arange(logits.shape[1], device=logits.device).expand_as(order)
    ranks.scatter_(1, order, positions)
    hidden = target_count.clamp_min(1)
    gain = discounts[ranks.clamp_max(K - 1)] / ideals[hidden.clamp_max(K), None]
    gain = (gain + 0.75 / hidden[:, None]) * (ranks < K)

    positive_ids = labels.to(logits.dtype).topk(int(positive_count.max()), dim=1).indices
    positive = logits.gather(1, positive_ids)
    positive_gain = gain.gather(1, positive_ids)
    pair = (positive_gain[:, :, None] - gain[:, None, :]).abs()
    pair *= labels.gather(1, positive_ids)[:, :, None] & (valid & ~labels)[:, None, :]
    error = F.softplus(logits[:, None, :] - positive[:, :, None])
    discounted = (pair * error).sum(dim=(1, 2)) / pair.sum(dim=(1, 2)).clamp_min(1e-8)
    weight = (hidden.to(logits.dtype) / 35).pow(-0.25).clamp(0.55, 1.9)
    regularization = 0.012 * (residual.square() * valid).sum() / valid.sum()
    return ((0.40 * listwise + 0.60 * discounted) * weight).mean() + regularization


@torch.inference_mode()
def single_residual(model, values):
    valid = torch.ones((1, len(values)), dtype=torch.bool)
    return model(torch.from_numpy(values[None]), valid)[0].numpy()


def predict_residual(model, head):
    model.eval()
    scores = np.zeros(head.prior.shape, dtype=np.float32)
    for row, keep in enumerate(head.valid):
        scores[row, keep] = single_residual(model, head.values[row, keep])
    return scores


def combine_validation(split, head, scores, weight):
    combined = np.empty(len(split.ids), dtype=np.float64)
    for row, group in enumerate(head.groups):
        lo, hi = split.offsets[group:group + 2]
        keep = head.valid[row]
        combined[lo:hi] = replace_head(split.reference[lo:hi], head.positions[row, keep],
                                        head.prior[row, keep] + weight * scores[row, keep])
    return combined


def load_predictor(spec_path):
    path = Path(spec_path)
    recipe = json.loads(path.read_text(encoding="utf-8"))
    if recipe["checkpoint"] is None:
        return lambda ids, features, fusion, scenario, reference: reference
    saved = torch.load(path.parent / recipe["checkpoint"], map_location="cpu", weights_only=True)
    plan = FeaturePlan(tuple(recipe["raw_feature_names"]), ())
    model = ContextHead(len(plan.feature_names) + len(PRIOR_FEATURES), recipe["hidden"])
    model.load_state_dict(saved)
    model.eval()

    def predict(ids, features, fusion, scenario, reference):
        order, values, prior = ranker_head(ids, features, reference, plan, recipe["top"], recipe["prior_scale"])
        residual = single_residual(model, values)
        return replace_head(reference, order, prior + recipe["residual_weight"] * residual)

    return predict


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((args.cache / "meta.json").read_text(encoding="utf-8"))
    names = tuple(metadata["feature_names"])
    additional = int(metadata["extra_rank_playlists"])
    training, validation = (CachedSplit.read(args.cache, split) for split in ("train", "validation"))
    first = int(metadata.get("original_training_groups", len(training.target_count) - additional))
    if first not in (0, 5000) or additional < 1 or first + additional != len(training.target_count):
        raise ValueError("Context training requires the cache's appended groups, scored out of sample by PatternKNN.")
    if len(validation.target_count) != 1000 or training.features.shape[1] != len(names) or validation.features.shape[1] != len(names):
        raise ValueError("The candidate cache does not match the fixed validation split and feature schema.")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    plan = FeaturePlan(names, ())
    heads = pack(training, plan, args.top, args.prior_scale, first=first, training=True)
    held = pack(validation, plan, args.top, args.prior_scale)
    model = ContextHead(heads.values.shape[2], args.hidden)
    sample = signed_log(heads.values[::7][heads.valid[::7]])
    model.mean.copy_(torch.from_numpy(sample.mean(axis=0, dtype=np.float64).astype(np.float32)))
    model.scale.copy_(torch.from_numpy(np.maximum(sample.std(axis=0, dtype=np.float64), 0.03).astype(np.float32)))
    del sample, training
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.012)
    discounts = torch.as_tensor(DISCOUNTS, dtype=torch.float32)
    ideals = torch.as_tensor(IDEAL, dtype=torch.float32)
    baseline = validation_metrics(validation, validation.reference)
    best = baseline["overall"]["score"]
    report = {"reference": baseline, "trials": {}, "selected": "reference",
              "appended_groups": additional, "eligible_train_heads": len(heads.groups)}
    recipe = {"checkpoint": None, "raw_feature_names": names, "top": args.top, "prior_scale": args.prior_scale,
              "hidden": args.hidden, "residual_weight": 0.0, "selected": "reference", "validation_score": best}
    write_json(args.output / "recipe.json", recipe)
    np.save(args.output / "validation_scores.npy", validation.reference, allow_pickle=False)
    print(f"Context head: {len(heads.groups):,}/{additional:,} appended playlists, baseline={best:.8f}", flush=True)

    for epoch in range(1, args.epochs + 1):
        started = monotonic()
        shuffled = rng.permutation(len(heads.groups))
        losses = []
        model.train()
        for start in range(0, len(shuffled), args.batch_size):
            batch = shuffled[start:start + args.batch_size]
            valid = torch.from_numpy(heads.valid[batch])
            residual = model(torch.from_numpy(heads.values[batch]), valid)
            loss = discounted_loss(residual, torch.from_numpy(heads.prior[batch].astype(np.float32)),
                                   torch.from_numpy(heads.labels[batch]), valid,
                                   torch.from_numpy(heads.targets[batch].astype(np.int64)), discounts, ideals)
            if not torch.isfinite(loss):
                raise ValueError("Context reranker loss diverged.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        residual = predict_residual(model, held)
        for weight in (0.20, 0.40, 0.65, 1.0):
            combined = combine_validation(validation, held, residual, weight)
            metrics = validation_metrics(validation, combined)
            score = metrics["overall"]["score"]
            name = f"epoch_{epoch}_residual_{weight:.2f}"
            report["trials"][name] = metrics
            print(f"{name}: {score:.8f}", flush=True)
            if score > best:
                best = score
                report["selected"] = name
                recipe.update(checkpoint="context.pt", residual_weight=weight, validation_score=score, selected=name)
                checkpoint = args.output / "context.pt.part"
                torch.save(model.state_dict(), checkpoint)
                checkpoint.replace(args.output / "context.pt")
                np.save(args.output / "validation_scores.npy", combined, allow_pickle=False)
                write_json(args.output / "recipe.json", recipe)
        write_json(args.output / "metrics.json", report)
        print(f"Context epoch {epoch}: loss {np.mean(losses):.4f}, best {best:.8f}, {monotonic() - started:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/highscore/cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore-context"))
    parser.add_argument("--top", type=int, default=192)
    parser.add_argument("--hidden", type=int, default=56)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2033)
    parser.add_argument("--prior-scale", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=0.002)
    args = parser.parse_args()
    if args.top < K or min(args.hidden, args.epochs, args.batch_size, args.threads, args.prior_scale, args.learning_rate) <= 0:
        parser.error("Use at least 50 head candidates and positive training sizes, scale and learning rate.")
    run(args)


if __name__ == "__main__":
    main()
