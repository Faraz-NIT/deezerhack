"""Test a listwise neural reranker against the fixed Deezer reference."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .__main__ import K, normalize, scores_for, summarize


def transform(features):
    return np.sign(features) * np.log1p(np.abs(features))


def network(width):
    return nn.Sequential(nn.Linear(width, 64), nn.LayerNorm(64), nn.SiLU(),
                         nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))


def read_split(cache, split):
    keys = ("features", "ids", "labels", "offsets", "target_count", "reference", "scenario")
    return {key: np.load(cache / f"{split}_{key}.npy", mmap_mode="r", allow_pickle=False) for key in keys}


def cutoff_scale(scores):
    boundary = np.partition(scores, max(0, len(scores) - K))[max(0, len(scores) - K)]
    return (scores - boundary) / max(float(scores.max() - boundary), 1e-8)


def blend(neural, reference, weight, method="minmax"):
    scale = cutoff_scale if method == "cutoff" else normalize
    return (1 - weight) * scale(reference) + weight * scale(neural)


def evaluate(split, neural, weight, method="minmax"):
    groups = {}
    values = []
    for row, (start, end) in enumerate(zip(split["offsets"][:-1], split["offsets"][1:], strict=True)):
        labels = split["labels"][start:end]
        targets = split["target_count"][row]
        combined = blend(neural[start:end], split["reference"][start:end], weight, method)
        chosen = np.lexsort((split["ids"][start:end], -combined))[:K]
        metrics = (*scores_for(labels[chosen], targets), labels.sum() / targets)
        groups.setdefault(str(split["scenario"][row]), []).append(metrics)
        values.append(metrics)
    return {"overall": summarize(values), **{key: summarize(group) for key, group in groups.items()}}


def train(args):
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    training = read_split(args.cache, "train")
    validation = read_split(args.cache, "validation")
    sample = transform(training["features"][::17])
    mean = sample.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(sample.std(axis=0, dtype=np.float64), 1e-5).astype(np.float32)
    del sample
    model = network(len(mean))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.015)
    offsets = training["offsets"]
    lengths = np.diff(offsets)
    positive = np.add.reduceat(training["labels"], offsets[:-1])
    eligible = np.flatnonzero((positive > 0) & (positive < lengths))
    report = {"reference": evaluate(validation, validation["reference"], 0.0), "trials": {}}
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(eligible)
        losses = []
        for start in range(0, len(order), 32):
            rows = order[start:start + 32]
            positions = np.arange(lengths[rows].max())
            valid = positions < lengths[rows, None]
            indices = np.where(valid, offsets[rows, None] + positions, 0)
            features = (transform(training["features"][indices]) - mean) / scale
            labels = torch.from_numpy(training["labels"][indices] * valid)
            logits = model(torch.from_numpy(features)).squeeze(-1).masked_fill(~torch.from_numpy(valid), -1e5)
            positive_count = labels.sum(dim=1)
            loss = (-(logits.log_softmax(dim=-1) * labels).sum(dim=1) / positive_count).mean()
            if args.cutoff_penalty:
                boundary = logits.detach().topk(min(K, logits.shape[1]), dim=1).values[:, -1:]
                pair_loss = nn.functional.softplus(boundary - logits) * labels
                loss += args.cutoff_penalty * (pair_loss.sum(dim=1) / positive_count).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        model.eval()
        raw = []
        with torch.inference_mode():
            for start in range(0, len(validation["ids"]), 8192):
                features = (transform(validation["features"][start:start + 8192]) - mean) / scale
                raw.append(model(torch.from_numpy(features)).squeeze(-1).numpy())
        neural = np.concatenate(raw)
        for method, weight in (("minmax", 0.15), ("minmax", 0.30), ("minmax", 0.50), ("minmax", 1.00),
                               ("cutoff", 0.15), ("cutoff", 0.30), ("cutoff", 0.50)):
            key = f"epoch_{epoch}_{method}_{weight:.2f}"
            metrics = evaluate(validation, neural, weight, method)
            score = metrics["overall"]["score"]
            report["trials"][key] = metrics
            print(f"{key} score={score:.8f}", flush=True)
            if score > best:
                best = score
                report["selected"] = key
                torch.save({"weights": model.state_dict(), "mean": torch.from_numpy(mean),
                            "scale": torch.from_numpy(scale), "blend": weight, "method": method}, args.output / "winner.pt")
                np.save(args.output / "validation_neural.npy", neural, allow_pickle=False)
        print(f"Epoch {epoch} listwise loss={np.mean(losses):.6f}", flush=True)
        (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def load_predictor(spec_path):
    torch.set_num_threads(1)
    saved = torch.load(spec_path, map_location="cpu", weights_only=True)
    mean, scale = saved["mean"].numpy(), saved["scale"].numpy()
    model = network(len(mean))
    model.load_state_dict(saved["weights"])
    model.eval()

    @torch.inference_mode()
    def predict(ids, features, fusion, scenario, reference):
        standardized = torch.from_numpy((transform(features) - mean) / scale)
        neural = model(standardized).squeeze(-1).numpy()
        return blend(neural, reference, saved["blend"], saved.get("method", "minmax"))

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/parallel/cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/parallel/listwise"))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cutoff-penalty", type=float, default=0.0)
    args = parser.parse_args()
    if min(args.threads, args.epochs) < 1 or args.cutoff_penalty < 0:
        parser.error("Use positive thread and epoch counts and a nonnegative cutoff penalty.")
    train(args)


if __name__ == "__main__":
    main()
