"""Train a shortlist-aware neural relevance model on prior-unseen playlists."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .__main__ import K, scores_for, summarize
from .boosted_search import persist_winner, write_json
from .ranker_search import CachedSplit, validation_metrics
from .stacked_slates import assign_folds
from .wide_ranker import PRIOR_FEATURES, replace_head


class ShortlistModel(nn.Module):
    def __init__(self, width, hidden, mean, scale):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean))
        self.register_buffer("scale", torch.as_tensor(scale))
        self.encode = nn.Sequential(nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                                    nn.Linear(hidden, hidden), nn.SiLU())
        self.context = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.predict = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.SiLU(), nn.Dropout(0.08),
                                     nn.Linear(hidden, 1))

    def forward(self, values, valid, prior):
        values = torch.sign(values) * torch.log1p(torch.abs(values))
        encoded = self.encode(((values - self.mean) / self.scale).clamp(-10, 10))

        def average(start, stop):
            mask = valid[:, start:stop, None]
            return (encoded[:, start:stop] * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)

        context = self.context(torch.cat((average(0, 15), average(15, 65), average(65, None)), dim=1))
        context = context[:, None, :].expand_as(encoded)
        residual = self.predict(torch.cat((encoded, context, encoded * context), dim=-1)).squeeze(-1)
        return prior + residual - 2.5


def head_indices(split, group, top):
    lo, hi = split.offsets[group:group + 2]
    local = np.lexsort((split.ids[lo:hi], -split.reference[lo:hi]))[:top]
    return lo + local


def prior_values(reference):
    boundary = reference[min(len(reference), K) - 1]
    span = max(float(reference[0] - boundary), 1e-8)
    return np.clip(2.5 * (reference - boundary) / span, -3, 2.5), span


def features(raw, prior, span):
    ranks = np.arange(1, len(raw) + 1, dtype=np.float32)
    return np.column_stack((raw, prior.astype(np.float32), 1 / np.sqrt(ranks),
                            np.full(len(raw), span, dtype=np.float32)))


class Shortlists:
    def __init__(self, split, groups, top):
        self.split = split
        self.groups = np.asarray(groups)
        self.rows = [head_indices(split, group, top) for group in self.groups]
        self.width = split.features.shape[1] + len(PRIOR_FEATURES)

    def read(self, indices):
        rows = self.rows[indices]
        prior, span = prior_values(self.split.reference[rows])
        return features(self.split.features[rows], prior, span), prior, self.split.labels[rows]

    def batch(self, positions):
        size = max(len(self.rows[pos]) for pos in positions)
        shape = (len(positions), size)
        values = np.zeros((*shape, self.width), dtype=np.float32)
        prior = np.zeros(shape, dtype=np.float32)
        labels = np.zeros(shape, dtype=np.float32)
        valid = np.zeros(shape, dtype=bool)
        for row, pos in enumerate(positions):
            n = len(self.rows[pos])
            values[row, :n], prior[row, :n], labels[row, :n] = self.read(pos)
            valid[row, :n] = True
        counts = self.split.target_count[self.groups[positions]].astype(np.float32)
        return tuple(torch.from_numpy(arr) for arr in (values, valid, prior, labels, counts))


def training_loss(logits, valid, labels, counts):
    # The base ranks are sorted in each batch. Emphasize alternatives near the top-50 boundary.
    rank = torch.arange(1, logits.shape[1] + 1, device=logits.device)
    weights = (0.35 + torch.exp(-torch.abs(rank - K) / 30)) * valid
    probability_loss = (F.binary_cross_entropy_with_logits(logits, labels, reduction="none") * weights).sum(dim=1)
    probability_loss /= weights.sum(dim=1).clamp_min(1)
    log_prob = F.log_softmax(logits.masked_fill(~valid, -1e5), dim=1)
    list_loss = -(log_prob * labels).sum(dim=1) / labels.sum(dim=1).clamp_min(1)
    query_weight = (40 / counts.clamp_min(1)).sqrt().clamp(0.4, 2.5)
    return ((probability_loss + 0.35 * list_loss) * query_weight).mean()


def batches(positions, size):
    return (positions[lo:lo + size] for lo in range(0, len(positions), size))


@torch.inference_mode()
def predict_heads(model, slates, batch_size):
    model.eval()
    for positions in batches(np.arange(len(slates.groups)), batch_size):
        values, valid, prior, _, _ = slates.batch(positions)
        scores = model(values, valid, prior).numpy()
        for row, pos in enumerate(positions):
            rows = slates.rows[pos]
            yield rows, scores[row, :len(rows)]


def dev_metric(slates, heads):
    outcomes = []
    for group, (rows, scores) in zip(slates.groups, heads, strict=True):
        labels = slates.split.labels[rows]
        hidden = int(slates.split.target_count[group])
        order = np.lexsort((slates.split.ids[rows], -scores))[:K]
        outcomes.append((*scores_for(labels[order], hidden), labels.sum() / hidden))
    return summarize(outcomes)


def load_predictor(spec_path):
    """Use the same shortlist transform and model when generating official rankings."""
    path = Path(spec_path)
    recipe = json.loads(path.read_text(encoding="utf-8"))
    weights = torch.load(path.parent / recipe["model"], map_location="cpu", weights_only=True)
    model = ShortlistModel(len(weights["mean"]), recipe["hidden"], weights["mean"], weights["scale"])
    model.load_state_dict(weights)
    model.eval()
    torch.set_num_threads(1)

    @torch.inference_mode()
    def predict(ids, raw, fusion, scenario, reference):
        if raw.shape[1] != len(recipe["raw_feature_names"]):
            raise ValueError("Serving candidate features do not match the shortlist model.")
        rows = np.lexsort((ids, -reference))[:recipe["top"]]
        prior, span = prior_values(reference[rows])
        values = torch.from_numpy(features(raw[rows], prior, span))[None]
        valid = torch.ones((1, len(rows)), dtype=torch.bool)
        logits = model(values, valid, torch.from_numpy(prior.astype(np.float32))[None])[0].numpy()
        return replace_head(reference, rows, logits)

    return predict


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    metadata = json.loads((args.cache / "meta.json").read_text(encoding="utf-8"))
    train = CachedSplit.read(args.cache, "train")
    first = int(metadata["original_training_groups"])
    if first < 0 or len(train.scenario) - first != metadata["extra_rank_playlists"]:
        raise ValueError("The prior-unseen training rows could not be identified.")
    groups = np.arange(first, len(train.scenario))[:args.max_groups]
    if len(groups) < 20:
        raise ValueError("At least 20 prior-unseen playlists are required.")
    folds = assign_folds(train.scenario[groups], 6, args.seed)
    fitted = Shortlists(train, groups[folds != 0], args.top)
    development = Shortlists(train, groups[folds == 0], args.top)
    samples = np.concatenate([fitted.read(row)[0] for row in range(0, len(fitted.groups), 31)])
    samples = np.sign(samples) * np.log1p(np.abs(samples))
    mean = samples.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = samples.std(axis=0, dtype=np.float64).clip(min=1e-4).astype(np.float32)
    model = ShortlistModel(fitted.width, args.hidden, mean, scale)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0018, weight_decay=0.015)
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Training on {len(fitted.groups):,} playlists and testing epochs on {len(development.groups):,} disjoint playlists",
          flush=True)
    started = monotonic()
    best_epoch, best_score, epochs = 0, -np.inf, {}
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, updates = 0.0, 0
        for positions in batches(rng.permutation(len(fitted.groups)), args.batch_size):
            values, valid, prior, labels, counts = fitted.batch(positions)
            loss = training_loss(model(values, valid, prior), valid, labels, counts)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            running += loss.item()
            updates += 1
        metrics = dev_metric(development, predict_heads(model, development, args.batch_size))
        score = metrics["score"]
        epochs[str(epoch)] = metrics
        print(f"Epoch {epoch}: development {score:.8f}, loss {running / updates:.6f}, {monotonic() - started:.1f}s",
              flush=True)
        if score > best_score:
            best_epoch, best_score = epoch, score
            torch.save(model.state_dict(), args.output / "model.pt")
            write_json(args.output / "development.json", {"best_epoch": best_epoch, "epochs": epochs})

    model.load_state_dict(torch.load(args.output / "model.pt", map_location="cpu", weights_only=True))
    validation = CachedSplit.read(args.cache, "validation")
    final = Shortlists(validation, np.arange(len(validation.scenario)), args.top)
    scores = np.empty(len(validation.ids), dtype=np.float64)
    for (lo, hi), (rows, logits) in zip(zip(validation.offsets[:-1], validation.offsets[1:], strict=True),
                                        predict_heads(model, final, args.batch_size), strict=True):
        scores[lo:hi] = replace_head(validation.reference[lo:hi], rows - lo, logits)
    report = {"development": epochs, "selected_epoch": best_epoch, "validation": validation_metrics(validation, scores),
              "training_playlists": len(fitted.groups), "development_playlists": len(development.groups),
              "candidate_head": args.top}
    score = report["validation"]["overall"]["score"]
    print(f"Fixed holdout {score:.8f}", flush=True)
    recipe = {"model": "model.pt", "validation_score": score, "top": args.top, "hidden": args.hidden,
              "raw_feature_names": metadata["feature_names"], "cache_sources": metadata["sources"]}
    persist_winner(args.output, validation, scores, recipe)
    write_json(args.output / "metrics.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/highscore-large-seeds/cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore-shortlist-context"))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--top", type=int, default=160)
    parser.add_argument("--hidden", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=2037)
    parser.add_argument("--max-groups", type=int)
    args = parser.parse_args()
    if (args.top < 70 or min(args.threads, args.hidden, args.batch_size, args.epochs) < 1
            or (args.max_groups is not None and args.max_groups < 20)):
        parser.error("Use at least 70 candidates and positive thread, dimension, batch and epoch values.")
    run(args)


if __name__ == "__main__":
    main()
