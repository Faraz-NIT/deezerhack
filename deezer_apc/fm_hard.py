"""Refine the saved FM Transformer using artist and co-playlist distractors."""

import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from .data import load_catalog, load_training
from .fm_transformer import POSITIVE_SAMPLES, TEMPERATURE, pack_seeds, sampled_playlists, train, validation_examples


HARD_COUNT = 16


class CategoryPool:
    def __init__(self, category, tracks, frequency):
        tracks = tracks[category[tracks] > 0]
        order = np.lexsort((tracks, -frequency[tracks], category[tracks]))
        self.tracks = tracks[order]
        self.offsets = np.r_[0, np.bincount(category[tracks], minlength=int(category.max()) + 1).cumsum()]
        self.category = category

    def draw(self, sources, count, rng):
        groups = np.unique(self.category[sources])
        start = self.offsets[groups]
        stop = np.minimum(start + 84, self.offsets[groups + 1])
        valid = stop > start
        return self.tracks[rng.integers(start[valid, None], stop[valid, None], size=(valid.sum(), count))].ravel()


class Distractors:
    def __init__(self, catalog, matrix, supported):
        self.matrix = matrix
        self.transposed = matrix.T.tocsr()
        frequency = np.diff(self.transposed.indptr)
        self.tracks = np.flatnonzero(supported & (frequency > 0)).astype(np.int32)
        if not len(self.tracks):
            raise ValueError("Hard-negative sampling needs active supported tracks.")
        self.head = self.tracks[np.argsort(-frequency[self.tracks], kind="stable")[:20_000]]
        self.artist = CategoryPool(catalog.artist, self.tracks, frequency)
        self.album = CategoryPool(catalog.album, self.tracks, frequency)
        self.supported = supported

    def shared(self, rng):
        return np.r_[rng.choice(self.tracks, 32), rng.choice(self.head, 32)]

    def neighbors(self, item, rng):
        seeds = rng.choice(item.seeds, min(2, len(item.seeds)), replace=False)
        left = self.transposed.indptr[seeds]
        right = self.transposed.indptr[seeds + 1]
        valid = right > left
        picks = rng.integers(left[valid, None], right[valid, None], size=(valid.sum(), 6)).ravel()
        rows = self.transposed.indices[picks]
        start = self.matrix.indptr[rows]
        stop = self.matrix.indptr[rows + 1]
        if not item.random_order:
            # The graph stores one-based positions. Prefer the continuation of each matching seed.
            start = np.minimum(start + self.transposed.data[picks].astype(np.int32), stop - 1)
            stop = np.minimum(start + 24, stop)
        return self.matrix.indices[rng.integers(start, stop)]

    def draw(self, item, positives, rng):
        seeds = rng.choice(item.seeds, min(len(item.seeds), 2), replace=False)
        related = np.r_[seeds, positives]
        pools = np.r_[self.artist.draw(related, 3, rng), self.album.draw(positives, 2, rng), self.neighbors(item, rng)]
        pools = np.unique(pools[self.supported[pools]])
        pools = pools[~np.isin(pools, item.full)]
        return rng.choice(pools, min(HARD_COUNT, len(pools)), replace=False)


def hard_loss(model, inputs, batch, sampler, rng):
    seeds, random_order = pack_seeds(batch)
    positive_ids = np.full((len(batch), POSITIVE_SAMPLES), -1, dtype=np.int32)
    hard_ids = np.full((len(batch), HARD_COUNT), -1, dtype=np.int32)
    for row, item in enumerate(batch):
        positives = rng.choice(item.target, min(len(item.target), POSITIVE_SAMPLES), replace=False)
        negatives = sampler.draw(item, positives, rng)
        positive_ids[row, :len(positives)] = positives
        hard_ids[row, :len(negatives)] = negatives

    positive_mask = positive_ids >= 0
    hard_mask = hard_ids >= 0
    shared = np.unique(np.r_[positive_ids[positive_mask], sampler.shared(rng)])
    shared_mask = np.stack([~np.isin(shared, item.full) for item in batch])
    if not shared_mask.any():
        return None
    tracks = np.union1d(shared, hard_ids[hard_mask])
    profiles = model.playlists(inputs, seeds, random_order)
    logits = (profiles @ model.tracks(inputs, tracks).T) / TEMPERATURE
    positive = logits.gather(1, torch.from_numpy(np.searchsorted(tracks, np.maximum(positive_ids, 0))))
    broad = logits[:, np.searchsorted(tracks, shared)].masked_fill(~torch.from_numpy(shared_mask), -1e9)
    base = F.softplus(broad.logsumexp(dim=1, keepdim=True) - positive)
    hard = logits.gather(1, torch.from_numpy(np.searchsorted(tracks, np.maximum(hard_ids, 0))))
    hard = hard.masked_fill(~torch.from_numpy(hard_mask), -1e9)
    contrast = F.softplus(hard.logsumexp(dim=1, keepdim=True) - positive)
    effective = torch.from_numpy(hard_mask.any(axis=1)[:, None] & positive_mask)
    valid = torch.from_numpy(positive_mask & shared_mask.any(axis=1)[:, None])
    return 0.65 * base[valid].mean() + 0.35 * contrast[effective].mean() if effective.any() else base[valid].mean()


@torch.inference_mode()
def assess(model, inputs, examples, sampler, args):
    model.eval()
    rng = np.random.default_rng(args.seed + 1)
    losses = []
    for start in range(0, len(examples), args.batch_size):
        loss = hard_loss(model, inputs, examples[start:start + args.batch_size], sampler, rng)
        if loss is not None:
            losses.append(loss.item())
    return float(np.mean(losses)) if losses else None


def load_saved(path, catalog, matrix, validation, args):
    options = SimpleNamespace(threads=args.threads, seed=args.seed, output=args.output,
                              transformer_checkpoint=path)
    return train(catalog, matrix, validation, options)


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    catalog = load_catalog(args.dataset, audio=False, title_metadata=True)
    matrix, titles, training, validation, _ = load_training(args.dataset, catalog, 5000, 1000, 2026, ordered=True)
    if len(training) != 5000 or len(validation) != 1000:
        raise ValueError("The fixed ranking and validation split was unavailable.")
    model, inputs, pretraining = load_saved(args.checkpoint, catalog, matrix, validation, args)
    if args.extra_rank_playlists:
        from .highscore import additional_training

        _, reference, report = load_saved(args.reference_checkpoint, catalog, matrix, validation, args)
        reserve = additional_training(args.extra_rank_playlists)
        matrix, _, _ = reserve(matrix, titles, reference, report, inputs, pretraining)
    del titles, training

    rng = np.random.default_rng(args.seed)
    examples = sampled_playlists(matrix, inputs.supported, args.playlists, rng)
    heldout = validation_examples(validation, inputs.supported)
    sampler = Distractors(catalog, matrix, inputs.supported)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.0001)
    report = dict(pretraining)
    report["hard_negative_finetune"] = {"rank_playlists_excluded": args.extra_rank_playlists + 5000,
                                       "train_playlists": len(examples), "seed": args.seed,
                                       "epochs": [], "best_epoch": None,
                                       "baseline_loss": assess(model, inputs, heldout, sampler, args)}
    history = report["hard_negative_finetune"]
    print(f"FM hard-negative fine-tuning: {len(examples):,} masked background playlists, "
          f"baseline held-out sampled loss {history['baseline_loss']}", flush=True)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(examples))
        started = time.monotonic()
        losses = []
        for start in range(0, len(order), args.batch_size):
            batch = [examples[i] for i in order[start:start + args.batch_size]]
            loss = hard_loss(model, inputs, batch, sampler, rng)
            if loss is None:
                continue
            if not torch.isfinite(loss):
                raise ValueError("FM hard-negative loss diverged.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
            if len(losses) == 10 or len(losses) % 150 == 0:
                print(f"FM hard epoch {epoch}: {start + len(batch):,}/{len(order):,}, "
                      f"loss {np.mean(losses[-100:]):.4f}, {time.monotonic() - started:.1f}s", flush=True)
        if not losses:
            raise ValueError("No FM hard-negative batches produced a loss.")
        valid = assess(model, inputs, heldout, sampler, args)
        average = float(np.mean(losses))
        elapsed = time.monotonic() - started
        history["epochs"].append({"epoch": epoch, "train_loss": average, "validation_loss": valid, "seconds": elapsed})
        score = valid if valid is not None else average
        if score < best:
            best = score
            history["best_epoch"] = epoch
            saved.update(weights=model.state_dict(), report=report)
            temporary = args.output / "fm_transformer.pt.part"
            torch.save(saved, temporary)
            temporary.replace(args.output / "fm_transformer.pt")
        (args.output / "fm_training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"FM hard epoch {epoch}/{args.epochs}: train {average:.4f}, validation {valid}, {elapsed:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/ensemble/transformer/fm_transformer.pt"))
    parser.add_argument("--reference-checkpoint", type=Path, default=Path("artifacts/fm-transformer/fm_transformer.pt"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/fm-hard"))
    parser.add_argument("--extra-rank-playlists", type=int, default=5500)
    parser.add_argument("--playlists", type=int, default=120000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2029)
    parser.add_argument("--learning-rate", type=float, default=0.00025)
    args = parser.parse_args()
    if min(args.playlists, args.epochs, args.batch_size, args.threads, args.learning_rate) <= 0 or args.extra_rank_playlists < 0:
        parser.error("Use positive fine-tuning sizes and learning rate with a nonnegative rank-playlist extension.")
    if args.output / "fm_transformer.pt" == args.checkpoint:
        parser.error("Write the fine-tuned checkpoint to a different path.")
    run(args)


if __name__ == "__main__":
    main()
