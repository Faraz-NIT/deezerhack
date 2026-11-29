"""Learn candidate-to-seed relevance near the submission cutoff for title-plus-ten playlists."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .__main__ import K
from .augment_hard import load_split
from .augment_multimodal import rebuild_queries
from .boosted_search import write_json
from .fm_head_ranker import FrozenTracks, sha256, verify_masks
from .fm_transformer import FMTransformer, HIDDEN, TrackInputs
from .ranker_search import CachedSplit, validation_metrics
from .union_head_ranker import training_boundary
from .wide_ranker import load_predictor as load_wide


SCENARIO = "title_first_10"
SEED_LIMIT = 10
MODEL_FAMILY = "seed_interaction_v1"


class TrackPairs:
    def __init__(self, base_checkpoint, catalog, track_ids):
        saved = torch.load(base_checkpoint, map_location="cpu", weights_only=True)
        if saved["catalog_size"] != len(catalog.ids) or saved["audio"] or saved["report"]["train_playlists"] != 200_000:
            raise ValueError("Late interaction requires the original 200k collaborative FM track tower.")
        inputs = TrackInputs(catalog, saved["artists"].numpy(), saved["albums"].numpy())
        model = FMTransformer(inputs)
        model.load_state_dict(saved["weights"])
        self.frozen = FrozenTracks(model.eval(), inputs, track_ids)
        self.artist, self.album = catalog.artist, catalog.album

    def batch(self, candidates, seeds):
        safe = seeds.clip(min=0)
        valid = (seeds >= 0) & (self.frozen.lookup[safe] > 0)

        def shared(codes):
            left, right = codes[candidates], codes[safe]
            return (left[:, :, None] == right[:, None, :]) & (right[:, None, :] > 0)

        return (self.frozen.tracks(candidates), self.frozen.tracks(safe), torch.from_numpy(valid),
                torch.from_numpy(shared(self.artist)), torch.from_numpy(shared(self.album)))


class LateInteraction(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.query = nn.Linear(HIDDEN, 3 * 12, bias=False)
        self.key = nn.Linear(HIDDEN, 3 * 12, bias=False)
        self.pair = nn.Sequential(nn.Linear(8, 20), nn.SiLU(), nn.Linear(20, 12), nn.SiLU())
        self.gate = nn.Linear(12, 1)
        self.tabular = nn.Sequential(nn.Linear(width, 40), nn.LayerNorm(40), nn.SiLU(), nn.Linear(40, 24), nn.SiLU())
        self.residual = nn.Sequential(nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1))
        self.intercept = nn.Parameter(torch.tensor(-2.1))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, tabular, tracks, seeds, valid, same_artist, same_album):
        query = F.normalize(self.query(tracks).unflatten(-1, (3, 12)), dim=-1)
        key = F.normalize(self.key(seeds).unflatten(-1, (3, 12)), dim=-1)
        learned = torch.einsum("bchd,bshd->bcsh", query, key)
        cosine = torch.einsum("bcd,bsd->bcs", tracks, seeds)
        gram = torch.einsum("bkd,bsd->bks", seeds, seeds)
        diagonal = gram.diagonal(dim1=1, dim2=2)
        coherence = ((gram * valid[:, None, :]).sum(dim=2) - diagonal) / (valid.sum(dim=1, keepdim=True) - 1).clamp_min(1)
        position = (torch.arange(seeds.shape[1], dtype=seeds.dtype, device=seeds.device) + 1) / SEED_LIMIT
        cues = torch.stack((cosine, same_artist.float(), same_album.float(), position.expand_as(cosine),
                            coherence[:, None, :].expand_as(cosine)), dim=-1)
        hidden = self.pair(torch.cat((learned, cues), dim=-1))
        mask = valid[:, None, :]
        gate = (self.gate(hidden).squeeze(-1) + 1.8 * cosine).masked_fill(~mask, -1e4)
        pooled = torch.einsum("bcs,bcsh->bch", gate.softmax(dim=-1), hidden)
        maximum = hidden.masked_fill(~mask[..., None], -1e4).amax(dim=2)
        normalized = (tabular.sign() * tabular.abs().log1p() - self.mean) / self.scale
        base = self.tabular(normalized.clamp(-8, 8))
        return self.residual(torch.cat((base, pooled, maximum), dim=-1)).squeeze(-1)


def boundary_rows(ids, reference, protected, limit):
    order = np.lexsort((ids, -reference))
    if len(order) < K or len(order) <= protected:
        return order[:0], np.empty(0, dtype=np.float32), 0.0
    if ((protected and reference[order[protected - 1]] == reference[order[protected]])
            or (limit < len(order) and reference[order[limit - 1]] == reference[order[limit]])):
        return order[:0], np.empty(0, dtype=np.float32), 0.0
    cutoff = reference[order[K - 1]]
    spread = max(float(reference[order[protected]] - cutoff), 1e-8)
    band = order[protected:limit]
    prior = np.clip((reference[band] - cutoff) / spread, -4, 3).astype(np.float32)
    return band, prior, spread


def candidate_features(features, band, prior, spread, protected):
    rank = np.arange(protected + 1, protected + 1 + len(band), dtype=np.float32)
    return np.column_stack((features[band], prior, 1 / np.sqrt(rank), np.full(len(band), spread, np.float32)))


def rerank_band(ids, reference, band, values):
    """Permute only the prior scores within the unprotected slice."""
    order = np.lexsort((ids[band], -values))
    result = reference.copy()
    result[band[order]] = reference[band]
    return result


@dataclass
class TrainingBands:
    candidates: np.ndarray
    seeds: np.ndarray
    tabular: np.ndarray
    prior: np.ndarray
    labels: np.ndarray
    valid: np.ndarray


def pack(training, queries, first, track_pairs, protected, limit):
    target_groups = np.flatnonzero(training.scenario[first:] == SCENARIO) + first
    shape = len(target_groups), limit - protected
    candidates = np.zeros(shape, dtype=np.int32)
    seed_ids = np.full((len(target_groups), SEED_LIMIT), -1, dtype=np.int32)
    tabular = np.zeros((*shape, training.features.shape[1] + 3), dtype=np.float32)
    prior = np.zeros(shape, dtype=np.float32)
    labels = np.zeros(shape, dtype=bool)
    valid = np.zeros_like(labels)
    count = 0
    for group in target_groups:
        query = queries[group]
        seeds = query.seeds[:SEED_LIMIT]
        if not (track_pairs.frozen.lookup[seeds] > 0).any():
            continue
        lo, hi = training.offsets[group:group + 2]
        ids, raw = training.ids[lo:hi], training.features[lo:hi]
        band, baseline, spread = boundary_rows(ids, training.reference[lo:hi], protected, limit)
        targets = training.labels[lo:hi][band]
        if not targets.any() or targets.all():
            continue
        size = len(band)
        candidates[count, :size] = ids[band]
        seed_ids[count, :len(seeds)] = seeds
        tabular[count, :size] = candidate_features(raw, band, baseline, spread, protected)
        prior[count, :size] = baseline
        labels[count, :size] = targets
        valid[count, :size] = True
        count += 1
    if not count:
        raise ValueError("No appended title-plus-ten heads contain supported positive/negative training pairs.")
    return TrainingBands(*(array[:count] for array in (candidates, seed_ids, tabular, prior, labels, valid)))


def boundary_loss(residual, prior, labels, valid, protected, intercept):
    logits = prior + residual
    rank = torch.arange(logits.shape[1], device=logits.device) + protected + 1
    close = 0.22 + torch.exp(-(rank - K).abs() / 28)
    positives = (labels & valid).sum(dim=1)
    balance = ((valid.sum(dim=1) - positives) / positives.clamp_min(1)).pow(0.55).clamp(2, 8)
    weights = torch.where(labels, balance[:, None], 1.0) * close * valid
    cross = F.binary_cross_entropy_with_logits(logits + intercept, labels.float(), reduction="none")
    probability = (cross * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1e-8)

    selected = labels.float().topk(int(positives.max()), dim=1).indices
    pos = logits.gather(1, selected)
    pos_rank = rank[selected]
    pair = torch.sqrt(close[selected, None] * close[None, None])
    pair *= 1 + (pos_rank[:, :, None] > K) * (rank[None, None] <= K)
    pair *= labels.gather(1, selected)[:, :, None] & (valid & ~labels)[:, None, :]
    ordering = (F.softplus(logits[:, None, :] - pos[:, :, None]) * pair).sum(dim=(1, 2))
    ordering /= pair.sum(dim=(1, 2)).clamp_min(1e-8)
    regularization = 0.02 * (residual.square() * valid).sum() / valid.sum()
    return (0.65 * probability + 0.35 * ordering).mean() + regularization


class SeedRanker:
    def __init__(self, model, tracks, protected, limit, weight=1.0):
        self.model, self.tracks, self.protected, self.limit, self.weight = model, tracks, protected, limit, weight

    @torch.inference_mode()
    def correction(self, query, ids, features, reference):
        if query.scenario != SCENARIO:
            return None
        seeds = query.seeds[:SEED_LIMIT]
        if not (self.tracks.frozen.lookup[seeds] > 0).any():
            return None
        band, prior, spread = boundary_rows(ids, reference, self.protected, self.limit)
        if not len(band):
            return None
        raw = candidate_features(features, band, prior, spread, self.protected)
        values = self.model(torch.from_numpy(raw[None]), *self.tracks.batch(ids[band][None], seeds[None]))[0].numpy()
        return band, prior, values

    def predict(self, query, ids, features, reference):
        result = self.correction(query, ids, features, reference) if self.weight else None
        if result is None:
            return reference
        band, prior, residual = result
        return rerank_band(ids, reference, band, prior + self.weight * residual)


def load_seed_ranker(spec_path, catalog, track_ids, base_checkpoint=None, threads=1):
    spec_path = Path(spec_path)
    recipe = json.loads(spec_path.read_text(encoding="utf-8"))
    if recipe["checkpoint"] is None:
        return lambda query, ids, features, reference: reference
    base_checkpoint = Path(base_checkpoint or recipe["base_checkpoint"])
    if sha256(base_checkpoint) != recipe["base_sha256"]:
        raise ValueError("The base FM checkpoint does not match this late-interaction recipe.")
    torch.set_num_threads(threads)
    data = torch.load(spec_path.parent / recipe["checkpoint"], map_location="cpu", weights_only=True)
    if data["model_family"] != MODEL_FAMILY:
        raise ValueError("Unrecognized late-interaction checkpoint.")
    model = LateInteraction(recipe["width"])
    model.load_state_dict(data["weights"])
    tracks = TrackPairs(base_checkpoint, catalog, track_ids)
    return SeedRanker(model.eval(), tracks, recipe["protected"], recipe["limit"], recipe["weight"]).predict


def evaluate_prior(split, spec):
    if spec is None:
        return split.reference
    model = load_wide(spec)
    values = np.empty(len(split.ids), dtype=np.float64)
    for row, (lo, hi) in enumerate(zip(split.offsets[:-1], split.offsets[1:], strict=True)):
        values[lo:hi] = model(split.ids[lo:hi], split.features[lo:hi], split.fusion[lo:hi], split.scenario[row],
                               split.reference[lo:hi])
    return values


def needed_tracks(catalog_size, data, protected, limit):
    needed = np.zeros(catalog_size, dtype=bool)
    for split, queries, first, reference in data:
        for group in np.flatnonzero(split.scenario[first:] == SCENARIO) + first:
            lo, hi = split.offsets[group:group + 2]
            ids = split.ids[lo:hi]
            if ids.min() < 0 or ids.max() >= catalog_size:
                raise ValueError("A cached candidate ID falls outside the catalog.")
            band, _, _ = boundary_rows(ids, reference[lo:hi], protected, limit)
            needed[ids[band]] = True
            needed[queries[group].seeds[:SEED_LIMIT]] = True
    return np.flatnonzero(needed).astype(np.int32)


def validate(model, track_pairs, split, queries, reference, protected, limit):
    weights = (0.25, 0.50, 0.75, 1.0)
    results = {weight: np.array(reference, dtype=np.float64) for weight in weights}
    predictor = SeedRanker(model.eval(), track_pairs, protected, limit)
    for row in np.flatnonzero(split.scenario == SCENARIO):
        lo, hi = split.offsets[row:row + 2]
        ids = split.ids[lo:hi]
        result = predictor.correction(queries[row], ids, split.features[lo:hi], reference[lo:hi])
        if result is not None:
            band, prior, correction = result
            for weight, scores in results.items():
                scores[lo:hi] = rerank_band(ids, reference[lo:hi], band, prior + weight * correction)
    return results


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((args.cache / "meta.json").read_text(encoding="utf-8"))
    if int(metadata.get("training_head", 0)) < args.limit:
        raise ValueError("The training cache must contain the full late-interaction slice.")
    catalog, queries = rebuild_queries(args, metadata)
    arrays = {name: load_split(args.cache, name, group, len(metadata["feature_names"])) for name, group in queries.items()}
    training, validation = (CachedSplit(**arrays[name]) for name in ("train", "validation"))
    first = training_boundary(training, metadata)
    verify_masks(training, queries["train"], "Training")
    verify_masks(validation, queries["validation"], "Validation")
    reference = evaluate_prior(validation, args.evaluation_prior)
    data = ((training, queries["train"], first, training.reference), (validation, queries["validation"], 0, reference))
    needed = needed_tracks(len(catalog.ids), data, args.protected, args.limit)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    tracks = TrackPairs(args.transformer_checkpoint, catalog, needed)
    del catalog, data, arrays
    heads = pack(training, queries["train"], first, tracks, args.protected, args.limit)
    del training
    model = LateInteraction(heads.tabular.shape[-1])
    sample = heads.tabular[::9][heads.valid[::9]]
    sample = np.sign(sample) * np.log1p(np.abs(sample))
    model.mean.copy_(torch.from_numpy(sample.mean(axis=0, dtype=np.float64).astype(np.float32)))
    model.scale.copy_(torch.from_numpy(np.maximum(sample.std(axis=0, dtype=np.float64), 0.04).astype(np.float32)))
    del sample
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.015)
    baseline = validation_metrics(validation, reference)
    best = baseline["overall"]["score"]
    report = {"reference": baseline, "selected": "reference", "trials": {}, "training_groups": len(heads.candidates)}
    spec = {"checkpoint": None, "base_checkpoint": str(args.transformer_checkpoint), "base_sha256": sha256(args.transformer_checkpoint),
            "width": heads.tabular.shape[-1], "protected": args.protected, "limit": args.limit, "weight": 0.0,
            "evaluation_prior": str(args.evaluation_prior) if args.evaluation_prior else None,
            "validation_score": best, "selected": "reference"}
    write_json(args.output / "recipe.json", spec)
    np.save(args.output / "validation_scores.npy", reference, allow_pickle=False)
    print(f"Seed interaction: {len(heads.candidates):,} ranked training groups, baseline {best:.8f}", flush=True)

    for epoch in range(1, args.epochs + 1):
        started = monotonic()
        order = rng.permutation(len(heads.candidates))
        losses = []
        model.train()
        for start in range(0, len(order), args.batch_size):
            batch = order[start:start + args.batch_size]
            residual = model(torch.from_numpy(heads.tabular[batch]), *tracks.batch(heads.candidates[batch], heads.seeds[batch]))
            loss = boundary_loss(residual, torch.from_numpy(heads.prior[batch]), torch.from_numpy(heads.labels[batch]),
                                 torch.from_numpy(heads.valid[batch]), args.protected, model.intercept)
            if not torch.isfinite(loss):
                raise ValueError("Late-interaction training diverged.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        for weight, scores in validate(model, tracks, validation, queries["validation"], reference, args.protected, args.limit).items():
            metrics = validation_metrics(validation, scores)
            score = metrics["overall"]["score"]
            name = f"epoch_{epoch}_interaction_{weight:.2f}"
            report["trials"][name] = metrics
            print(f"{name}: overall {score:.8f}, title+10 {metrics[SCENARIO]['score']:.8f}", flush=True)
            if score > best:
                best = score
                report["selected"] = name
                spec.update(checkpoint="seed_interaction.pt", weight=weight, selected=name, validation_score=score)
                temp = args.output / "seed_interaction.pt.part"
                torch.save({"weights": model.state_dict(), "model_family": MODEL_FAMILY}, temp)
                temp.replace(args.output / "seed_interaction.pt")
                np.save(args.output / "validation_scores.npy", scores, allow_pickle=False)
                write_json(args.output / "recipe.json", spec)
        write_json(args.output / "metrics.json", report)
        print(f"Seed interaction epoch {epoch}: loss {np.mean(losses):.4f}, best {best:.8f}, {monotonic() - started:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--cache", type=Path, default=Path("artifacts/highscore-large-seeds/cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore-large-seed-interaction"))
    parser.add_argument("--reference-checkpoint", type=Path, default=Path("artifacts/fm-transformer/fm_transformer.pt"))
    parser.add_argument("--transformer-checkpoint", type=Path, default=Path("artifacts/ensemble/transformer/fm_transformer.pt"))
    parser.add_argument("--evaluation-prior", type=Path)
    parser.add_argument("--protected", type=int, default=20)
    parser.add_argument("--limit", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--seed", type=int, default=2045)
    parser.add_argument("--learning-rate", type=float, default=0.0015)
    args = parser.parse_args()
    if not 0 <= args.protected < K < args.limit or min(args.epochs, args.threads, args.batch_size, args.learning_rate) <= 0:
        parser.error("Use a slice containing cutoff 50 and positive training sizes and learning rate.")
    run(args)


if __name__ == "__main__":
    main()
