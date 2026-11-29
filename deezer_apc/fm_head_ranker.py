"""Fine-tune the FM query tower against the frozen PatternKNN candidate head."""

import argparse
from copy import deepcopy
from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from .__main__ import K
from .augment_hard import load_split, unique_candidates
from .augment_multimodal import rebuild_queries
from .boosted_search import write_json
from .fm_transformer import FMTransformer, HIDDEN, MAX_SEEDS, TrackInputs
from .ranker_search import CachedSplit, validation_metrics
from .wide_ranker import replace_head


MODEL_FAMILY = "fm_query_head_v1"
QUERY_PARAMETERS = ("position.", "playlist_token.", "attention.", "output.")


class FrozenTracks:
    @torch.inference_mode()
    def __init__(self, model, inputs, ids):
        available = ids[inputs.supported[ids]]
        self.lookup = np.zeros(len(inputs.supported), dtype=np.int32)
        self.lookup[available] = np.arange(1, len(available) + 1, dtype=np.int32)
        self.vectors = np.zeros((len(available) + 1, HIDDEN), dtype=np.float16)
        print(f"FM head: encoding {len(available):,} frozen track vectors", flush=True)
        for start in range(0, len(available), 4096):
            end = min(start + 4096, len(available))
            self.vectors[start + 1:end + 1] = model.tracks(inputs, available[start:end]).numpy()

    def tracks(self, ids):
        return torch.from_numpy(self.vectors[self.lookup[ids]].astype(np.float32))

    def seeds(self, query):
        return query.seeds[self.lookup[query.seeds] > 0][:MAX_SEEDS]


class QueryFM(FMTransformer):
    def tracks(self, inputs, ids):
        return inputs.tracks(ids)


def initialize(path, catalog, track_ids):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["catalog_size"] != len(catalog.ids) or saved["audio"] or saved["report"]["train_playlists"] != 200_000:
        raise ValueError("The query head needs its original 200,000-playlist collaborative FM checkpoint.")
    inputs = TrackInputs(catalog, saved["artists"].numpy(), saved["albums"].numpy())
    base = FMTransformer(inputs).eval()
    base.load_state_dict(saved["weights"])
    frozen = FrozenTracks(base, inputs, track_ids)
    student = QueryFM(inputs)
    student.load_state_dict(saved["weights"])
    for name, parameter in student.named_parameters():
        parameter.requires_grad_(name.startswith(QUERY_PARAMETERS))
    teacher = deepcopy(student).eval()
    teacher.requires_grad_(False)
    return student, teacher, frozen


def head_order(ids, reference, top, scale):
    order = np.lexsort((ids, -reference))[:top]
    boundary = reference[order[min(K, len(order)) - 1]]
    spread = max(float(reference[order[0]] - boundary), 1e-8)
    return order, scale * (reference[order] - boundary) / spread


@dataclass
class TrainingHeads:
    seeds: np.ndarray
    random: np.ndarray
    candidate_ids: np.ndarray
    labels: np.ndarray
    valid: np.ndarray
    prior: np.ndarray
    targets: np.ndarray


def pack_training(split, queries, first, frozen, top, prior_scale):
    groups = len(queries) - first
    seeds = np.full((groups, MAX_SEEDS), -1, dtype=np.int32)
    random = np.zeros(groups, dtype=bool)
    candidate_ids = np.zeros((groups, top), dtype=np.int32)
    labels = np.zeros((groups, top), dtype=bool)
    valid = np.zeros_like(labels)
    prior = np.zeros((groups, top), dtype=np.float32)
    targets = np.empty(groups, dtype=np.int32)
    size = 0
    for index in range(first, len(queries)):
        q = queries[index]
        lo, hi = split.offsets[index:index + 2]
        query_seeds = frozen.seeds(q)
        if not len(query_seeds):
            continue
        order, scores = head_order(split.ids[lo:hi], split.reference[lo:hi], top, prior_scale)
        relevant = split.labels[lo:hi][order]
        if not relevant.any() or relevant.all():
            continue
        width = len(order)
        seeds[size, :len(query_seeds)] = query_seeds
        random[size] = q.scenario == "title_random_25"
        candidate_ids[size, :width] = split.ids[lo:hi][order]
        labels[size, :width] = relevant
        valid[size, :width] = True
        prior[size, :width] = scores
        targets[size] = q.target_count
        size += 1
    if not size:
        raise ValueError("The appended heads contain no seeded positive/negative training lists.")
    return TrainingHeads(*(column[:size] for column in (seeds, random, candidate_ids, labels, valid, prior, targets)))


def verify_masks(split, queries, label):
    for query, (lo, hi) in zip(queries, zip(split.offsets[:-1], split.offsets[1:], strict=True), strict=True):
        ids = split.ids[lo:hi]
        if np.isin(ids, query.seeds, kind="sort").any():
            raise ValueError(f"{label} cache query {query.id} contains visible tracks.")
        if not np.array_equal(np.isin(ids, query.target, kind="sort"), split.labels[lo:hi]):
            raise ValueError(f"{label} cache query {query.id} no longer matches its hidden track mask.")


def head_loss(residual, prior, labels, valid, targets):
    total = (prior + residual).masked_fill(~valid, -1e5)
    positives = labels.sum(dim=1)
    listwise = -(total.log_softmax(dim=1) * labels).sum(dim=1) / positives
    boundary = total.detach().topk(min(K, total.shape[1]), dim=1).values[:, -1:]
    recall_cost = (F.softplus(boundary - total) * labels).sum(dim=1) / positives
    weights = (targets.float() / 35).clamp_min(0.02).pow(-0.23).clamp(0.55, 1.9)
    regularization = 0.022 * (residual.square() * valid).sum() / valid.sum()
    return ((0.82 * listwise + 0.18 * recall_cost) * weights).mean() + regularization


@torch.inference_mode()
def teacher_profiles(teacher, frozen, heads, batch_size):
    output = np.empty((len(heads.seeds), HIDDEN), dtype=np.float32)
    for start in range(0, len(heads.seeds), batch_size):
        end = min(start + batch_size, len(heads.seeds))
        seeds = heads.seeds[start:end]
        width = int((seeds >= 0).sum(axis=1).max())
        output[start:end] = teacher.playlists(frozen, seeds[:, :width], heads.random[start:end]).numpy()
    return output


class QueryRanker:
    def __init__(self, student, teacher, frozen, top, prior_scale, residual_scale, weight=1.0):
        self.student, self.teacher, self.frozen = student, teacher, frozen
        self.top, self.prior_scale, self.residual_scale, self.weight = top, prior_scale, residual_scale, weight

    @torch.inference_mode()
    def residual(self, query, ids, reference):
        seeds = self.frozen.seeds(query)
        if not len(seeds):
            return None
        order, prior = head_order(ids, reference, self.top, self.prior_scale)
        flags = np.array([query.scenario == "title_random_25"], dtype=bool)
        changed = (self.student.playlists(self.frozen, seeds[None], flags)
                   - self.teacher.playlists(self.frozen, seeds[None], flags))[0]
        difference = torch.einsum("nd,d->n", self.frozen.tracks(ids[order]), changed).numpy()
        return order, prior, difference * self.residual_scale

    def predict(self, query, ids, reference):
        result = self.residual(query, ids, reference) if self.weight else None
        if result is None:
            return reference
        order, prior, residual = result
        return replace_head(reference, order, prior + self.weight * residual)


def read_recipe(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_query_ranker(spec_path, catalog, track_ids, base_checkpoint=None, threads=1):
    """Load a query-aware predictor for caches or final slates including their seed IDs."""
    spec_path = Path(spec_path)
    recipe = read_recipe(spec_path)
    if recipe["checkpoint"] is None:
        return lambda query, ids, reference: reference
    base_checkpoint = Path(base_checkpoint or recipe["base_checkpoint"])
    if sha256(base_checkpoint) != recipe["base_sha256"]:
        raise ValueError("The original FM checkpoint does not match the query-head recipe.")
    torch.set_num_threads(threads)
    student, teacher, frozen = initialize(base_checkpoint, catalog, track_ids)
    saved = torch.load(spec_path.parent / recipe["checkpoint"], map_location="cpu", weights_only=True)
    if saved["model_family"] != MODEL_FAMILY:
        raise ValueError("Unrecognized FM query head checkpoint.")
    missing, unexpected = student.load_state_dict(saved["weights"], strict=False)
    if unexpected or set(missing) != {name for name in student.state_dict() if not name.startswith(QUERY_PARAMETERS)}:
        raise ValueError("The checkpoint contains an incomplete or incompatible query tower.")
    predictor = QueryRanker(student.eval(), teacher, frozen, recipe["top"], recipe["prior_scale"],
                           recipe["residual_scale"], recipe["weight"])
    return predictor.predict


def heldout_scores(validation, queries, predictor, weights):
    outputs = {weight: np.array(validation.reference, dtype=np.float64) for weight in weights}
    predictor.student.eval()
    for q, (lo, hi) in zip(queries, zip(validation.offsets[:-1], validation.offsets[1:], strict=True), strict=True):
        result = predictor.residual(q, validation.ids[lo:hi], validation.reference[lo:hi])
        if result is not None:
            order, prior, residual = result
            for weight, scores in outputs.items():
                scores[lo:hi] = replace_head(validation.reference[lo:hi], order, prior + weight * residual)
    return outputs


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = read_recipe(args.cache / "meta.json")
    extension = int(metadata["extra_rank_playlists"])
    training_head = int(metadata.get("training_head", 0))
    if extension < 1 or training_head < args.top:
        raise ValueError("The query head needs out-of-sample appended groups and a ranked training head at least this wide.")
    catalog, queries = rebuild_queries(args, metadata)
    feature_count = len(metadata["feature_names"])
    arrays = {key: load_split(args.cache, key, group, feature_count) for key, group in queries.items()}
    training, validation = (CachedSplit(**arrays[name]) for name in ("train", "validation"))
    if np.diff(training.offsets).max() > training_head or np.diff(validation.offsets).max() > int(metadata["candidate_budget"]):
        raise ValueError("The candidate widths differ from the fixed cache metadata.")
    first = len(queries["train"]) - extension
    if first not in (0, 5000) or first != int(metadata.get("original_training_groups", first)):
        raise ValueError("Could not identify the cache's appended-only training rows.")
    verify_masks(training, queries["train"], "Training")
    verify_masks(validation, queries["validation"], "Validation")
    candidates = unique_candidates(arrays, len(catalog.ids))
    seeds = np.concatenate([query.seeds for split in queries.values() for query in split])
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    student, teacher, frozen = initialize(args.transformer_checkpoint, catalog, np.union1d(candidates, seeds))
    del catalog, arrays
    heads = pack_training(training, queries["train"], first, frozen, args.top, args.prior_scale)
    del training
    original_profiles = teacher_profiles(teacher, frozen, heads, args.batch_size)
    predictor = QueryRanker(student, teacher, frozen, args.top, args.prior_scale, args.residual_scale)
    parameters = [parameter for parameter in student.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=0.0001)
    baseline = validation_metrics(validation, validation.reference)
    best = baseline["overall"]["score"]
    report = {"reference": baseline, "selected": "reference", "trials": {}, "epochs": [],
              "appended_groups": extension, "eligible_heads": len(heads.seeds)}
    recipe = {"checkpoint": None, "base_checkpoint": str(args.transformer_checkpoint),
              "base_sha256": sha256(args.transformer_checkpoint), "top": args.top, "prior_scale": args.prior_scale,
              "residual_scale": args.residual_scale, "weight": 0.0, "validation_score": best, "selected": "reference"}
    write_json(args.output / "recipe.json", recipe)
    np.save(args.output / "validation_scores.npy", validation.reference, allow_pickle=False)
    print(f"FM slate head: {len(heads.seeds):,}/{extension:,} appended groups, baseline {best:.8f}", flush=True)

    for epoch in range(1, args.epochs + 1):
        start_time = monotonic()
        student.train()
        order = rng.permutation(len(heads.seeds))
        losses = []
        for start in range(0, len(order), args.batch_size):
            batch = order[start:start + args.batch_size]
            seeds = heads.seeds[batch]
            width = int((seeds >= 0).sum(axis=1).max())
            changed = student.playlists(frozen, seeds[:, :width], heads.random[batch]) - torch.from_numpy(original_profiles[batch])
            residual = args.residual_scale * torch.einsum("btd,bd->bt", frozen.tracks(heads.candidate_ids[batch]), changed)
            loss = head_loss(residual, torch.from_numpy(heads.prior[batch]), torch.from_numpy(heads.labels[batch]),
                             torch.from_numpy(heads.valid[batch]), torch.from_numpy(heads.targets[batch]))
            if not torch.isfinite(loss):
                raise ValueError("FM query-head training diverged.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(loss.item())
            if len(losses) == 10 or len(losses) % 100 == 0:
                print(f"FM head epoch {epoch}: {start + len(batch):,}/{len(order):,}, "
                      f"loss {np.mean(losses[-100:]):.4f}", flush=True)
        for weight, scores in heldout_scores(validation, queries["validation"], predictor, (0.25, 0.50, 0.75, 1.0)).items():
            metrics = validation_metrics(validation, scores)
            score = metrics["overall"]["score"]
            name = f"epoch_{epoch}_residual_{weight:.2f}"
            report["trials"][name] = metrics
            print(f"{name}: {score:.8f}", flush=True)
            if score > best:
                best = score
                report["selected"] = name
                recipe.update(checkpoint="query_head.pt", weight=weight, selected=name, validation_score=score)
                state = {key: value for key, value in student.state_dict().items() if key.startswith(QUERY_PARAMETERS)}
                temporary = args.output / "query_head.pt.part"
                torch.save({"weights": state, "model_family": MODEL_FAMILY}, temporary)
                temporary.replace(args.output / "query_head.pt")
                np.save(args.output / "validation_scores.npy", scores, allow_pickle=False)
                write_json(args.output / "recipe.json", recipe)
        seconds = monotonic() - start_time
        report["epochs"].append({"epoch": epoch, "seconds": seconds, "train_loss": float(np.mean(losses))})
        write_json(args.output / "metrics.json", report)
        print(f"FM head epoch {epoch} complete: best {best:.8f}, {seconds:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--cache", type=Path, default=Path("artifacts/highscore-large/cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore-large-fm-head"))
    parser.add_argument("--reference-checkpoint", type=Path, default=Path("artifacts/fm-transformer/fm_transformer.pt"))
    parser.add_argument("--transformer-checkpoint", type=Path, default=Path("artifacts/ensemble/transformer/fm_transformer.pt"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--top", type=int, default=300)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2042)
    parser.add_argument("--prior-scale", type=float, default=3.6)
    parser.add_argument("--residual-scale", type=float, default=8.0)
    parser.add_argument("--learning-rate", type=float, default=0.00018)
    args = parser.parse_args()
    if args.top < K or min(args.epochs, args.threads, args.batch_size, args.prior_scale,
                          args.residual_scale, args.learning_rate) <= 0:
        parser.error("Use positive training sizes/scales and at least 50 head candidates.")
    run(args)


if __name__ == "__main__":
    main()
