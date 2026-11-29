"""Warm-start FM with a gated compact audio view and playlist hard negatives."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .augment_audio import AudioReranker, checkpoint_support
from .augment_hard import EncodedHardTransformer, unique_candidates
from .data import load_catalog, load_training
from .fm_hard import Distractors, assess, hard_loss
from .fm_transformer import FMTransformer, TrackInputs, sampled_playlists, validation_examples
from .highscore import additional_training


MODEL_FAMILY = "fm_multimodal_v1"
FEATURE_NAME = "multimodal_fm_similarity"


class CompactViews(TrackInputs):
    def __init__(self, catalog, artists, albums, audio):
        super().__init__(catalog, artists, albums)
        self.audio = audio.audio.vectors
        self.audio_lookup = audio.lookup
        self.has_collaborative = catalog.collaborative.magnitude > 0
        self.supported |= self.audio_lookup >= 0

    def audio_vectors(self, ids):
        rows = self.audio_lookup[ids]
        valid = rows >= 0
        encoded = np.zeros((*ids.shape, self.audio.shape[1]), dtype=np.float32)
        encoded[valid] = self.audio[rows[valid]]
        return torch.from_numpy(encoded), torch.from_numpy(valid)


class MultiViewFM(FMTransformer):
    def __init__(self, inputs):
        super().__init__(inputs)
        self.view_gate = nn.Linear(4, 1)
        with torch.no_grad():
            self.view_gate.weight.copy_(torch.tensor([[-1.20, 0.18, 0.50, 0.21]]))
            self.view_gate.bias.fill_(0.15)

    def tracks(self, inputs, ids):
        collaborative = self.collaborative_projection(torch.from_numpy(inputs.collaborative[ids]))
        available = torch.from_numpy(inputs.has_collaborative[ids])
        audio, audio_available = inputs.audio_vectors(ids)
        acoustic = self.audio_projection(audio)
        popular = torch.from_numpy(inputs.popularity[ids])
        metadata = (self.artist(torch.from_numpy(inputs.artist[ids]))
                    + self.album(torch.from_numpy(inputs.album[ids])) + self.popularity(popular))
        if self.training:
            roll = torch.rand(available.shape)
            paired = available & audio_available
            drop_collaborative = paired & (roll < 0.12)
            drop_audio = paired & (roll > 0.90)
            collaborative = collaborative.masked_fill(drop_collaborative[..., None], 0)
            acoustic = acoustic.masked_fill(drop_audio[..., None], 0)
            available = available & ~drop_collaborative
            audio_available = audio_available & ~drop_audio
        base = collaborative + self.metadata_projection(metadata)
        agreement = F.cosine_similarity(base, acoustic, dim=-1, eps=1e-6)
        controls = torch.stack((available.float(), popular.float() / 32, agreement,
                                acoustic.norm(dim=-1).log1p()), dim=-1)
        gain = 1.65 * self.view_gate(controls).sigmoid() * audio_available[..., None]
        vectors = F.normalize(base + gain * acoustic, dim=-1)
        return vectors * torch.from_numpy(inputs.supported[ids])[..., None]


@torch.inference_mode()
def align_audio(model, inputs, active, rng):
    overlap = active[inputs.has_collaborative[active] & (inputs.audio_lookup[active] >= 0)]
    if not len(overlap):
        return 0
    selected = rng.choice(overlap, min(len(overlap), 64_000), replace=False)
    audio = inputs.audio[inputs.audio_lookup[selected]].astype(np.float32)
    target = F.normalize(model.collaborative_projection(torch.from_numpy(inputs.collaborative[selected])), dim=1).numpy()
    gram = audio.T @ audio
    diagonal = np.diag_indices_from(gram)
    gram[diagonal] += max(float(gram.diagonal().mean()) * 0.015, 0.1)
    projection = np.linalg.solve(gram, audio.T @ target)
    model.audio_projection.weight.copy_(torch.from_numpy(projection.T.copy()))
    return len(selected)


def load_multimodal(path, dataset, catalog, track_ids=None, threads=1):
    """Open the saved model, optionally decoding audio only for the IDs to be scored."""
    torch.set_num_threads(threads)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["catalog_size"] != len(catalog.ids) or saved.get("model_family") != MODEL_FAMILY:
        raise ValueError("The checkpoint does not match this catalog and multimodal FM model.")
    audio = AudioReranker(dataset, catalog, track_ids=track_ids, width=saved["audio_width"])
    inputs = CompactViews(catalog, saved["artists"].numpy(), saved["albums"].numpy(), audio)
    model = MultiViewFM(inputs)
    model.load_state_dict(saved["weights"])
    return model.eval(), inputs, saved["report"]


def cached_track_ids(queries, candidate_ids, catalog_size):
    candidates = unique_candidates({"candidates": {"ids": candidate_ids}}, catalog_size)
    return np.union1d(candidates, np.concatenate([query.seeds for query in queries]))


def score_cached_candidates(model, inputs, queries, candidate_ids, offsets):
    """Return one score per input candidate, preserving its original flat index."""
    if len(offsets) != len(queries) + 1 or offsets[0] != 0 or offsets[-1] != len(candidate_ids):
        raise ValueError("Candidate offsets must align with all reconstructed playlists.")
    if np.any(np.diff(offsets) <= 0):
        raise ValueError("The cache contains an empty candidate group.")
    ids = unique_candidates({"candidates": {"ids": candidate_ids}}, len(inputs.supported))
    encoded = EncodedHardTransformer(model, inputs, ids)
    profiles, _, _ = encoded.prepare(queries, 1)
    aligned = np.empty(len(candidate_ids), dtype=np.float32)
    for row, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        aligned[lo:hi] = encoded.similarity(candidate_ids[lo:hi], profiles[row])
    return aligned


def prepare_training(args):
    catalog = load_catalog(args.dataset, audio=False)
    matrix, titles, rank_train, validation, _ = load_training(args.dataset, catalog, 5000, 1000, 2026, ordered=True)
    if len(rank_train) != 5000 or len(validation) != 1000:
        raise ValueError("The original ranking and validation split could not be reproduced.")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if saved["catalog_size"] != len(catalog.ids) or saved["audio"] or saved["report"]["train_playlists"] != 200_000:
        raise ValueError("Warm-start from the original 200,000-playlist collaborative-only FM checkpoint.")
    if args.extra_rank_playlists:
        support = catalog.collaborative.magnitude > 0
        reference, original_report = checkpoint_support(args.reference_checkpoint, catalog, support)
        expanded, expanded_report = checkpoint_support(args.checkpoint, catalog, support)
        extend = additional_training(args.extra_rank_playlists)
        matrix, titles, additional = extend(matrix, titles, reference, original_report, expanded, expanded_report)
        if len(additional) != args.extra_rank_playlists:
            raise ValueError("The additional ranking exclusions could not be reproduced.")
    active = np.flatnonzero(np.bincount(matrix.indices, minlength=matrix.shape[1])).astype(np.int32)
    validation_ids = np.concatenate([np.r_[query.seeds, query.target] for query in validation])
    audio = AudioReranker(args.dataset, catalog, track_ids=np.union1d(active, validation_ids), width=args.audio_width)
    model_inputs = CompactViews(catalog, saved["artists"].numpy(), saved["albums"].numpy(), audio)
    model = MultiViewFM(model_inputs)
    missing, unexpected = model.load_state_dict(saved["weights"], strict=False)
    if set(missing) != {"view_gate.weight", "view_gate.bias", "audio_projection.weight"} or unexpected:
        raise ValueError("The base checkpoint does not match the multimodal backbone.")
    sampler = Distractors(catalog, matrix, model_inputs.supported)
    return model, model_inputs, matrix, validation, active, sampler, saved


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model, inputs, matrix, validation, active, sampler, saved = prepare_training(args)
    pairs = align_audio(model, inputs, active, rng)
    examples = sampled_playlists(matrix, inputs.supported, args.playlists, rng)
    heldout = validation_examples(validation, inputs.supported)
    fusion = list(model.audio_projection.parameters()) + list(model.view_gate.parameters())
    new_parameters = {id(parameter) for parameter in fusion}
    backbone = [parameter for parameter in model.parameters() if id(parameter) not in new_parameters]
    optimizer = torch.optim.AdamW([{"params": backbone}, {"params": fusion, "lr": 0.0007}],
                                  lr=0.00018, weight_decay=0.0001)
    report = dict(saved["report"])
    history = {"rank_playlists_excluded": 5000 + args.extra_rank_playlists, "train_playlists": len(examples),
               "tracks_with_audio": int(np.count_nonzero(inputs.audio_lookup >= 0)), "paired_track_alignment": pairs,
               "audio_width": inputs.audio.shape[1], "base_checkpoint": str(args.checkpoint), "seed": args.seed,
               "baseline_loss": assess(model, inputs, heldout, sampler, args), "best_epoch": None, "epochs": []}
    report["multimodal_finetune"] = history
    print(f"FM multimodal: {len(examples):,} background masks, {pairs:,} paired audio alignments, "
          f"initial held-out sampled loss {history['baseline_loss']}", flush=True)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        started = monotonic()
        model.train()
        order = rng.permutation(len(examples))
        losses = []
        for start in range(0, len(order), args.batch_size):
            batch = [examples[i] for i in order[start:start + args.batch_size]]
            loss = hard_loss(model, inputs, batch, sampler, rng)
            if loss is None:
                continue
            if not torch.isfinite(loss):
                raise ValueError("Multimodal FM loss diverged.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
            if len(losses) == 10 or len(losses) % 125 == 0:
                print(f"FM multimodal epoch {epoch}: {start + len(batch):,}/{len(order):,}, "
                      f"loss {np.mean(losses[-100:]):.4f}, {monotonic() - started:.1f}s", flush=True)
        if not losses:
            raise ValueError("No eligible multimodal contrastive batches were produced.")
        validation_loss = assess(model, inputs, heldout, sampler, args)
        training_loss = float(np.mean(losses))
        elapsed = monotonic() - started
        history["epochs"].append({"epoch": epoch, "train_loss": training_loss,
                                  "validation_loss": validation_loss, "seconds": elapsed})
        result = validation_loss if validation_loss is not None else training_loss
        if result < best:
            best = result
            history["best_epoch"] = epoch
            saved.update(weights=model.state_dict(), audio=True, audio_width=args.audio_width,
                         model_family=MODEL_FAMILY, report=report)
            temporary = args.output / "fm_multimodal.pt.part"
            torch.save(saved, temporary)
            temporary.replace(args.output / "fm_multimodal.pt")
        (args.output / "fm_training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"FM multimodal epoch {epoch}/{args.epochs}: train {training_loss:.4f}, validation {validation_loss}, "
              f"{elapsed:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--output", type=Path, default=Path("artifacts/fm-multimodal"))
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/ensemble/transformer/fm_transformer.pt"))
    parser.add_argument("--reference-checkpoint", type=Path, default=Path("artifacts/fm-transformer/fm_transformer.pt"))
    parser.add_argument("--extra-rank-playlists", type=int, default=16000)
    parser.add_argument("--playlists", type=int, default=100000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--audio-width", type=int, default=96)
    parser.add_argument("--seed", type=int, default=2037)
    args = parser.parse_args()
    if min(args.playlists, args.epochs, args.batch_size, args.threads) < 1 or args.extra_rank_playlists < 0:
        parser.error("Use positive training sizes and nonnegative additional rank exclusions.")
    if not 1 <= args.audio_width <= 120:
        parser.error("Use 1–120 compact audio projection dimensions.")
    if (args.output / "fm_multimodal.pt").resolve() == args.checkpoint.resolve():
        parser.error("Write the multimodal checkpoint to a separate path.")
    run(args)


if __name__ == "__main__":
    main()
