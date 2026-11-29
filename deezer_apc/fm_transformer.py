from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import SCENARIOS
from .retrieval import make_faiss


HIDDEN = 128
HEADS = 8
MAX_SEEDS = 32
METADATA_WIDTH = 16
POSITIVE_SAMPLES = 4
RANDOM_NEGATIVES = 64
TEMPERATURE = 0.12


def popular_categories(category, frequency, limit):
    counts = np.bincount(category, weights=frequency)
    available = np.flatnonzero(counts[1:]) + 1
    ordered = np.lexsort((available, -counts[available]))
    return available[ordered[:limit]].astype(np.int32)


def track_codes(category, featured):
    mapping = np.zeros(int(category.max()) + 1, dtype=np.int32)
    mapping[featured] = np.arange(1, len(featured) + 1, dtype=np.int32)
    return mapping[category]


class TrackInputs:
    def __init__(self, catalog, artists, albums):
        self.collaborative = catalog.collaborative.vectors
        self.audio = catalog.audio.vectors if catalog.audio is not None else None
        self.artist = track_codes(catalog.artist, artists)
        self.album = track_codes(catalog.album, albums)
        rank = np.log1p(catalog.popularity)
        self.popularity = np.ceil(32 * rank / max(float(rank.max()), 1.0)).astype(np.int32)
        self.artist_count = len(artists) + 1
        self.album_count = len(albums) + 1
        self.supported = ((catalog.collaborative.magnitude > 0) | (self.artist > 0) | (self.album > 0))
        if catalog.audio is not None:
            self.supported |= catalog.audio.magnitude > 0


def initial_projection(input_width, output_width):
    layer = nn.Linear(input_width, output_width, bias=False)
    if input_width == output_width:
        nn.init.eye_(layer.weight)
    else:
        nn.init.orthogonal_(layer.weight)
    return layer


class FMTransformer(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.collaborative_projection = initial_projection(inputs.collaborative.shape[1], HIDDEN)
        self.audio_projection = None
        if inputs.audio is not None:
            self.audio_projection = nn.Linear(inputs.audio.shape[1], HIDDEN, bias=False)
            nn.init.normal_(self.audio_projection.weight, std=0.012)
        self.artist = nn.Embedding(inputs.artist_count, METADATA_WIDTH, padding_idx=0)
        self.album = nn.Embedding(inputs.album_count, METADATA_WIDTH, padding_idx=0)
        self.popularity = nn.Embedding(33, METADATA_WIDTH, padding_idx=0)
        for embedding in (self.artist, self.album, self.popularity):
            nn.init.normal_(embedding.weight[1:], std=0.08)
        self.metadata_projection = nn.Linear(METADATA_WIDTH, HIDDEN, bias=False)
        nn.init.normal_(self.metadata_projection.weight, std=0.025)
        self.position = nn.Embedding(MAX_SEEDS + 1, HIDDEN)
        self.playlist_token = nn.Embedding(2, HIDDEN)
        nn.init.normal_(self.position.weight, std=0.018)
        nn.init.normal_(self.playlist_token.weight, std=0.018)
        self.attention = nn.TransformerEncoderLayer(
            HIDDEN, HEADS, dim_feedforward=HIDDEN * 2, batch_first=True,
            activation="gelu", dropout=0.05, norm_first=True,
        )
        self.output = nn.Linear(HIDDEN, HIDDEN, bias=False)
        nn.init.normal_(self.output.weight, std=0.018)
        self.register_buffer("causal", torch.ones(MAX_SEEDS + 1, MAX_SEEDS + 1, dtype=torch.bool).triu(1), persistent=False)

    def tracks(self, inputs, ids):
        dense = self.collaborative_projection(torch.from_numpy(inputs.collaborative[ids]))
        if self.audio_projection is not None:
            dense = dense + self.audio_projection(torch.from_numpy(inputs.audio[ids]))
        metadata = (self.artist(torch.from_numpy(inputs.artist[ids]))
                    + self.album(torch.from_numpy(inputs.album[ids]))
                    + self.popularity(torch.from_numpy(inputs.popularity[ids])))
        vectors = F.normalize(dense + self.metadata_projection(metadata), dim=-1)
        return vectors * torch.from_numpy(inputs.supported[ids])[..., None]

    def playlists(self, inputs, seeds, random_order):
        padding = torch.from_numpy(seeds < 0)
        random_order = torch.from_numpy(random_order)
        width = seeds.shape[1]
        count = (~padding).sum(dim=1)
        tracks = self.tracks(inputs, np.maximum(seeds, 0)).masked_fill(padding[..., None], 0.0)
        position = self.position(torch.arange(width))[None, :, :] * (~random_order)[:, None, None]
        summary = self.playlist_token(random_order.long()) + self.position(count) * (~random_order)[:, None]
        tokens = torch.cat((tracks + position, summary[:, None, :]), dim=1)
        mask = F.pad(padding, (0, 1))
        features = self.attention(tokens, src_mask=self.causal[:width + 1, :width + 1], src_key_padding_mask=mask)
        pooled = tracks.sum(dim=1) / count.clamp_min(1)[:, None]
        return F.normalize(pooled + self.output(features[:, -1, :]), dim=-1)


@dataclass
class MaskedTracks:
    seeds: np.ndarray
    target: np.ndarray
    full: np.ndarray
    random_order: bool


def sampled_playlists(matrix, supported, count, rng, used_rows=None):
    """Mask ordered graph rows after rank-training and validation playlists have been removed."""
    distributions = Counter()
    for _, seeds, weight in SCENARIOS.values():
        if seeds:
            distributions[seeds] += weight
    seed_counts = rng.choice(list(distributions), count, p=np.asarray(list(distributions.values())) / sum(distributions.values()))
    lengths = np.diff(matrix.indptr)
    selected = np.zeros(matrix.shape[0], dtype=bool)
    result = []
    for known, requested in sorted(Counter(seed_counts).items(), reverse=True):
        eligible = np.flatnonzero((lengths > known) & ~selected)
        rng.shuffle(eligible)
        accepted = 0
        for row in eligible:
            lo, hi = matrix.indptr[row:row + 2]
            full = matrix.indices[lo:hi]
            random_order = known == 25
            if random_order:
                visible = np.zeros(len(full), dtype=bool)
                visible[rng.choice(len(full), known, replace=False)] = True
                seeds, hidden = full[visible], full[~visible]
            else:
                seeds, hidden = full[:known], full[known:]
            seeds, hidden = seeds[supported[seeds]], hidden[supported[hidden]]
            if len(seeds) and len(hidden):
                selected[row] = True
                result.append(MaskedTracks(seeds, hidden, full, random_order))
                accepted += 1
                if accepted == requested:
                    break
    if len(result) != count:
        print(f"FM-Transformer found {len(result):,} eligible examples of {count:,} requested", flush=True)
    if not result:
        raise ValueError("No eligible FM-Transformer training playlists.")
    if used_rows is not None:
        used_rows |= selected
    return result


def pack_seeds(examples):
    width = min(MAX_SEEDS, max(len(example.seeds) for example in examples))
    ids = np.full((len(examples), width), -1, dtype=np.int32)
    for row, example in enumerate(examples):
        seeds = example.seeds[:width]
        ids[row, :len(seeds)] = seeds
    return ids, np.asarray([example.random_order for example in examples], dtype=bool)


def batch_loss(model, inputs, batch, negative_pool, rng):
    seed_ids, random_order = pack_seeds(batch)
    targets = np.full((len(batch), POSITIVE_SAMPLES), -1, dtype=np.int32)
    for i, example in enumerate(batch):
        sample = rng.choice(example.target, min(len(example.target), POSITIVE_SAMPLES), replace=False)
        targets[i, :len(sample)] = sample
    positive_mask = targets >= 0
    distractors = rng.choice(negative_pool, RANDOM_NEGATIVES)
    # Other playlists' sampled positives provide additional negatives after exclusion.
    candidates = np.unique(np.r_[targets[positive_mask], distractors])
    negatives = np.stack([~np.isin(candidates, item.full, kind="sort") for item in batch])
    active = positive_mask & negatives.any(axis=1)[:, None]
    if not active.any():
        return None
    profiles = model.playlists(inputs, seed_ids, random_order)
    tracks = model.tracks(inputs, candidates)
    logits = (profiles @ tracks.T) / TEMPERATURE
    target_positions = np.searchsorted(candidates, np.maximum(targets, 0))
    positive_logits = logits.gather(1, torch.from_numpy(target_positions))
    # Finite mask value also keeps gradients finite on rows with no negatives.
    log_negative = logits.masked_fill(~torch.from_numpy(negatives), -1e9).logsumexp(dim=1, keepdim=True)
    return F.softplus(log_negative - positive_logits)[torch.from_numpy(active)].mean()


def validation_examples(queries, supported):
    result = []
    for query in queries:
        seeds, targets = query.seeds[supported[query.seeds]], query.target[supported[query.target]]
        if len(seeds) and len(targets):
            full = np.r_[query.seeds, query.target]
            result.append(MaskedTracks(seeds, targets, full, query.scenario == "title_random_25"))
    return result


def train(catalog, matrix, validation, args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    checkpoint = args.output / "fm_transformer.pt"
    if args.transformer_checkpoint is not None:
        saved = torch.load(args.transformer_checkpoint, map_location="cpu", weights_only=True)
        if saved["catalog_size"] != len(catalog.ids) or saved["audio"] != (catalog.audio is not None):
            raise ValueError("FM-Transformer checkpoint catalog or audio settings differ from this run.")
        inputs = TrackInputs(catalog, saved["artists"].numpy(), saved["albums"].numpy())
        model = FMTransformer(inputs)
        model.load_state_dict(saved["weights"])
        return model.eval(), inputs, saved["report"]

    rng = np.random.default_rng(args.seed)
    frequency = np.bincount(matrix.indices, minlength=matrix.shape[1])
    artists = popular_categories(catalog.artist, frequency, 8192)
    albums = popular_categories(catalog.album, frequency, 16384)
    inputs = TrackInputs(catalog, artists, albums)
    examples = sampled_playlists(matrix, inputs.supported, args.transformer_playlists, rng)
    explicit_validation = validation_examples(validation, inputs.supported)
    negative_pool = np.flatnonzero(inputs.supported & (frequency > 0)).astype(np.int32)
    model = FMTransformer(inputs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    batch_size = args.transformer_batch_size
    report = {"train_playlists": len(examples), "validation_playlists_with_seeds_and_targets": len(explicit_validation),
              "layers": 1, "heads": HEADS, "width": HIDDEN, "batch_size": batch_size,
              "epochs": [], "best_epoch": None}
    best = float("inf")
    print(f"Training FM-Transformer on {len(examples):,} masked playlists, batch size {batch_size}", flush=True)
    for epoch in range(1, args.transformer_epochs + 1):
        model.train()
        start_time = time.monotonic()
        losses = []
        order = rng.permutation(len(examples))
        for start in range(0, len(order), batch_size):
            batch = [examples[i] for i in order[start:start + batch_size]]
            loss = batch_loss(model, inputs, batch, negative_pool, rng)
            if loss is None:
                continue
            if not bool(torch.isfinite(loss)):
                raise ValueError("FM-Transformer loss diverged.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
            if (epoch == 1 and len(losses) == 10) or len(losses) % 100 == 0:
                elapsed = time.monotonic() - start_time
                print(f"FM epoch {epoch}: {min(start + len(batch), len(order)):,}/{len(order):,}, "
                      f"loss {np.mean(losses[-100:]):.4f}, {elapsed:.1f}s", flush=True)
        if not losses:
            raise ValueError("No FM-Transformer training batches contained eligible negatives.")
        model.eval()
        valid_losses = []
        validation_rng = np.random.default_rng(args.seed + 1)
        with torch.no_grad():
            for start in range(0, len(explicit_validation), batch_size):
                batch = explicit_validation[start:start + batch_size]
                loss = batch_loss(model, inputs, batch, negative_pool, validation_rng)
                if loss is not None:
                    valid_losses.append(loss.item())
        train_loss = float(np.mean(losses))
        valid_loss = float(np.mean(valid_losses)) if valid_losses else None
        rank_loss = valid_loss if valid_loss is not None else train_loss
        elapsed = time.monotonic() - start_time
        report["epochs"].append({"epoch": epoch, "train_loss": train_loss, "validation_loss": valid_loss, "seconds": elapsed})
        print(f"FM epoch {epoch}/{args.transformer_epochs}: train {train_loss:.4f}, validation {valid_loss}, {elapsed:.1f}s", flush=True)
        if rank_loss < best:
            best = rank_loss
            report["best_epoch"] = epoch
            temporary = checkpoint.with_suffix(".pt.part")
            torch.save({"weights": model.state_dict(), "artists": torch.from_numpy(artists), "albums": torch.from_numpy(albums),
                        "catalog_size": len(catalog.ids), "audio": inputs.audio is not None, "report": report}, temporary)
            temporary.replace(checkpoint)
        (args.output / "fm_training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["weights"])
    return model.eval(), inputs, report


class TransformerSource:
    def __init__(self, model, inputs, threads, retrieve_candidates=True):
        self.model, self.inputs = model, inputs
        ids = np.flatnonzero(inputs.supported)
        self.vectors = np.zeros((len(inputs.supported), HIDDEN), dtype=np.float16)
        print(f"Encoding {len(ids):,} tracks for FM-Transformer scoring", flush=True)
        with torch.no_grad():
            for start in range(0, len(ids), 4096):
                block = ids[start:start + 4096]
                self.vectors[block] = model.tracks(inputs, block).numpy()
        self.index = None
        if retrieve_candidates:
            print("Building FM-Transformer FAISS index", flush=True)
            self.index = make_faiss(self.vectors, threads, ids)

    @torch.no_grad()
    def prepare(self, queries, limit):
        profiles = np.zeros((len(queries), HIDDEN), dtype=np.float32)
        inputs = []
        rows = []
        for row, query in enumerate(queries):
            supported = query.seeds[self.inputs.supported[query.seeds]]
            if len(supported):
                rows.append(row)
                inputs.append(MaskedTracks(supported, None, None, query.scenario == "title_random_25"))
        for start in range(0, len(inputs), 256):
            seeds, flags = pack_seeds(inputs[start:start + 256])
            vectors = self.model.playlists(self.inputs, seeds, flags).numpy()
            profiles[rows[start:start + 256]] = vectors

        if self.index is None:
            return profiles, None, None
        width = min(limit + max((len(query.seeds) for query in queries), default=0), self.index.ntotal)
        scores = np.zeros((len(queries), width), dtype=np.float32)
        ids = np.full((len(queries), width), -1, dtype=np.int32)
        if rows:
            values, labels = self.index.search(profiles[rows], width)
            scores[rows], ids[rows] = values, labels
        return profiles, ids, scores

    def similarity(self, ids, profile):
        return np.einsum("ij,j->i", self.vectors[ids].astype(np.float32), profile)
