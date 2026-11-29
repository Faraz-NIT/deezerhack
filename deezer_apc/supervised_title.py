"""Learn title-to-track likelihood in the fixed collaborative space."""

import argparse
from pathlib import Path
import json
from time import monotonic

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit, logsumexp
from sklearn.feature_extraction import FeatureHasher
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits


SCENARIOS = ("title_only", "title_first_1")
BLENDS = (0.40, 0.65, 0.85, 1.0)
MODEL_VERSION = 1


def title_terms(title):
    words = title.casefold()[:160].split()[:16]
    terms = {f"word:{word}": 2.0 for word in words}
    for first, second in zip(words, words[1:]):
        terms[f"phrase:{first} {second}"] = 1.3
    for word in words:
        wrapped = f"^{word}$"
        for length in (3, 4):
            for start in range(len(wrapped) - length + 1):
                terms[f"char:{wrapped[start:start + length]}"] = 0.42
    return terms


def unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)


class TitleEncoder:
    def __init__(self, weights, idf):
        self.weights = weights
        self.idf = idf
        self.hasher = FeatureHasher(n_features=len(weights), input_type="dict", dtype=np.float32)

    def design(self, titles, fit=False):
        design = self.hasher.transform(map(title_terms, titles))
        design.eliminate_zeros()
        if fit:
            frequency = np.bincount(design.indices, minlength=design.shape[1])
            self.idf[:] = ((1 + np.log1p(len(titles) / np.maximum(frequency, 1))) ** 0.25).clip(1, 1.8)
            # At inference an unseen hash bucket must not inject a random vector.
            self.idf[frequency == 0] = 0
        design.data *= self.idf[design.indices]
        design.eliminate_zeros()
        return normalize(design, norm="l2", copy=False)

    def profiles(self, titles):
        if len(titles) == 0:
            return np.empty((0, self.weights.shape[1]), dtype=np.float32)
        return unit(self.design(titles) @ self.weights)


def load_encoder(path):
    """Restore the title model, candidate track IDs and seed mix from a screen."""
    with np.load(path, allow_pickle=False) as saved:
        if saved["version"].item() != MODEL_VERSION:
            raise ValueError("Unsupported supervised title checkpoint version.")
        encoder = TitleEncoder(saved["title_weights"], saved["idf"])
        return encoder, saved["candidate_ids"], saved["title_first_1_weight"].item()


def highest(ids, values, limit):
    if len(ids) == 0 or limit == 0:
        return np.empty(0, dtype=np.intp)
    if len(ids) > limit:
        cutoff = np.partition(values, len(ids) - limit)[len(ids) - limit]
        better = np.flatnonzero(values > cutoff)
        tied = np.flatnonzero(values == cutoff)
        chosen = tied[np.argsort(ids[tied], kind="stable")[:limit - len(better)]]
        eligible = np.r_[better, chosen]
    else:
        eligible = np.arange(len(ids))
    return eligible[np.lexsort((ids[eligible], -values[eligible]))]


class TrackBank:
    def __init__(self, track_ids, vectors, candidate_count):
        if len(track_ids) != len(vectors) or not 0 < candidate_count <= len(track_ids):
            raise ValueError("The track bank needs matching IDs, embeddings and a nonempty candidate head.")
        self.ids, self.vectors = track_ids, vectors
        self.candidate_count = candidate_count
        self.order = np.argsort(track_ids)
        self.keys = track_ids[self.order]

    def lookup(self, ids):
        positions = np.searchsorted(self.keys, ids)
        valid = positions < len(self.keys)
        valid[valid] = self.keys[positions[valid]] == ids[valid]
        rows = np.full(len(ids), -1, dtype=np.int32)
        rows[valid] = self.order[positions[valid]]
        return rows

    def propose(self, profiles, queries, limit):
        vectors, ids = self.vectors[:self.candidate_count], self.ids[:self.candidate_count]
        results = []
        for start in range(0, len(queries), 16):
            scores = profiles[start:start + 16] @ vectors.T
            for i, values in enumerate(scores):
                query = queries[start + i]
                if not profiles[start + i].any():
                    results.append(ids[:0])
                    continue
                visible = self.lookup(query.seeds)
                visible = visible[(visible >= 0) & (visible < self.candidate_count)]
                values[visible] = -np.inf
                keep = highest(ids, values, max(0, min(limit, len(ids) - len(np.unique(visible)))))
                results.append(ids[keep])
        return results


def mixed_profiles(encoder, bank, queries, title_weight):
    profiles = encoder.profiles([query.title for query in queries])
    if title_weight == 1.0:
        return profiles
    for i, query in enumerate(queries):
        if query.scenario != "title_first_1" or not profiles[i].any() or not len(query.seeds):
            continue
        row = bank.lookup(query.seeds[:1])[0]
        if row >= 0:
            profiles[i] = title_weight * profiles[i] + (1 - title_weight) * bank.vectors[row]
    return unit(profiles)


def batch_gradient(design, weights, members, vectors, negative_cdf, rng, positive_count, random_count, temperature):
    positives = np.full((len(members), positive_count), -1, dtype=np.int32)
    for row, ids in enumerate(members):
        draw = min(len(ids), positive_count)
        positives[row, :draw] = rng.choice(ids, draw, replace=False)
    valid = positives >= 0
    distractors = np.searchsorted(negative_cdf, rng.random(random_count), side="right")
    candidates = np.unique(np.r_[positives[valid], distractors])
    mask = np.stack([~np.isin(candidates, ids, assume_unique=True) for ids in members])
    chosen = np.searchsorted(candidates, np.maximum(positives, candidates[0]))
    valid &= mask.any(axis=1)[:, None]
    row, column = np.nonzero(valid)
    if not len(row):
        return None
    tracks = vectors[candidates]
    unnormalized = design @ weights
    norms = np.maximum(np.linalg.norm(unnormalized, axis=1, keepdims=True), 1e-8)
    profiles = unnormalized / norms
    logits = profiles @ tracks.T / temperature
    masked = np.where(mask, logits, -1e6)
    negative_sum = logsumexp(masked, axis=1)
    target = chosen[row, column]
    margin = negative_sum[row] - logits[row, target]
    slope = expit(margin) / len(margin)
    negative_weight = np.bincount(row, weights=slope, minlength=len(members)).astype(np.float32)
    gradient = np.exp(masked - negative_sum[:, None]) * negative_weight[:, None]
    np.add.at(gradient, (row, target), -slope)
    update = gradient @ tracks / temperature
    update = (update - profiles * (profiles * update).sum(axis=1, keepdims=True)) / norms
    return design.T @ update, float(np.logaddexp(0, margin).mean())


def step_epoch(encoder, design, members, bank, negative_cdf, accumulated, rng, args):
    order = rng.permutation(len(members))
    losses = []
    for start in range(0, len(order), args.batch_size):
        rows = order[start:start + args.batch_size]
        batch = design[rows]
        active = np.unique(batch.indices)
        if not len(active):
            continue
        indexes = np.searchsorted(active, batch.indices)
        compact = csr_matrix((batch.data, indexes, batch.indptr), shape=(len(rows), len(active)))
        data = [members[row] for row in rows]
        result = batch_gradient(compact, encoder.weights[active], data, bank.vectors, negative_cdf, rng,
                                args.positives, args.negatives, args.temperature)
        if result is None:
            continue
        gradient, loss = result
        accumulated[active] += (gradient ** 2).mean(axis=1)
        encoder.weights[active] -= args.learning_rate * gradient / np.sqrt(accumulated[active, None] + 1e-5)
        losses.append(loss)
    if not losses or not np.isfinite(losses).all():
        raise ValueError("Title likelihood training did not produce finite contrastive losses.")
    return float(np.mean(losses))


def background_fit(args, bank, matrix, titles, frequency, development):
    rng = np.random.default_rng(args.seed)
    titled = np.flatnonzero(np.asarray(titles, dtype=bool))
    rows = rng.choice(titled, min(len(titled), args.playlists), replace=False)
    names, members = [], []
    for row in rows:
        lo, hi = matrix.indptr[row:row + 2]
        compact = bank.lookup(matrix.indices[lo:hi])
        usable = np.unique(compact[(compact >= 0) & (compact < bank.candidate_count)])
        if len(usable) >= 2:
            names.append(titles[row])
            members.append(usable)
    if not members:
        raise ValueError("No titled training playlists contain two supported candidate tracks.")
    weights = rng.normal(0, .045, size=(args.hashes, bank.vectors.shape[1])).astype(np.float32)
    encoder = TitleEncoder(weights, np.ones(args.hashes, dtype=np.float32))
    design = encoder.design(names, fit=True)
    accumulated = np.zeros(args.hashes, dtype=np.float32)
    negative_cdf = np.sqrt(frequency[bank.ids[:bank.candidate_count]] + 1.).cumsum()
    negative_cdf /= negative_cdf[-1]
    best, best_weight, best_weights = -1., 1., None
    history = []
    for epoch in range(1, args.epochs + 1):
        started = monotonic()
        loss = step_epoch(encoder, design, members, bank, negative_cdf, accumulated, rng, args)
        quality, blend = development_score(encoder, bank, development)
        record = {"epoch": epoch, "loss": loss, "development_recall_at_100": quality,
                  "title_first_1_weight": blend, "seconds": monotonic() - started}
        history.append(record)
        print(json.dumps(record), flush=True)
        if quality > best:
            best, best_weight, best_weights = quality, blend, encoder.weights.copy()
    encoder.weights[:] = best_weights
    return encoder, best_weight, {"background_playlists": len(members), "epochs": history}


def development_score(encoder, bank, development):
    def recall(queries, title_weight):
        profiles = mixed_profiles(encoder, bank, queries, title_weight)
        proposed = bank.propose(profiles, queries, 100)
        return float(np.mean([np.isin(ids, query.target).sum() / query.target_count
                              for query, ids in zip(queries, proposed, strict=True)]))

    only, one = ([query for query in development if query.scenario == scenario] for scenario in SCENARIOS)
    if not only or not one:
        raise ValueError("Development requires a playlist from both target scenarios.")
    pure = recall(only, 1.)
    seeded, title_weight = max((recall(one, weight), weight) for weight in BLENDS)
    return (pure + seeded) / 2, title_weight


def inputs(args, metadata):
    from .augment_audio import checkpoint_support, collaborative_support
    from .data import load_catalog, load_embeddings, load_training, paths
    from .highscore import additional_training

    if (int(metadata.get("extra_rank_playlists", 0)), int(metadata.get("original_training_groups", -1))) != (16000, 0):
        raise ValueError("The supervised title screen expects C's 16,000 appended-only training groups.")
    catalog = load_catalog(args.dataset, audio=False, collaborative_embeddings=False)
    matrix, titles, ranking, holdout, _ = load_training(args.dataset, catalog, 5000, 1000, 2026, ordered=True)
    if len(ranking) != 5000 or len(holdout) != 1000:
        raise ValueError("The reference ranking and holdout masks were not reproduced.")
    support = collaborative_support(args.dataset, catalog)
    original, original_report = checkpoint_support(args.reference_checkpoint, catalog, support)
    expanded, expanded_report = checkpoint_support(args.transformer_checkpoint, catalog, support)
    matrix, titles, appended = additional_training(16000)(matrix, titles, original, original_report,
                                                           expanded, expanded_report)
    if len(appended) != 16000:
        raise ValueError("The C rank-training masks were not reproduced.")
    rng = np.random.default_rng(args.seed + 1)
    development = []
    for scenario in SCENARIOS:
        eligible = [query for query in appended if query.scenario == scenario]
        selected = rng.choice(len(eligible), min(len(eligible), args.development), replace=False)
        development.extend(eligible[row] for row in selected)
    frequency = np.bincount(matrix.indices, minlength=matrix.shape[1])
    active = np.flatnonzero((frequency > 0) & support).astype(np.int32)
    head = np.sort(active[highest(active, frequency[active], args.tracks)])
    if not len(head):
        raise ValueError("The background graph has no supported candidate tracks.")
    # Additional visible seeds are usable for inference without entering the candidate or negative bank.
    visible = np.concatenate([query.seeds for query in development + holdout if query.scenario == "title_first_1"])
    ids = np.r_[head, np.setdiff1d(np.unique(visible[support[visible]]), head, assume_unique=True)]
    lookup = {catalog.ids[track]: row for row, track in enumerate(ids)}
    encoded = load_embeddings(paths(args.dataset, "tracks"), "collaborative_embedding", lookup)
    if encoded is None or not np.all(encoded.magnitude > 0):
        raise ValueError("Some tracks in the compact collaborative bank could not be decoded.")
    return matrix, titles, frequency, TrackBank(ids, encoded.vectors, len(head)), development, holdout


def coverage(encoder, bank, queries, split, title_weight, limit):
    selected = [(row, query) for row, query in enumerate(queries) if query.scenario in SCENARIOS]
    visible = [query for _, query in selected]
    proposals = bank.propose(mixed_profiles(encoder, bank, visible, title_weight), visible, limit)
    by_scenario = {scenario: [] for scenario in SCENARIOS}
    for (row, query), proposed in zip(selected, proposals, strict=True):
        lo, hi = split["offsets"][row:row + 2]
        old, labels = split["ids"][lo:hi], split["labels"][lo:hi]
        if np.isin(old, query.seeds).any() or not np.array_equal(np.isin(old, query.target), labels):
            raise ValueError(f"C validation shortlist {row} differs from the reconstructed mask.")
        order = np.lexsort((old, -split["reference"][lo:hi]))
        relevant = np.isin(proposed, query.target)
        new = relevant & ~np.isin(proposed, old)
        new_to_head = relevant & ~np.isin(proposed, old[order[:100]])
        by_scenario[query.scenario].append((len(proposed), relevant.sum() / query.target_count, new.sum(),
                                           new_to_head.sum(), labels.sum() / query.target_count,
                                           (labels.sum() + new.sum()) / query.target_count))
    fields = ("proposals", "retrieval_recall", "novel_relevant", "relevant_outside_C_prior_top100",
              "C_candidate_recall", "C_candidate_recall_with_proposals")
    return {scenario: {"playlists": len(values), **dict(zip(fields, np.mean(values, axis=0).tolist(), strict=True))}
            for scenario, values in by_scenario.items()}


def run(args):
    from .augment_hard import load_split

    metadata = json.loads((args.source / "meta.json").read_text(encoding="utf-8"))
    matrix, titles, frequency, bank, development, holdout = inputs(args, metadata)
    split = load_split(args.source, "validation", holdout, len(metadata["feature_names"]))
    with threadpool_limits(limits=args.threads):
        encoder, weight, report = background_fit(args, bank, matrix, titles, frequency, development)
        report["validation_coverage"] = coverage(encoder, bank, holdout, split, weight, args.proposals)
    report.update(candidate_tracks=bank.candidate_count, title_first_1_weight=weight, proposals=args.proposals)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez(args.output / "title_encoder.npz", version=MODEL_VERSION, title_weights=encoder.weights,
             idf=encoder.idf, candidate_ids=bank.ids[:bank.candidate_count], title_first_1_weight=weight)
    (args.output / "coverage.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--source", type=Path, default=Path("artifacts/highscore-large-seeds/cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/supervised-title"))
    parser.add_argument("--reference-checkpoint", type=Path, default=Path("artifacts/fm-transformer/fm_transformer.pt"))
    parser.add_argument("--transformer-checkpoint", type=Path, default=Path("artifacts/ensemble/transformer/fm_transformer.pt"))
    parser.add_argument("--playlists", type=int, default=50_000)
    parser.add_argument("--tracks", type=int, default=260_000)
    parser.add_argument("--development", type=int, default=128, help="Appended-only dev playlists per target scenario")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--positives", type=int, default=4)
    parser.add_argument("--negatives", type=int, default=64)
    parser.add_argument("--hashes", type=int, default=32768)
    parser.add_argument("--temperature", type=float, default=.15)
    parser.add_argument("--learning-rate", type=float, default=.045)
    parser.add_argument("--proposals", type=int, default=150)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2048)
    args = parser.parse_args()
    positive = (args.playlists, args.tracks, args.development, args.epochs, args.batch_size, args.positives,
                args.negatives, args.hashes, args.temperature, args.learning_rate, args.threads, args.proposals)
    if min(positive) <= 0 or args.tracks < 2:
        parser.error("Use positive training and screening budgets and at least two active tracks.")
    run(args)


if __name__ == "__main__":
    main()
