"""Add observed seed context to a candidate cache without rebuilding retrieval."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.linalg import solve_triangular

from .data import load_embeddings, paths


FEATURE_NAMES = (
    "seed_context_artist_diversity", "seed_context_album_diversity",
    "seed_context_artist_dominance", "seed_context_album_dominance",
    "seed_context_collaborative_coverage", "seed_context_collaborative_coherence",
    "seed_context_first_cosine", "seed_context_last_cosine", "seed_context_recent_cosine",
    "seed_context_top3_cosine", "seed_context_ridge_alignment",
    "seed_context_dominant_artist", "seed_context_dominant_album",
)


class SeedContext:
    """Compute seed-context features for either the full catalog or a compact cache."""

    feature_names = FEATURE_NAMES

    def __init__(self, catalog, lookup=None, embedding=None):
        self.artist, self.album = catalog.artist, catalog.album
        self.lookup = lookup
        self.embedding = catalog.collaborative if lookup is None else embedding

    @classmethod
    def compact(cls, dataset, catalog, needed):
        index = {catalog.ids[track]: row for row, track in enumerate(needed)}
        embedding = load_embeddings(paths(dataset, "tracks"), "collaborative_embedding", index)
        lookup = np.full(len(catalog.ids), -1, dtype=np.int32)
        lookup[needed] = np.arange(len(needed), dtype=np.int32)
        return cls(catalog, lookup, embedding)

    @staticmethod
    def category_features(codes, candidate_codes):
        known = codes[codes > 0]
        if not len(known):
            return 0.0, 0.0, np.zeros(len(candidate_codes), dtype=bool)
        groups, counts = np.unique(known, return_counts=True)
        largest = counts.max()
        dominant = groups[counts == largest] if largest >= 2 or len(known) == 1 else groups[:0]
        return len(groups) / len(known), largest / len(known), np.isin(candidate_codes, dominant)

    def available(self, ids):
        rows = self.lookup[ids] if self.lookup is not None else ids
        valid = rows >= 0
        valid[valid] = self.embedding.magnitude[rows[valid]] > 0
        return rows, valid

    def features(self, query, ids):
        out = np.zeros((len(ids), len(FEATURE_NAMES)), dtype=np.float32)
        if not len(query.seeds) or not len(ids):
            return out
        ordered = query.scenario != "title_random_25"
        _, unique = np.unique(query.seeds, return_index=True)
        seeds = query.seeds[np.sort(unique)] if ordered else np.sort(query.seeds[unique])
        diversity, dominance, match = self.category_features(self.artist[seeds], self.artist[ids])
        out[:, 0], out[:, 2], out[:, 11] = diversity, dominance, match
        diversity, dominance, match = self.category_features(self.album[seeds], self.album[ids])
        out[:, 1], out[:, 3], out[:, 12] = diversity, dominance, match
        if self.embedding is None:
            return out

        seed_rows, supported = self.available(seeds)
        context = self.embedding.vectors[seed_rows[supported]]
        count = len(context)
        out[:, 4] = count / max(query.seed_count, len(seeds))
        if not count:
            return out
        gram = context @ context.T
        if count > 1:
            out[:, 5] = np.clip((gram.sum() - gram.trace()) / (count * (count - 1)), -1, 1)

        candidate_rows, valid = self.available(ids)
        if not valid.any():
            return out
        vectors = self.embedding.vectors[candidate_rows[valid]]
        similarities = vectors @ context.T
        strongest = min(3, count)
        largest = np.partition(similarities, count - strongest, axis=1)[:, -strongest:]
        out[valid, 9] = np.clip(largest.mean(axis=1), -1, 1)
        # Penalize repeated or collinear seed directions before measuring seed-space energy.
        gram.flat[::count + 1] += 0.35
        projected = solve_triangular(np.linalg.cholesky(gram), similarities.T, lower=True, check_finite=False)
        out[valid, 10] = np.sqrt(np.clip(np.einsum("ij,ij->j", projected, projected), 0, 1))

        if ordered:
            if supported[0]:
                out[valid, 6] = np.clip(similarities[:, 0], -1, 1)
            if supported[-1]:
                out[valid, 7] = np.clip(similarities[:, -1], -1, 1)
            recent = supported[-3:]
            if recent.any():
                count_recent = int(recent.sum())
                weights = np.arange(1, len(recent) + 1, dtype=np.float32)[recent]
                center = weights @ context[-count_recent:]
                norm = max(float(np.linalg.norm(center)), 1e-8)
                out[valid, 8] = np.clip((similarities[:, -count_recent:] @ weights) / norm, -1, 1)
        return out


def write_features(path, split, arrays, queries, encoder):
    source = arrays["features"]
    width = source.shape[1]
    output = np.lib.format.open_memmap(path, mode="w+", dtype=source.dtype,
                                       shape=(len(source), width + len(FEATURE_NAMES)))
    try:
        for row, query in enumerate(queries):
            start, stop = arrays["offsets"][row:row + 2]
            ids = arrays["ids"][start:stop]
            if np.isin(ids, query.seeds, kind="sort").any():
                raise ValueError(f"{split} cache group {row} contains a visible track.")
            if not np.array_equal(np.isin(ids, query.target, kind="sort"), arrays["labels"][start:stop]):
                raise ValueError(f"{split} labels for group {row} differ from its reconstructed hidden tracks.")
            output[start:stop, :width] = source[start:stop]
            output[start:stop, width:] = encoder.features(query, ids)
            if (row + 1) % 1024 == 0 or row + 1 == len(queries):
                print(f"Seed context {split}: {row + 1:,}/{len(queries):,} playlists", flush=True)
        output.flush()
    finally:
        del output


def run(args):
    from .augment_audio import rebuild_queries
    from .augment_hard import FIELDS, link_or_copy, load_split, unique_candidates

    if args.output.exists():
        raise FileExistsError(f"Use a new cache destination: {args.output}")
    metadata = json.loads((args.source / "meta.json").read_text(encoding="utf-8"))
    names = metadata["feature_names"]
    if set(names).intersection(FEATURE_NAMES):
        raise ValueError("The source cache already contains seed-context features.")
    original_groups = int(metadata.get("original_training_groups", 5000))
    if original_groups not in {0, 5000}:
        raise ValueError("The source cache must retain either all or none of the original training groups.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    catalog, _, queries = rebuild_queries(args, {**metadata, "original_training_groups": 5000})
    if not original_groups:
        queries["train"] = queries["train"][5000:]
    splits = {split: load_split(args.source, split, group, len(names)) for split, group in queries.items()}
    candidates = unique_candidates(splits, len(catalog.ids))
    seeds = np.concatenate([query.seeds for group in queries.values() for query in group])
    needed = np.union1d(candidates, seeds)
    print(f"Reading collaborative vectors for {len(needed):,} candidate and visible seed tracks", flush=True)
    encoder = SeedContext.compact(args.dataset, catalog, needed)
    del catalog

    with TemporaryDirectory(dir=args.output.parent, prefix=f".{args.output.name}-") as temporary:
        stage = Path(temporary) / "cache"
        stage.mkdir()
        for split, arrays in splits.items():
            write_features(stage / f"{split}_features.npy", split, arrays, queries[split], encoder)
            for name in FIELDS[1:]:
                filename = f"{split}_{name}.npy"
                link_or_copy(args.source / filename, stage / filename)
        names.extend(FEATURE_NAMES)
        metadata["seed_context"] = True
        (stage / "meta.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        stage.rename(args.output)
    print(f"Seed-context features saved to {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-checkpoint", type=Path, default=Path("artifacts/fm-transformer/fm_transformer.pt"))
    parser.add_argument("--transformer-checkpoint", type=Path, default=Path("artifacts/ensemble/transformer/fm_transformer.pt"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
