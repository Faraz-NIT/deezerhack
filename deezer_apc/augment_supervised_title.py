"""Append supervised title relevance to fixed C candidate rows."""

import argparse
from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .supervised_title import SCENARIOS, load_encoder, mixed_profiles


FEATURE_NAMES = (
    "supervised_title_similarity", "supervised_title_seed_mix_similarity", "supervised_title_document_supported",
    "supervised_title_track_supported", "supervised_title_training_head",
)


def lookup(keys, ids):
    rows = np.searchsorted(keys, ids)
    present = rows < len(keys)
    present[present] = keys[rows[present]] == ids[present]
    return rows, present


@dataclass(frozen=True)
class CompactVectors:
    ids: np.ndarray
    vectors: np.ndarray
    supported: np.ndarray

    def lookup(self, ids):
        rows, present = lookup(self.ids, ids)
        present[present] = self.supported[rows[present]]
        rows[~present] = -1
        return rows


def required_tracks(catalog_size, splits):
    seen = np.zeros(catalog_size, dtype=bool)
    for queries, arrays in splits:
        offsets = arrays["offsets"]
        for row, query in enumerate(queries):
            if query.scenario not in SCENARIOS:
                continue
            lo, hi = offsets[row:row + 2]
            for ids in (query.seeds, arrays["ids"][lo:hi]):
                if len(ids) and (ids.min() < 0 or ids.max() >= catalog_size):
                    raise ValueError(f"Supervised title needs catalog track IDs for playlist {query.id!r}.")
                seen[ids] = True
    return np.flatnonzero(seen).astype(np.int32)


def load_vectors(dataset, catalog, tracks, width):
    from .data import load_embeddings, paths

    existing = getattr(catalog, "collaborative", None)
    if existing is not None:
        if existing.vectors.shape[1] != width:
            raise ValueError("The supervised title model uses a different collaborative embedding width.")
        return CompactVectors(tracks, existing.vectors[tracks], existing.magnitude[tracks] > 0)
    if len(tracks):
        index = {catalog.ids[track]: row for row, track in enumerate(tracks)}
        encoded = load_embeddings(paths(dataset, "tracks"), "collaborative_embedding", index)
        if encoded is not None:
            if encoded.vectors.shape != (len(tracks), width):
                raise ValueError("The supervised title model uses a different collaborative embedding width.")
            return CompactVectors(tracks, encoded.vectors, encoded.magnitude > 0)
    return CompactVectors(tracks, np.zeros((len(tracks), width), np.float32), np.zeros(len(tracks), dtype=bool))


def model_parts(checkpoint):
    encoder, head, title_weight = load_encoder(checkpoint)
    if (head.ndim != 1 or head.dtype.kind not in "iu" or np.any(head < 0) or np.any(head[1:] <= head[:-1])
            or not len(head) or not 0 < title_weight <= 1):
        raise ValueError("The supervised title checkpoint has invalid candidate IDs or seed mix.")
    return encoder, head, title_weight


class SupervisedTitleFeatures:
    names = FEATURE_NAMES

    def __init__(self, encoder, bank, trained_head, title_weight, queries):
        self.bank = bank
        self.trained_head = trained_head
        selected = [row for row, query in enumerate(queries) if query.scenario in SCENARIOS]
        visible = [queries[row] for row in selected]
        self.index = np.full(len(queries), -1, dtype=np.int32)
        self.index[selected] = np.arange(len(selected), dtype=np.int32)
        self.title_profiles = encoder.profiles([query.title for query in visible])
        self.mixed_profiles = (self.title_profiles if title_weight == 1 else
                               mixed_profiles(encoder, bank, visible, title_weight))

    @classmethod
    def for_test(cls, checkpoint, dataset, catalog, queries, arrays):
        """Prepare the same columns for the cached official scoring entry point."""
        encoder, head, title_weight = model_parts(checkpoint)
        if head[-1] >= len(catalog.ids):
            raise ValueError("The supervised title model was trained against a different track catalog.")
        tracks = required_tracks(len(catalog.ids), ((queries, arrays),))
        bank = load_vectors(dataset, catalog, tracks, encoder.weights.shape[1])
        return cls(encoder, bank, head, title_weight, queries)

    def rows(self, row, ids):
        columns = np.zeros((len(ids), len(self.names)), dtype=np.float32)
        profile_row = self.index[row]
        if profile_row < 0:
            return columns
        title = self.title_profiles[profile_row]
        mixed = self.mixed_profiles[profile_row]
        track_rows = self.bank.lookup(ids)
        present = track_rows >= 0
        tracks = self.bank.vectors[track_rows[present]]
        columns[present, 0] = np.einsum("ij,j->i", tracks, title)
        columns[present, 1] = np.einsum("ij,j->i", tracks, mixed)
        columns[:, 2] = bool(title.any())
        columns[:, 3] = present
        columns[:, 4] = lookup(self.trained_head, ids)[1]
        return columns

    def features(self, row, query, ids, values):
        return np.column_stack((values, self.rows(row, ids)))


def write_features(path, split, arrays, queries, scorer, catalog_size):
    source = arrays["features"]
    width = source.shape[1]
    offsets = arrays["offsets"]
    output = np.lib.format.open_memmap(path, mode="w+", dtype=source.dtype,
                                       shape=(len(source), width + len(FEATURE_NAMES)))
    try:
        for row, query in enumerate(queries):
            lo, hi = offsets[row:row + 2]
            ids = arrays["ids"][lo:hi]
            if ids.min() < 0 or ids.max() >= catalog_size or len(np.unique(ids)) != len(ids):
                raise ValueError(f"{split} has duplicate or out-of-catalog IDs for playlist {query.id!r}.")
            if np.isin(ids, query.seeds).any() or not np.array_equal(np.isin(ids, query.target), arrays["labels"][lo:hi]):
                raise ValueError(f"{split} does not reproduce the exact mask for playlist {query.id!r}.")
            output[lo:hi, :width] = source[lo:hi]
            output[lo:hi, width:] = scorer.rows(row, ids)
            if (row + 1) % 2048 == 0 or row + 1 == len(queries):
                print(f"Supervised title {split}: {row + 1:,}/{len(queries):,} playlists", flush=True)
        output.flush()
    finally:
        del output


def title_development_rows(queries, count, seed):
    """Reproduce the trainer's optional development overlap from its CLI settings."""
    rng = np.random.default_rng(seed + 1)
    selected = []
    for scenario in SCENARIOS:
        eligible = np.asarray([row for row, query in enumerate(queries) if query.scenario == scenario], dtype=np.intp)
        draw = rng.choice(len(eligible), min(len(eligible), count), replace=False)
        selected.extend(eligible[draw].tolist())
    return sorted(selected)


def run(args):
    from .augment_hard import FIELDS, link_or_copy, load_split
    from .augment_track_text import rebuild_queries

    if args.output.exists():
        raise FileExistsError(f"Use a new cache destination: {args.output}")
    metadata = json.loads((args.source / "meta.json").read_text(encoding="utf-8"))
    if (metadata.get("extra_rank_playlists"), metadata.get("original_training_groups")) != (16000, 0):
        raise ValueError("The supervised title model requires C's 16,000 appended-only ranking groups.")
    names = metadata["feature_names"]
    if set(names).intersection(FEATURE_NAMES):
        raise ValueError("The source already contains supervised title features.")
    encoder, head, weight = model_parts(args.checkpoint)
    catalog, queries = rebuild_queries(args, metadata)
    catalog_size = len(catalog.ids)
    if head[-1] >= catalog_size:
        raise ValueError("The supervised title model was trained against a different track catalog.")
    splits = {name: load_split(args.source, name, group, len(names)) for name, group in queries.items()}
    tracks = required_tracks(catalog_size, ((queries[name], arrays) for name, arrays in splits.items()))
    bank = load_vectors(args.dataset, catalog, tracks, encoder.weights.shape[1])
    del catalog
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=f".{args.output.name}-") as temporary:
        stage = Path(temporary) / "cache"
        stage.mkdir()
        for split, arrays in splits.items():
            scorer = SupervisedTitleFeatures(encoder, bank, head, weight, queries[split])
            write_features(stage / f"{split}_features.npy", split, arrays, queries[split], scorer, catalog_size)
            for field in FIELDS[1:]:
                filename = f"{split}_{field}.npy"
                link_or_copy(args.source / filename, stage / filename)
        with args.checkpoint.open("rb") as source:
            digest = file_digest(source, "sha256").hexdigest()
        metadata["feature_names"] = [*names, *FEATURE_NAMES]
        metadata["supervised_title"] = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": digest,
                                        "seed_mix_title_weight": weight, "scenarios": SCENARIOS}
        if args.title_development is not None:
            metadata["supervised_title"]["development_groups"] = title_development_rows(
                queries["train"], args.title_development, args.title_seed)
            metadata["supervised_title"]["development_settings"] = {
                "seed": args.title_seed, "playlists_per_scenario": args.title_development,
            }
        (stage / "meta.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        stage.rename(args.output)
    print(f"Supervised title features saved to {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--source", type=Path, default=Path("artifacts/highscore-large-joint-pairs/cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore-large-joint-pairs-title/cache"))
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/supervised-title-expanded/title_encoder.npz"))
    parser.add_argument("--reference-checkpoint", type=Path, default=Path("artifacts/fm-transformer/fm_transformer.pt"))
    parser.add_argument("--transformer-checkpoint", type=Path, default=Path("artifacts/ensemble/transformer/fm_transformer.pt"))
    parser.add_argument("--title-development", type=int, help="Trainer's development count per scenario, if known")
    parser.add_argument("--title-seed", type=int, default=2048, help="Trainer's random seed")
    args = parser.parse_args()
    if (args.title_development is not None and args.title_development < 1) or args.title_seed < 0:
        parser.error("Use a positive development count and nonnegative trainer seed.")
    run(args)


if __name__ == "__main__":
    main()
