"""Append lexical metadata and lyric similarities to a fixed shortlist."""

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
from scipy.sparse import csr_matrix
from sklearn.feature_extraction import FeatureHasher
from sklearn.utils.sparsefuncs_fast import inplace_csr_row_normalize_l2

from .augment_audio import checkpoint_support, collaborative_support
from .augment_hard import FIELDS, link_or_copy, load_split, unique_candidates
from .data import batches, canonical_title, load_catalog, load_training, normalized_title, paths
from .highscore import additional_training
from .title_ensemble import FILLER, multilingual_title


TEXT_FIELDS = ("song_title", "artist_name", "album_title", "lyrics_extract")
FEATURE_NAMES = (
    "lexical_title_song", "lexical_title_artist", "lexical_title_album", "lexical_title_lyrics",
    "lexical_seed_lyrics_mean", "lexical_seed_lyrics_max", "lexical_lyrics_track_coverage",
    "lexical_lyrics_seed_coverage", "lexical_metadata_track_coverage",
)
WIDTH = 65_536
LYRIC_STOP = FILLER | frozenset(
    "i me you your it is are was were am to in on at with that this be we they he she as but "
    "que un une dans en les mon ma mes se te ne pas tu je suis avec como que por con soy yo".split()
)


def short_terms(text, playlist_title=False):
    value = normalized_title(text[:150]) if text else ""
    if playlist_title:
        value = canonical_title(value)
    words = [word for word in value.split()[:14] if len(word) > 1]
    terms = {f"w:{word}": 2.0 for word in words}
    if playlist_title:
        for word in multilingual_title(value).split()[:14]:
            if len(word) > 1:
                terms.setdefault(f"w:{word}", 1.25)
    terms.update({f"b:{a} {b}": 2.2 for a, b in list(zip(words, words[1:]))[:8]})
    wrapped = f"^{value}$"
    count = max(0, len(wrapped) - 2)
    positions = range(count) if count <= 23 else (index * count // 23 for index in range(23))
    terms.update({f"c:{wrapped[i:i + 3]}": 0.55 for i in positions})
    return terms


def lyric_terms(text):
    value = normalized_title(text[:640]) if text else ""
    words = [word for word in value.split() if len(word) >= 2 and word not in LYRIC_STOP][:60]
    terms = {f"w:{word}": 1 + np.log(count) for word, count in Counter(words).items()}
    terms.update({f"b:{a} {b}": 0.9 for a, b in list(zip(words, words[1:]))[:16]})
    return terms


def weighted(matrix, idf):
    for start in range(0, matrix.nnz, 1_048_576):
        stop = min(matrix.nnz, start + 1_048_576)
        matrix.data[start:stop] *= idf[matrix.indices[start:stop]]
    inplace_csr_row_normalize_l2(matrix)
    return matrix


class SketchWriter:
    def __init__(self, folder, name, rows, stack):
        self.index_path = folder / f"{name}.indices"
        self.value_path = folder / f"{name}.values"
        self.indices = stack.enter_context(self.index_path.open("wb"))
        self.values = stack.enter_context(self.value_path.open("wb"))
        self.row = self.count = 0
        self.offsets = np.zeros(rows + 1, dtype=np.int32)
        self.document_frequency = np.zeros(WIDTH, dtype=np.int64)

    def write(self, matrix):
        matrix.eliminate_zeros()
        self.document_frequency += np.bincount(matrix.indices, minlength=WIDTH)
        self.offsets[self.row + 1:self.row + matrix.shape[0] + 1] = self.count + matrix.indptr[1:]
        self.row += matrix.shape[0]
        self.count += matrix.nnz
        matrix.indices.astype(np.int32, copy=False).tofile(self.indices)
        matrix.data.tofile(self.values)

    def finish(self, idf=None):
        shape = self.row, WIDTH
        if idf is None:
            documents = np.count_nonzero(np.diff(self.offsets))
            idf = np.clip(np.log((documents + 1) / (self.document_frequency + 1)) + 1, 1, 7).astype(np.float32)
        if np.shape(idf) != (WIDTH,) or not np.isfinite(idf).all() or np.min(idf) <= 0:
            raise ValueError("Track text IDF does not match the sketch dimensions.")
        if self.count == 0:
            return csr_matrix(shape, dtype=np.float32), idf
        indices = np.memmap(self.index_path, mode="r", dtype=np.int32, shape=self.count)
        values = np.memmap(self.value_path, mode="r+", dtype=np.float32, shape=self.count)
        matrix = csr_matrix((values, indices, self.offsets), shape=shape, copy=False)
        return weighted(matrix, idf), idf


class TrackText:
    feature_names = FEATURE_NAMES

    def __init__(self, dataset, catalog, track_ids, scratch, idfs=None):
        self.lookup = np.full(len(catalog.ids), -1, dtype=np.int32)
        track_ids = np.unique(track_ids)
        index = {catalog.ids[track]: row for row, track in enumerate(track_ids)}
        self.lookup[track_ids] = np.arange(len(track_ids), dtype=np.int32)
        self.hasher = FeatureHasher(n_features=WIDTH, input_type="dict", dtype=np.float32)
        self.matrices = {}
        self.idf = {}
        try:
            with ExitStack() as stack:
                writers = {name: SketchWriter(scratch, name, len(track_ids), stack) for name in TEXT_FIELDS}
                cursor = 0
                for batch in batches(paths(dataset, "tracks"), ("song_id", *TEXT_FIELDS), size=16384):
                    rows = np.fromiter((index.get(song, -1) for song in batch["song_id"].to_pylist()),
                                       dtype=np.int32, count=len(batch))
                    keep = np.flatnonzero(rows >= 0)
                    if not len(keep):
                        continue
                    if not np.array_equal(rows[keep], np.arange(cursor, cursor + len(keep))):
                        raise ValueError("Track text shards do not follow the original catalog ordering.")
                    cursor += len(keep)
                    take = pa.array(keep)
                    for name, writer in writers.items():
                        if name in batch.schema.names:
                            values = batch[name].take(take).to_pylist()
                            tokenize = lyric_terms if name == "lyrics_extract" else short_terms
                            matrix = self.hasher.transform(map(tokenize, values))
                        else:
                            matrix = csr_matrix((len(keep), WIDTH), dtype=np.float32)
                        writer.write(matrix)
                if cursor != len(track_ids):
                    raise ValueError("Track text shards did not contain all selected catalog IDs.")
            for name, writer in writers.items():
                self.matrices[name], self.idf[name] = writer.finish(None if idfs is None else idfs[name])
        except BaseException:
            self.matrices.clear()
            raise
        self.present = {name: np.diff(matrix.indptr) > 0 for name, matrix in self.matrices.items()}
        if not any(value.any() for value in self.present.values()):
            raise ValueError("No selected tracks have usable lexical metadata or lyric excerpts.")
        coverage = ", ".join(f"{name} {int(mask.sum()):,}" for name, mask in self.present.items())
        print(f"Track text sketches for {len(track_ids):,} IDs: {coverage}", flush=True)

    def prepare(self, queries):
        names = dict.fromkeys(query.title for query in queries if query.title)
        index = {title: row for row, title in enumerate(names)}
        if not names:
            return index, {}
        for_short = self.hasher.transform(short_terms(name, playlist_title=True) for name in names)
        for_lyrics = self.hasher.transform(lyric_terms(canonical_title(name)) for name in names)
        matrices = {name: weighted((for_lyrics if name == "lyrics_extract" else for_short).copy(), self.idf[name])
                    for name in TEXT_FIELDS}
        return index, matrices

    def features(self, query, ids, prepared):
        result = np.zeros((len(ids), len(FEATURE_NAMES)), dtype=np.float32)
        rows = self.lookup[ids]
        valid = rows >= 0
        if not valid.any():
            return result
        rows = rows[valid]
        names, title_vectors = prepared
        title_row = names.get(query.title)
        if title_row is not None:
            for col, name in enumerate(TEXT_FIELDS):
                pair = self.matrices[name][rows] @ title_vectors[name][title_row].T
                result[valid, col] = pair.toarray().ravel()
        lyric_name = "lyrics_extract"
        valid_lyrics = self.present[lyric_name]
        result[valid, 6] = valid_lyrics[rows]
        result[valid, 8] = np.logical_or.reduce([self.present[name][rows] for name in TEXT_FIELDS[:3]])
        seeds = self.lookup[query.seeds]
        seeds = seeds[seeds >= 0]
        seeds = seeds[valid_lyrics[seeds]]
        if len(seeds):
            excerpt = self.matrices[lyric_name]
            pair = (excerpt[rows] @ excerpt[seeds].T).toarray()
            result[valid, 4] = pair.mean(axis=1)
            result[valid, 5] = pair.max(axis=1)
            result[:, 7] = len(seeds) / max(query.seed_count, len(query.seeds))
        return result


def rebuild_queries(args, metadata):
    catalog = load_catalog(args.dataset, audio=False, collaborative_embeddings=False)
    matrix, titles, training, validation, _ = load_training(args.dataset, catalog, 5000, 1000, 2026, ordered=True)
    original_groups = int(metadata.get("original_training_groups", 5000))
    if len(training) != 5000 or len(validation) != 1000 or original_groups not in (0, 5000):
        raise ValueError("The original ranking and validation masks could not be reproduced.")
    extension = int(metadata.get("extra_rank_playlists", 0))
    if extension < 0 or not (original_groups + extension):
        raise ValueError("The cache needs a recognized ranking-training split.")
    if not original_groups:
        training = []
    if extension:
        support = collaborative_support(args.dataset, catalog)
        original, original_report = checkpoint_support(args.reference_checkpoint, catalog, support)
        expanded, expanded_report = checkpoint_support(args.transformer_checkpoint, catalog, support)
        extend = additional_training(extension)
        _, _, more = extend(matrix, titles, original, original_report, expanded, expanded_report)
        if len(more) != extension:
            raise ValueError("The extra rank-training masks could not be reproduced.")
        training.extend(more)
    return catalog, {"validation": validation, "train": training}


def write_features(path, split, arrays, queries, encoder):
    features = arrays["features"]
    width = features.shape[1]
    offsets = arrays["offsets"]
    prepared = encoder.prepare(queries)
    output = np.lib.format.open_memmap(path, mode="w+", dtype=features.dtype,
                                       shape=(len(features), width + len(FEATURE_NAMES)))
    try:
        for row, query in enumerate(queries):
            lo, hi = offsets[row:row + 2]
            ids = arrays["ids"][lo:hi]
            if np.isin(ids, query.seeds, kind="sort").any():
                raise ValueError(f"{split} cache group {row} contains a visible track.")
            if not np.array_equal(np.isin(ids, query.target, kind="sort"), arrays["labels"][lo:hi]):
                raise ValueError(f"{split} labels for group {row} differ from its reconstructed hidden tracks.")
            output[lo:hi, :width] = features[lo:hi]
            output[lo:hi, width:] = encoder.features(query, ids, prepared)
            if (row + 1) % 2048 == 0 or row + 1 == len(queries):
                print(f"Track text {split}: {row + 1:,}/{len(queries):,} playlists", flush=True)
        output.flush()
    finally:
        del output


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Use a new cache destination: {args.output}")
    metadata = json.loads((args.source / "meta.json").read_text(encoding="utf-8"))
    names = metadata["feature_names"]
    if set(names).intersection(FEATURE_NAMES):
        raise ValueError("The source cache already contains track text features.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    catalog, queries = rebuild_queries(args, metadata)
    splits = {split: load_split(args.source, split, group, len(names)) for split, group in queries.items()}
    candidates = unique_candidates(splits, len(catalog.ids))
    seeds = np.concatenate([query.seeds for group in queries.values() for query in group])

    with TemporaryDirectory(dir=args.output.parent, prefix=f".{args.output.name}-") as temporary:
        stage = Path(temporary) / "cache"
        scratch = Path(temporary) / "sketches"
        stage.mkdir()
        scratch.mkdir()
        encoder = TrackText(args.dataset, catalog, np.union1d(candidates, seeds), scratch)
        del catalog
        try:
            for split, arrays in splits.items():
                write_features(stage / f"{split}_features.npy", split, arrays, queries[split], encoder)
                for name in FIELDS[1:]:
                    filename = f"{split}_{name}.npy"
                    link_or_copy(args.source / filename, stage / filename)
            np.savez(stage / "track_text_idf.npz", **encoder.idf)
        finally:
            encoder.matrices.clear()
        names.extend(FEATURE_NAMES)
        metadata["track_text_idf"] = "track_text_idf.npz"
        (stage / "meta.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        stage.rename(args.output)
    print(f"Track text features saved to {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--source", type=Path, default=Path("artifacts/highscore-large/cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore-large-text/cache"))
    parser.add_argument("--reference-checkpoint", type=Path, default=Path("artifacts/fm-transformer/fm_transformer.pt"))
    parser.add_argument("--transformer-checkpoint", type=Path, default=Path("artifacts/ensemble/transformer/fm_transformer.pt"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
