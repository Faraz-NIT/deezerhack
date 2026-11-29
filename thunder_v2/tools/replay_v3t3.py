"""Replay the archived v3t3 XGBoost submission from local Thunder artifacts."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


TAG = "v3"
EXTRAS = ("cooc", "nn", "ver", "seqsc", "xenc", "xenc2", "prf", "nn2", "nn2s", "dnn", "dhy")
MODEL_NAME = TAG + "+" + "+".join(EXTRAS) + "_t3_r3.json"
QUERY_COUNT, CANDIDATE_COUNT, FEATURE_COUNT = 7000, 600, 149
RANKER_HEAD, OUTPUT_TRACKS = 300, 50


def load_features(feat):
    files = [(feat / f"{TAG}_test_X.npy", feat / f"{TAG}_features.json")]
    files.extend((feat / f"{TAG}_test_{name}.npy", feat / f"{TAG}_{name}_features.json") for name in EXTRAS)
    blocks, names = [], []
    for array_path, schema_path in files:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        if not isinstance(schema, list) or not schema or any(not isinstance(name, str) for name in schema):
            raise ValueError(f"Invalid feature schema in {schema_path}.")
        block = np.load(array_path, mmap_mode="r", allow_pickle=False)
        if block.shape != (QUERY_COUNT, CANDIDATE_COUNT, len(schema)) or block.dtype.kind != "f":
            raise ValueError(f"Unexpected feature shape or type in {array_path}: {block.shape}, {block.dtype}.")
        names.extend(schema)
        blocks.append(block)
    if len(names) != FEATURE_COUNT or len(set(names)) != FEATURE_COUNT or "xenc2_z" not in names:
        raise ValueError("The inspected feature blocks do not match v3t3's 149-column schema.")
    return blocks, names


def load_candidate_ids(feat):
    ids = np.load(feat / f"{TAG}_test_cand.npy", mmap_mode="r", allow_pickle=False)
    if ids.shape != (QUERY_COUNT, CANDIDATE_COUNT) or ids.dtype.kind != "i":
        raise ValueError("Unexpected candidate ID shape or type in the v3 test shortlist.")
    return ids


def load_seed_arrays(proc, catalog_size):
    offsets = np.load(proc / "test_indptr.npy", mmap_mode="r", allow_pickle=False)
    ids = np.load(proc / "test_indices.npy", mmap_mode="r", allow_pickle=False)
    if (offsets.shape != (QUERY_COUNT + 1,) or offsets.dtype.kind not in "iu" or offsets[0] != 0
            or np.any(offsets[1:] < offsets[:-1]) or offsets[-1] != len(ids)
            or ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= catalog_size)):
        raise ValueError("Unexpected visible-seed arrays for the v3 test playlists.")
    return offsets, ids


def prediction_range(booster, features):
    if booster.feature_names != features or booster.num_features() != len(features):
        raise ValueError("The booster feature names and order differ from the v3t3 input schema.")
    best = booster.attr("best_iteration")
    if best is None or not best.isdigit() or int(best) >= booster.num_boosted_rounds():
        raise ValueError("The saved booster does not contain a valid best_iteration attribute.")
    return 0, int(best) + 1


def load_tie_order(path):
    with np.load(path, allow_pickle=False) as archive:
        if not {"test_selection", "test_order"}.issubset(archive.files):
            raise ValueError("The archived tie order must contain test_selection and test_order.")
        selection, order = archive["test_selection"], archive["test_order"]
    shape = (QUERY_COUNT, RANKER_HEAD)
    if (selection.shape != shape or selection.dtype.kind not in "iu" or np.any(selection < 0)
            or np.any(selection >= CANDIDATE_COUNT) or np.any(np.diff(np.sort(selection, axis=1), axis=1) == 0)):
        raise ValueError("The archived top-300 selection has invalid or duplicate candidate indices.")
    if (order.shape != shape or order.dtype.kind not in "iu"
            or np.any(np.sort(order, axis=1) != np.arange(RANKER_HEAD))):
        raise ValueError("The archived test order is not a per-playlist permutation of the top 300.")
    precedence = np.argsort(order, axis=1).astype(np.int16)
    return selection, precedence


def candidate_matrix(blocks, start, stop, features, prefilter_column, archived_selection=None):
    """Match rank3.py's FP32 assembly, missing-value handling and default argsort ties."""
    count = stop - start
    combined = np.empty((count * CANDIDATE_COUNT, len(features)), dtype=np.float32)
    offset = 0
    for block in blocks:
        width = block.shape[2]
        combined[:, offset:offset + width] = np.asarray(block[start:stop]).reshape(-1, width)
        offset += width
    combined[np.isinf(combined)] = np.nan
    filter_values = np.nan_to_num(combined[:, prefilter_column].reshape(count, CANDIDATE_COUNT), nan=-1e9)
    if archived_selection is None:
        chosen = np.argsort(-filter_values, axis=1)[:, :RANKER_HEAD]
    else:
        chosen = archived_selection[start:stop]
        selected = np.take_along_axis(-filter_values, chosen, axis=1)
        expected = np.sort(-filter_values, axis=1)[:, :RANKER_HEAD]
        disagreements = np.flatnonzero(np.any(selected != expected, axis=1))
        if len(disagreements):
            raise ValueError(f"Archived selection does not reproduce the top xenc2_z scores for "
                             f"playlist row {start + disagreements[0]}.")
    rows = (chosen + np.arange(count)[:, None] * CANDIDATE_COUNT).ravel()
    return combined[rows], chosen


def predict_candidates(xgb, booster, blocks, candidates, names, rounds, batch_queries, threads, tie_order=None):
    out = np.empty((len(candidates), OUTPUT_TRACKS), dtype=candidates.dtype)
    prefilter_column = names.index("xenc2_z")
    selection, precedence = tie_order if tie_order is not None else (None, None)
    for start in range(0, len(candidates), batch_queries):
        stop = min(start + batch_queries, len(candidates))
        matrix, chosen = candidate_matrix(blocks, start, stop, names, prefilter_column, selection)
        shortlisted = np.take_along_axis(candidates[start:stop], chosen, axis=1)
        values = booster.predict(xgb.DMatrix(matrix, feature_names=names, nthread=threads),
                                 iteration_range=rounds).reshape(-1, RANKER_HEAD).copy()
        if values.shape != shortlisted.shape or not np.isfinite(values).all():
            raise ValueError(f"The booster returned invalid scores for playlist rows {start}–{stop - 1}.")
        values[shortlisted < 0] = -1e9
        if precedence is None:
            order = np.argsort(-values, axis=1)[:, :OUTPUT_TRACKS]
        else:
            order = np.lexsort((precedence[start:stop], -values), axis=1)[:, :OUTPUT_TRACKS]
        out[start:stop] = np.take_along_axis(shortlisted, order, axis=1)
    return out


def complete_predictions(tracks, seeds, catalog_size, item_stats):
    offsets, seed_ids = seeds
    incomplete = np.flatnonzero((tracks < 0).any(axis=1))
    if len(incomplete):
        with np.load(item_stats, allow_pickle=False) as stats:
            counts = stats["cnt"]
        if counts.shape != (catalog_size,):
            raise ValueError("The popularity counts do not match the track catalog.")
        popular = np.argsort(-counts)[:400]
        for row in incomplete:
            have = tracks[row][tracks[row] >= 0]
            visible = seed_ids[offsets[row]:offsets[row + 1]]
            extra = popular[~np.isin(popular, have) & ~np.isin(popular, visible)][:OUTPUT_TRACKS - len(have)]
            if len(have) + len(extra) != OUTPUT_TRACKS:
                raise ValueError(f"The archived popularity fallback cannot fill playlist row {row}.")
            tracks[row] = np.concatenate((have, extra))
    if np.any(tracks < 0) or np.any(tracks >= catalog_size):
        raise ValueError("The predictions contain track indices outside the catalog.")
    for row, selected in enumerate(tracks):
        visible = seed_ids[offsets[row]:offsets[row + 1]]
        if len(np.unique(selected)) != OUTPUT_TRACKS or np.isin(selected, visible).any():
            raise ValueError(f"The predictions contain duplicate tracks or visible seeds for playlist row {row}.")
    return len(incomplete)


def read_song_ids(catalog, requested):
    """Read only the selected string IDs into Python while preserving Parquet row order."""
    result = []
    offset, start = 0, 0
    for batch in catalog.iter_batches(batch_size=65536, columns=["song_id"]):
        stop = np.searchsorted(requested, offset + len(batch))
        if stop > start:
            positions = pa.array((requested[start:stop] - offset).astype(np.int64))
            result.extend(batch.column(0).take(positions).to_pylist())
        if stop == len(requested):
            break
        offset += len(batch)
        start = stop
    if len(result) != len(requested):
        raise ValueError("Unable to map all track indices to song IDs.")
    return result


def valid_id(value):
    return isinstance(value, str) and bool(value) and not any(char in value for char in ",\r\n")


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_csv(output, playlist_ids, song_ids, rows, expected_hashes):
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = None
    try:
        with NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.", suffix=".tmp",
                                mode="w", encoding="utf-8", newline="\n", delete=False) as stream:
            stage = Path(stream.name)
            stream.write("playlist_id,rank,track_id\n")
            for playlist, selections in zip(playlist_ids, rows, strict=True):
                selected = [song_ids[index] for index in selections]
                if len(set(selected)) != OUTPUT_TRACKS:
                    raise ValueError(f"The song catalog maps multiple predicted indices to the same ID for {playlist}.")
                stream.writelines(f"{playlist},{rank},{song}\n" for rank, song in enumerate(selected, 1))
            stream.flush()
            os.fsync(stream.fileno())
        actual = checksum(stage)
        for description, expected in expected_hashes:
            if expected != actual:
                raise ValueError(f"SHA-256 mismatch for {description}. Expected {expected}, got {actual}.")
        os.replace(stage, output)
        return actual
    finally:
        if stage is not None:
            stage.unlink(missing_ok=True)


def replay(root, output, model, batch_queries, threads, verify_against=None, expected_sha256=None, tie_order=None):
    import xgboost as xgb

    feat, proc = root / "feat", root / "proc"
    checks = []
    if verify_against is not None:
        if verify_against.resolve() == output.resolve():
            raise ValueError("Use a different output path from the archived reference CSV.")
        checks.append((str(verify_against), checksum(verify_against)))
    if expected_sha256 is not None:
        checks.append(("--expected-sha256", expected_sha256.lower()))
    default_tie_order = root / "replay" / "v3t3_order.npz"
    tie_path = tie_order
    if tie_path is None and default_tie_order.is_file():
        tie_path = default_tie_order
    archived_order = load_tie_order(tie_path) if tie_path is not None else None

    catalog = pq.ParquetFile(proc / "track_ids.parquet")
    playlist_ids = pq.read_table(proc / "test_meta.parquet", columns=["playlist_id"])["playlist_id"].to_pylist()
    catalog_size = catalog.metadata.num_rows
    if len(playlist_ids) != QUERY_COUNT or not all(map(valid_id, playlist_ids)) or len(set(playlist_ids)) != QUERY_COUNT:
        raise ValueError(f"The test metadata must contain {QUERY_COUNT} distinct playlist IDs.")
    seeds = load_seed_arrays(proc, catalog_size)
    candidates = load_candidate_ids(feat)
    if np.any(candidates >= catalog_size):
        raise ValueError("The v3 candidate file contains track indices outside the catalog.")
    blocks, names = load_features(feat)
    booster = xgb.Booster(model_file=str(model), params={"device": "cpu", "nthread": threads})
    booster.set_param({"device": "cpu", "nthread": threads})
    rounds = prediction_range(booster, names)
    tracks = predict_candidates(xgb, booster, blocks, candidates, names, rounds, batch_queries, threads, archived_order)
    filled = complete_predictions(tracks, seeds, catalog_size, feat / "item_stats.npz")
    unique, positions = np.unique(tracks, return_inverse=True)
    song_ids = read_song_ids(catalog, unique)
    if not all(map(valid_id, song_ids)):
        raise ValueError("The selected track catalog entries contain invalid song IDs.")
    digest = write_csv(output, playlist_ids, song_ids, positions.reshape(tracks.shape), checks)
    print(f"{output} | {len(playlist_ids):,} playlists, {tracks.size:,} predictions, {filled:,} popularity fills, "
          f"{rounds[1]} boosting rounds | SHA-256 {digest}", flush=True)
    if tie_path is not None:
        print(f"Used archived tie order {tie_path}", flush=True)
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "dz",
                        help="Thunder artifact tree containing feat/ and proc/")
    parser.add_argument("--booster", type=Path, help="Saved XGBoost booster (default: v3t3 model in feat/)")
    parser.add_argument("--output", type=Path, help="CSV destination (default: sub/v3t3_replay.csv under --root)")
    parser.add_argument("--verify-against", type=Path, help="Require a byte-for-byte match to an archived CSV")
    parser.add_argument("--expected-sha256", help="Require this SHA-256 digest before publishing the CSV")
    parser.add_argument("--tie-order", type=Path,
                        help="Archived tie order (by default discovered at replay/v3t3_order.npz under --root)")
    parser.add_argument("--batch-queries", type=int, default=256)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.batch_queries < 1 or args.threads < 1:
        parser.error("Use positive inference batch and thread counts.")
    if args.expected_sha256 is not None and (len(args.expected_sha256) != 64
            or any(char not in "0123456789abcdefABCDEF" for char in args.expected_sha256)):
        parser.error("The expected SHA-256 digest must contain 64 hexadecimal characters.")
    try:
        replay(args.root, args.output or args.root / "sub" / "v3t3_replay.csv",
               args.booster or args.root / "feat" / MODEL_NAME, args.batch_queries, args.threads,
               args.verify_against, args.expected_sha256, args.tie_order)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"Replay failed: {error}\n")


if __name__ == "__main__":
    main()
