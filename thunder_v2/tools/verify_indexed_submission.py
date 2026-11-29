"""Check an exported submission against official test indices and its exact model rankings."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def audit(args):
    meta = args.proc / "test_meta.parquet"
    playlist = pq.read_table(meta, columns=["playlist_id"]).column(0).to_pylist()
    offsets = np.load(args.proc / "test_indptr.npy")
    seeds = np.load(args.proc / "test_indices.npy")
    catalog = pq.ParquetFile(args.proc / "track_ids.parquet")
    # prep.py writes all track metadata IDs first, followed by playlist-only IDs.
    eligible = pq.ParquetFile(args.proc / "track_text.parquet").metadata.num_rows
    with np.load(args.ranks, allow_pickle=False) as ranking:
        rows = ranking["rows"]
        lists = ranking[args.key]
    if (len(set(playlist)) != len(playlist) or len(playlist) != 7000 or
            not np.array_equal(rows, np.arange(len(playlist))) or lists.shape != (len(playlist), 50)):
        raise ValueError("The CSV and rank file require all 7,000 official playlists in input order.")
    if lists.dtype.kind not in "iu" or lists.min() < 0 or lists.max() >= eligible:
        raise ValueError("The rank file contains tracks outside the supplied metadata.")
    if len(offsets) != len(playlist) + 1 or offsets[0] != 0 or offsets[-1] != len(seeds):
        raise ValueError("Invalid visible-seed indices.")
    lookup = {}
    indices = np.unique(lists)
    lower = 0
    for batch in catalog.iter_batches(batch_size=65536, columns=["song_id"]):
        upper = lower + len(batch)
        selected = indices[np.searchsorted(indices, lower):np.searchsorted(indices, upper)]
        if len(selected):
            ids = batch.column(0).take(selected - lower).to_pylist()
            lookup.update(zip(selected.tolist(), ids, strict=True))
        lower = upper
    if len(lookup) != len(indices) or len(set(lookup.values())) != len(indices) or not all(lookup.values()):
        raise ValueError("Indexed song IDs must resolve to distinct, nonempty metadata IDs.")
    with args.csv.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f, strict=True)
        if next(reader, None) != ["playlist_id", "rank", "track_id"]:
            raise ValueError("Unexpected CSV header.")
        for i, row in enumerate(lists):
            if len(np.unique(row)) != 50 or np.intersect1d(row, seeds[offsets[i]:offsets[i + 1]]).size:
                raise ValueError(f"Repeated song or visible seed on test row {i}.")
            for rank, track in enumerate(row, 1):
                if next(reader, None) != [playlist[i], str(rank), lookup[track]]:
                    raise ValueError(f"CSV differs from the recorded ranks for row {i}, rank {rank}.")
        if next(reader, None) is not None:
            raise ValueError("CSV has extra rows.")
    with args.csv.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if digest != args.sha:
        raise ValueError("Unexpected CSV hash.")
    result = dict(sha256=digest, playlists=len(playlist), predictions=lists.size, unique_tracks=len(indices),
                  metadata_rows=eligible, index_rows=lower, duplicate_tracks_within_playlist=0,
                  out_of_metadata_tracks=0, visible_seed_predictions=0, source="Indexed Deezer test and metadata")
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proc", type=Path, required=True)
    parser.add_argument("--ranks", type=Path, required=True)
    parser.add_argument("--key", default="top50")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--out", type=Path, required=True)
    audit(parser.parse_args())
