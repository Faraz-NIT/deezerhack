"""Validate a submission against the original Deezer test and track Parquet shards."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path

import pyarrow.parquet as pq


def verify(submission, dataset, *, expected_sha=None):
    test = dataset / "playlists/test-input/playlists_test_input-000000000000.parquet"
    rows = pq.read_table(test, columns=["playlist_id", "tracks"]).to_pylist()
    seeds = {row["playlist_id"]:set(row["tracks"] or ()) for row in rows}
    if len(rows) != 7000 or len(seeds) != len(rows):
        raise ValueError("The official test shard must contain 7,000 unique playlists.")
    wanted, finished = set(), set()
    current, count = None, 0
    with submission.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader) != ["playlist_id","rank","track_id"]:
            raise ValueError("Invalid CSV header")
        for playlist, text_rank, track in reader:
            rank = 1 + count % 50
            if rank == 1:
                if playlist not in seeds or playlist in finished:
                    raise ValueError(f"Unknown or repeated playlist at prediction row {count+1}")
                current, group = playlist, set()
            if playlist != current or text_rank != str(rank) or not track or track in group or track in seeds[playlist]:
                raise ValueError(f"Invalid playlist, rank, repeated track or visible seed at prediction row {count+1}")
            group.add(track)
            wanted.add(track)
            if rank == 50:
                finished.add(playlist)
            count += 1
    if count != 350000 or finished != set(seeds):
        raise ValueError("Expected exactly 50 predictions for each of the 7,000 test playlists")
    unique = len(wanted)
    shards = sorted((dataset / "tracks").glob("tracks_metadata-*.parquet"))
    if not shards:
        raise FileNotFoundError("Cannot verify membership without the original track metadata")
    metadata_rows = 0
    for path in shards:
        shard = pq.ParquetFile(path)
        metadata_rows += shard.metadata.num_rows
        if wanted:
            for batch in shard.iter_batches(columns=["song_id"], batch_size=65536):
                wanted.difference_update(batch.column(0).to_pylist())
    if wanted:
        raise ValueError(f"{len(wanted):,} recommended song IDs are absent from the original track metadata")
    with submission.open("rb") as stream:
        sha = file_digest(stream,"sha256").hexdigest()
    if expected_sha and sha != expected_sha:
        raise ValueError("Verified file differs from the scoring run's digest")
    return {"sha256":sha,"predictions":count,"playlists":len(finished),"unique_tracks":unique,
            "track_metadata_rows":metadata_rows,"track_metadata_shards":len(shards),
            "out_of_metadata_tracks":0,"duplicate_tracks_within_playlist":0,"visible_seed_predictions":0}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("submission",type=Path)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--expected-sha")
    p.add_argument("--out",type=Path)
    args = p.parse_args()
    result = json.dumps(verify(args.submission,args.dataset,expected_sha=args.expected_sha),indent=2)
    if args.out:
        args.out.write_text(result+"\n")
    print(result)
