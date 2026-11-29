"""Check a Phase 21 test replay or score its fused validation ranks by original ID."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv
import pyarrow.parquet as pq

from ensemble_release_ranks import paired_interval, per_playlist
from tail_ceiling import SCENARIOS, score, summarize


ROOT = Path(__file__).resolve().parents[1]
RELEASES = ROOT.parent / "submissions_v2"
K = 50


def read_columns(path, columns):
    if path.suffix.lower() == ".parquet":
        return pq.read_table(path, columns=columns)
    if path.suffix.lower() == ".csv":
        return csv.read_csv(path, convert_options=csv.ConvertOptions(include_columns=columns))
    raise ValueError(f"Expected a CSV or Parquet file at {path}")


def ranked_tracks(path, playlist_ids, *, cohort=False, allow_tail=False):
    table = read_columns(path, ["playlist_id", "track_id", "rank"])
    positions = pc.index_in(pc.cast(table["playlist_id"], pa.string()), value_set=playlist_ids)
    if cohort:
        table = table.filter(pc.is_valid(positions))
        positions = positions.drop_null()
    elif positions.null_count:
        raise ValueError(f"{path} includes a playlist outside the specified split")
    if any(c.null_count for c in table.columns) or not pa.types.is_integer(table["rank"].type):
        raise ValueError(f"{path} needs non-null IDs and integer ranks")
    if not (pa.types.is_string(table["track_id"].type) or pa.types.is_large_string(table["track_id"].type)):
        raise ValueError(f"{path} needs original string track IDs")
    ranks = table["rank"].to_numpy()
    if np.any(ranks < 1) or (not allow_tail and np.any(ranks > K)):
        raise ValueError(f"Invalid one-based rank in {path}")
    head = ranks <= K
    keys = K * positions.to_numpy()[head].astype(np.int64) + ranks[head].astype(np.int64) - 1
    counts = np.bincount(keys, minlength=len(playlist_ids) * K)
    if np.any(counts != 1):
        index = int(np.flatnonzero(counts != 1)[0])
        raise ValueError(f"{path} has {counts[index]} entries at rank {index % K + 1} "
                         f"for {playlist_ids[index // K].as_py()}")
    ordered = pc.take(pc.filter(table["track_id"], head), np.argsort(keys)).to_numpy()
    tracks = ordered.reshape(len(playlist_ids), K)
    for pid, row in zip(playlist_ids, tracks, strict=True):
        if "" in row or len(set(row)) != K:
            raise ValueError(f"Empty or duplicate top-{K} track for {pid.as_py()} in {path}")
    return tracks


def require_equal(actual, expected, playlist_ids, description):
    mismatches = np.argwhere(actual != expected)
    if len(mismatches):
        row, rank = mismatches[0]
        raise ValueError(f"{description} differs at {len(mismatches)} rank positions. "
                         f"First difference for {playlist_ids[int(row)].as_py()} at rank {rank + 1}: "
                         f"found {actual[row, rank]}, expected {expected[row, rank]}")


def verify_test(args):
    proc = ROOT / "dz/proc"
    ids = read_columns(proc / "test_meta.parquet", ["playlist_id"]).column(0).combine_chunks()
    title_only = np.diff(np.load(proc / "test_indptr.npy", allow_pickle=False)) == 0
    if len(ids) != len(title_only):
        raise ValueError("Official test roster and seed offsets disagree")
    reference = ranked_tracks(args.submitted, ids)
    parent = ranked_tracks(args.parent, ids, allow_tail=True)
    require_equal(reference[title_only], parent[title_only], ids.filter(title_only), "Submitted S1 vs R13")
    replay = ranked_tracks(args.replayed, ids)
    require_equal(replay, reference, ids, "Replay vs submitted test file")
    return {"matched_playlists": len(ids), "matched_ranks": int(replay.size),
            "title_only_playlists_matching_r13": int(title_only.sum())}


def metrics(values, scene):
    by_scenario = {}
    for i, name in enumerate(SCENARIOS):
        group = values[scene == i]
        if len(group):
            by_scenario[name] = {"playlists": len(group), **score(group.mean(axis=0))}
    official_mix = summarize(values, scene)["overall"] if len(by_scenario) == len(SCENARIOS) else None
    return {"official_mix": official_mix, "observed_mix": score(values.mean(axis=0)), "by_scenario": by_scenario}


def validate(args):
    labels = read_columns(args.labels, ["playlist_id", "scenario", "visible_seed_track_ids", "hidden_track_ids"])
    all_ids = labels["playlist_id"].combine_chunks().cast(pa.string())
    if all_ids.null_count or len(all_ids) != pc.count_distinct(all_ids).as_py():
        raise ValueError("Validation labels need one row per original playlist ID")
    if args.cohort:
        cohort = read_columns(args.cohort, ["playlist_id"]).column(0).combine_chunks().cast(pa.string())
        if not len(cohort) or cohort.null_count or len(cohort) != pc.count_distinct(cohort).as_py():
            raise ValueError("The cohort must contain distinct original playlist IDs")
        keep = pc.is_in(all_ids, value_set=cohort)
        labels = labels.filter(keep)
        if len(labels) != len(cohort):
            raise ValueError("The cohort includes IDs missing from the supplied validation labels")
    if not len(labels):
        raise ValueError("No validation playlists")
    ids = labels["playlist_id"].combine_chunks().cast(pa.string())
    scene = np.array([SCENARIOS.index(name) for name in labels["scenario"].to_pylist()])
    parent = ranked_tracks(args.parent, ids, cohort=bool(args.cohort), allow_tail=True)
    candidate = ranked_tracks(args.predictions, ids, cohort=bool(args.cohort), allow_tail=True)
    title_only = scene == SCENARIOS.index("title_only")
    require_equal(candidate[title_only], parent[title_only], ids.filter(title_only), "Validation S1 vs R13")
    gold = [set(row) for row in labels["hidden_track_ids"].to_pylist()]
    lengths = np.array([len(truth) for truth in gold])
    if not lengths.all():
        raise ValueError("A validation query has no hidden tracks")
    for i, seeds in enumerate(labels["visible_seed_track_ids"].to_pylist()):
        if not set(seeds).isdisjoint(candidate[i]):
            raise ValueError(f"A top-{K} prediction is a visible seed for {ids[i].as_py()}")

    def observations(tracks):
        hits = np.array([[track in truth for track in row] for row, truth in zip(tracks, gold, strict=True)])
        return per_playlist(hits, lengths)

    base, fused = observations(parent), observations(candidate)
    base_report, fused_report = metrics(base, scene), metrics(fused, scene)
    delta = interval = None
    if fused_report["official_mix"] is not None:
        delta = fused_report["official_mix"]["score"] - base_report["official_mix"]["score"]
        interval = [0.0, 0.0] if np.array_equal(base, fused) else paired_interval(base, fused, scene)
    return {
        "predictions": str(args.predictions), "playlists": len(ids),
        "title_only_playlists_matching_r13": int(title_only.sum()),
        "changed_playlists_vs_r13": int(np.any(candidate != parent, axis=1).sum()),
        "r13": base_report, "candidate": fused_report, "official_mix_delta_vs_r13": delta,
        "paired_95pct_interval_on_delta": interval,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    test = sub.add_parser("check-test", help="Check all 350,000 ranks against the submitted CSV and verify S1.")
    test.add_argument("--submitted", type=Path, required=True)
    test.add_argument("--replayed", type=Path, required=True)
    test.add_argument("--parent", type=Path, default=RELEASES / "r13_parent_test_top200.parquet")
    valid = sub.add_parser("score", help="Score already-fused ranks generated on the exact supplied masks.")
    valid.add_argument("--predictions", type=Path, required=True)
    valid.add_argument("--labels", type=Path, default=RELEASES / "r13_validation_playlists.parquet")
    valid.add_argument("--parent", type=Path, default=RELEASES / "r13_parent_validation_top200.parquet")
    valid.add_argument("--cohort", type=Path, help="Optional CSV or Parquet file with a playlist_id column.")
    args = parser.parse_args()
    result = verify_test(args) if args.command == "check-test" else validate(args)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
