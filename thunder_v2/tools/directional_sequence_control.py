"""Test directional playlist evidence against matched shuffle controls."""

import argparse
import ctypes
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq

from cache_interest_width_heads import EXPECTED, replay_top50
from export_interest_union import load_near
from replay_v3t3 import complete_predictions, read_song_ids, valid_id, write_csv
from tail_ceiling import DISCOUNT, IDEAL, SCENARIOS, summarize


CONTROLS = ("actual_order", "full_shuffle", "album_block_shuffle")
STRENGTHS = (0., .015, .035, .070, .12, .18)
SELECTION = 62_500
NO_PAIR = np.iinfo(np.uint64).max
SCORE_TOL = 1e-12


def library(path):
    dll = ctypes.CDLL(str(path.resolve()))
    def pointer(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype, flags="C_CONTIGUOUS")
    i64, i32, u8, u64 = [pointer(kind) for kind in (np.int64, np.int32, np.uint8, np.uint64)]
    dll.count_directional_transitions.argtypes = [ctypes.c_int] * 3 + [i64, i32, i32, i32, u8, u8, u64, i32, i32]
    dll.count_directional_transitions.restype = None
    return dll


def read_panel(path):
    with np.load(path, allow_pickle=False) as cache:
        return {key: cache[key] for key in cache.files}


def requested_pairs(panel, song):
    anchors = np.full((len(panel["rows"]), 3), -1, dtype=np.int32)
    offsets, visible = panel["seed_ptr"], panel["seed_idx"]
    for i, scenario in enumerate(panel["scenario"]):
        if 1 <= scenario <= 4:
            seeds = visible[max(offsets[i], offsets[i + 1] - 3):offsets[i + 1]][::-1]
            anchors[i, :len(seeds)] = song[seeds]
    dense = panel["ids"]
    dest = song[dense.clip(min=0)]
    valid = (dense >= 0)[:, :, None] & (anchors[:, None, :] >= 0) & (dest[:, :, None] != anchors[:, None, :])
    packed = (anchors.astype(np.uint64)[:, None, :] << 32) | dest.astype(np.uint64)[:, :, None]
    packed[~valid] = NO_PAIR
    return packed, anchors >= 0


def count(args, panels, song):
    requests = {name: requested_pairs(panel, song) for name, panel in panels.items()}
    keys = np.unique(np.concatenate([np.unique(value[value != NO_PAIR]) for value, _ in requests.values()]))
    if not len(keys) or len(keys) >= np.iinfo(np.int32).max:
        raise ValueError("The requested counts have an invalid size.")
    anchors = np.zeros(int(song.max()) + 1, dtype=np.uint8)
    anchors[(keys >> 32).astype(np.int64)] = 1
    proc = args.root / "proc"
    read = lambda name, dtype: np.asarray(np.load(proc / name, mmap_mode="r", allow_pickle=False), dtype=dtype, order="C")
    ptr = read("train_indptr.npy", np.int64)
    tracks = read("train_indices.npy", np.int32)
    albums = read("track_album.npy", np.int32)
    if len(albums) != len(song) or ptr[0] or ptr[-1] != len(tracks):
        raise ValueError("Invalid original playlist sequence or track metadata arrays.")
    mask_rows = np.unique(np.r_[np.arange(70_000, 80_000),
                                np.concatenate([panel["rows"] for key, panel in panels.items() if key != "test"])])
    with np.load(proc / "holdout.npz", allow_pickle=False) as holdout:
        withheld = holdout["pl"][mask_rows]
    keep = np.ones(len(ptr) - 1, dtype=np.uint8)
    keep[withheld] = 0
    if keep.sum() != len(keep) - len(withheld):
        raise ValueError("Excluded playlist IDs must be distinct.")
    output = np.zeros((len(keys) + 1, len(CONTROLS) * 2), dtype=np.int32)
    scratch = np.zeros((args.threads, len(keys), len(CONTROLS) * 2), dtype=np.int32)
    dll = library(args.library)
    print(f"Counting {len(keys):,} requested directed pairs on {int(keep.sum()):,} training playlists", flush=True)
    dll.count_directional_transitions(args.threads, len(keep), len(keys), ptr, tracks, song, albums, keep, anchors, keys, scratch, output)
    del scratch
    return keys, output, requests, int(keep.sum())


def directions(keys, counts, request):
    packed, present = request
    result = np.zeros((*packed.shape[:2], len(CONTROLS)), dtype=np.float32)
    recency = np.array([1., .55, .30], dtype=np.float32)
    for start in range(0, len(result), 256):
        stop = min(start + 256, len(result))
        mapped = np.searchsorted(keys, packed[start:stop])
        histogram = counts[mapped].astype(np.float32).reshape(*mapped.shape, len(CONTROLS), 2)
        forwards, backwards = histogram[..., 0], histogram[..., 1]
        # The same smoothing and positional weights apply to the real and shuffled arms.
        residual = (forwards - backwards) / (forwards + backwards + 32.)
        numerator = (residual * recency[None, None, :, None]).sum(axis=2)
        denominator = np.maximum(1., present[start:stop] @ recency)
        result[start:stop] = numerator / denominator[:, None, None]
    return result


def apply(panel, residual, amount, near):
    result = panel["final_ids"].copy()
    if not amount:
        return result
    for i, length in enumerate(panel["lengths"]):
        addition = residual[i, :length]
        if not addition.any():
            continue
        values = panel["scores"][i, :length]
        spread = max(values[0] - values[49], 1e-4)
        scores = values + amount * spread * addition
        order = np.argsort(-scores, kind="stable")
        ids = panel["ids"][i, order]
        strength = panel["near_weights"][i]
        if strength:
            valid = panel["near_ids"][i] >= 0
            ids = near.rank_candidates(ids, scores[order], panel["near_ids"][i, valid], panel["near_scores"][i, valid], [strength])[0]
        result[i] = ids[:50]
    return result


def score(panel, ids, part=slice(None)):
    offsets = panel["hid_ptr"]
    indexes = np.arange(len(ids))[part]
    values = np.empty((len(indexes), 2), dtype=np.float64)
    for j, i in enumerate(indexes):
        hidden = np.unique(panel["hid_idx"][offsets[i]:offsets[i + 1]])
        hits = np.isin(ids[i], hidden)
        values[j] = hits @ DISCOUNT / IDEAL[min(len(hidden), 50)], hits.sum() / len(hidden)
    output = summarize(values, panel["scenario"][indexes])
    output["changed"] = int(np.count_nonzero(np.any(ids[indexes] != panel["final_ids"][indexes], axis=1)))
    return output


def validate_lists(panel, ranked):
    if ranked.shape != (len(panel["rows"]), 50) or np.any(ranked < 0):
        raise ValueError("A replay returned an incomplete top-50 list.")
    ptr = panel["seed_ptr"]
    for i, tracks in enumerate(ranked):
        seen = panel["seed_idx"][ptr[i]:ptr[i + 1]]
        if len(np.unique(tracks)) != 50 or np.isin(tracks, seen).any():
            raise ValueError(f"Invalid repeat or visible track in row {panel['rows'][i]}.")


def export(root, output, panel, ranked):
    catalog = pq.ParquetFile(root / "proc/track_ids.parquet")
    seeds = (panel["seed_ptr"], panel["seed_idx"])
    fills = complete_predictions(ranked, seeds, catalog.metadata.num_rows, root / "feat/item_stats.npz")
    unique, inverse = np.unique(ranked, return_inverse=True)
    songs = read_song_ids(catalog, unique)
    if not all(map(valid_id, songs)) or not all(map(valid_id, panel["playlist_ids"])):
        raise ValueError("Invalid playlist or song identifier in test replay.")
    checksum = write_csv(output, panel["playlist_ids"], songs, inverse.reshape(ranked.shape), ())
    print(f"{output} | {ranked.size:,} predictions | {fills} fills | SHA-256 {checksum}", flush=True)
    return checksum


def run(args):
    started = monotonic()
    caches = args.heads
    paths = {"development": caches / "development_60000_65000.npz", "validation": caches / "validation.npz"}
    for name, file in (("reserve", "reserve_65000_70000.npz"), ("test", "test.npz")):
        path = caches / file
        if path.is_file():
            paths[name] = path
    panels = {name: read_panel(path) for name, path in paths.items()}
    for name, (first, last) in {"development": (60_000, 65_000), "validation": (0, 10_000), "reserve": (65_000, 70_000), "test": (0, 7000)}.items():
        if name in panels and not np.array_equal(panels[name]["rows"], np.arange(first, last)):
            raise ValueError(f"The {name} cache contains mismatched rows.")
    near = load_near(args.root)
    validation = panels["validation"]
    if not np.array_equal(replay_top50(validation, near), validation["final_ids"]):
        raise ValueError("Frozen cached ranks do not replay.")
    reference = score(validation, validation["final_ids"])
    if abs(reference["overall"]["score"] - EXPECTED) > SCORE_TOL:
        raise ValueError("The fixed baseline no longer matches the frozen .227521375 anchor.")
    song = np.asarray(np.load(args.root / "feat/track_song2.npy", mmap_mode="r", allow_pickle=False), dtype=np.int32, order="C")
    if song.min() < 0:
        raise ValueError("Directed pairs require complete canonical track IDs.")
    keys, counts, requests, train_playlists = count(args, panels, song)
    print(f"Exact sequence and matched controls counted in {monotonic()-started:.1f}s", flush=True)
    effects = {name: directions(keys, counts, request) for name, request in requests.items()}
    del counts, requests
    dev = panels["development"]
    first = dev["rows"] < SELECTION
    calibrations = {}
    for j, method in enumerate(CONTROLS):
        for amount in STRENGTHS:
            ranks = apply(dev, effects["development"][..., j], amount, near)
            calibrations[method, amount] = {"selection": score(dev, ranks, first)["overall"],
                                             "confirmation": score(dev, ranks, ~first)["overall"]}
    chosen = max(STRENGTHS, key=lambda amount: (calibrations["actual_order", amount]["selection"]["score"], -amount))
    confirmed = calibrations["actual_order", chosen]["confirmation"]["score"]
    control_score = max(calibrations[method, chosen]["confirmation"]["score"] for method in CONTROLS[1:])
    baseline_dev = calibrations["actual_order", 0.]["confirmation"]["score"]
    qualified = bool(chosen and confirmed > max(control_score, baseline_dev))
    fixed = {"reference": reference}
    fixed_ranks = {"reference": validation["final_ids"]}
    for j, method in enumerate(CONTROLS):
        ranks = apply(validation, effects["validation"][..., j], chosen, near)
        validate_lists(validation, ranks)
        fixed_ranks[method] = ranks
        fixed[method] = score(validation, ranks)
    improved = fixed["actual_order"]["overall"]["score"] > max(EXPECTED, args.promote_threshold)
    actual_controls = max(fixed[method]["overall"]["score"] for method in CONTROLS[1:])
    promote = bool(qualified and improved and fixed["actual_order"]["overall"]["score"] > actual_controls)
    report = {"baseline": EXPECTED, "selection_rows": [60_000, SELECTION], "confirmation_rows": [SELECTION, 65_000],
              "fixed_validation_rows": [0, 10_000], "strengths": STRENGTHS, "selected": chosen,
              "unique_pairs": len(keys), "train_playlists": train_playlists,
              "development": {f"{method}_{amount:g}": value for (method, amount), value in calibrations.items()},
              "qualified": qualified, "promoted": promote, "validation": fixed, "seconds": monotonic() - started,
              "model": "Four-track directional transition count with reciprocal-power decay and album-preserving block and whole-playlist shuffle controls"}
    if "reserve" in panels:
        reserve = panels["reserve"]
        report["auxiliary_reserve"] = {"rows": [65_000, 70_000], "used_for_selection": False,
                                       "baseline": score(reserve, reserve["final_ids"])["overall"],
                                       "actual_order": score(reserve, apply(reserve, effects["reserve"][..., 0], chosen, near))["overall"]}
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "validation_top50.npz", rows=validation["rows"], **fixed_ranks)
    print(json.dumps({k: v["overall"] for k, v in fixed.items()}), flush=True)
    if promote and "test" in panels:
        ranked = apply(panels["test"], effects["test"][..., 0], chosen, near)
        validate_lists(panels["test"], ranked)
        np.savez_compressed(args.output / "test_top50.npz", rows=panels["test"]["rows"], ids=ranked)
        report["submission_sha256"] = export(args.root, args.output / "submission.csv", panels["test"], ranked)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--heads", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--promote-threshold", type=float, default=EXPECTED)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
