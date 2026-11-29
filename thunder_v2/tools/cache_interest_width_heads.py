"""Cache exact wide-interest ranking heads for shared downstream Deezer experiments."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np

from blend_union_models import Ensemble
from export_interest_union import scored
from replay_v3t3 import read_song_ids, valid_id
from scenario_union import DEV as NEAR_DEV, NEIGHBOR, VAL, dense_blend, test_store


RECIPE = "experiment_parallel/research_next/scenario/interest_width_ensemble.json"
EXPECTED = 0.2275213750210994
WINDOWS = ((60_000, 65_000), (70_000, 80_000))
SCHEMA = 1


def replay_top50(panel, near):
    """Apply the original sparse blend to the unpadded dense head."""
    dense_ids, dense_scores, lengths, near_ids, near_scores, weights = (panel[name] for name in
        ("ids", "scores", "lengths", "near_ids", "near_scores", "near_weights"))
    output = np.empty((len(lengths), 50), dtype=np.int32)
    for i, (length, weight) in enumerate(zip(lengths, weights, strict=True)):
        ids = dense_ids[i, :length]
        if weight:
            valid = near_ids[i] >= 0
            active = near.rank_candidates(ids, dense_scores[i, :length], near_ids[i, valid], near_scores[i, valid], [weight])[0]
            output[i] = active
        else:
            output[i] = ids[:50]
    return output


def ragged(pointer, values, rows):
    sizes = pointer[rows + 1] - pointer[rows]
    offsets = np.r_[0, sizes.cumsum()].astype(np.int64)
    segments = [values[a:a + n] for a, n in zip(pointer[rows], sizes, strict=True)]
    return offsets, np.concatenate(segments).astype(np.int32, copy=False)


def collect(ensemble, rows, source, weight, *, original, labelled):
    began = monotonic()
    if any(len(value) != len(rows) for value in source):
        raise ValueError("Sparse candidates do not match ranking rows.")
    ids, scores = [], []
    sparse_weights = np.empty(len(rows), dtype=np.float64)
    masks = ensemble.base.masks
    near_ids, near_scores, confidence, exact = source
    for i, (main, alternate, active_ids, active_scores, route) in enumerate(ensemble.heads(rows, source, original=original)):
        head = dense_blend(main, alternate, weight) if weight else main
        if (len(head[0]) < 50 or len(head[1]) != len(head[0]) or (head[0] < 0).any()
                or not np.isfinite(head[1]).all() or np.any(np.diff(head[1]) > 0)):
            raise ValueError(f"Invalid frozen pre-sparse head for playlist row {rows[i]}.")
        valid = near_ids[i] >= 0
        if not np.array_equal(active_ids, near_ids[i, valid]) or not np.array_equal(active_scores, near_scores[i, valid]):
            raise ValueError(f"Sparse proposal replay failed for playlist row {rows[i]}.")
        ids.append(head[0])
        scores.append(head[1])
        sparse_weights[i] = route
        if i and i % 2500 == 0:
            print(f"Cached {i:,}/{len(rows):,} heads in {monotonic() - began:.0f}s", flush=True)
    if len(ids) != len(rows):
        raise ValueError("Frozen ensemble returned an incomplete row set.")
    lengths = np.asarray([len(head) for head in ids], dtype=np.int32)
    shape = (len(rows), int(lengths.max()))
    rank_ids = np.full(shape, -1, dtype=np.int32)
    rank_scores = np.full(shape, -np.inf, dtype=np.float64)
    for i, (tracks, values) in enumerate(zip(ids, scores, strict=True)):
        rank_ids[i, :len(tracks)] = tracks
        rank_scores[i, :len(tracks)] = values
    seeds = ragged(masks["seed_ptr"], masks["seed_idx"], rows)
    frame = {"schema_version": np.array(SCHEMA), "rows": rows, "ids": rank_ids, "scores": rank_scores, "lengths": lengths,
             "near_ids": near_ids, "near_scores": near_scores, "near_confidence": confidence, "near_exact": exact,
             "near_weights": sparse_weights, "scenario": masks["scenario"][rows], "seed_ptr": seeds[0], "seed_idx": seeds[1]}
    if labelled:
        frame["hid_ptr"], frame["hid_idx"] = ragged(masks["hid_ptr"], masks["hid_idx"], rows)
    frame["final_ids"] = replay_top50(frame, ensemble.near)
    return frame


def fresh_neighbors(ensemble, rows, holdout, *, test_title=None, also_exclude=()):
    root = ensemble.root
    dll = ensemble.near.library(root / NEIGHBOR / "near_duplicate_retrieval.so")
    exclusion_rows = np.r_[VAL, NEAR_DEV, rows, np.asarray(also_exclude, dtype=np.int64)] if test_title is None else np.r_[VAL, NEAR_DEV]
    excluded = holdout["pl"][np.unique(exclusion_rows)]
    graph = ensemble.near.build_graph(root, excluded, dll, extra_titles=test_title)
    masks = ensemble.base.masks
    ptr, visible = ragged(masks["seed_ptr"], masks["seed_idx"], rows)
    scenario = masks["scenario"][rows].astype(np.uint8, copy=False)
    titles = (np.where(ensemble.near.HAS_TITLE[scenario], graph[3][holdout["pl"][rows]], -1).astype(np.int32)
              if test_title is None else graph[-1])
    return ensemble.near.retrieve_queries(dll, graph, SimpleNamespace(threads=ensemble.threads),
                                          ptr, visible, scenario, titles)[:4]


def write_panel(path, frame, near, store=None, expected=None):
    temporary = path.with_suffix(".part.npz")
    np.savez_compressed(temporary, **frame)
    with np.load(temporary, allow_pickle=False) as archived:
        if not np.array_equal(archived["rows"], frame["rows"]):
            raise ValueError(f"Cached row indexes changed for {path}.")
        replayed = replay_top50(archived, near)
        if not np.array_equal(archived["final_ids"], replayed):
            raise ValueError(f"Stored numeric scores did not replay {path}.")
        result = scored(store, archived["rows"], replayed)["overall"] if store is not None else None
        if expected is not None and not np.isclose(result["score"], expected, rtol=0, atol=1e-12):
            raise ValueError(f"Expected validation {expected:.15f}, got {result['score']:.15f}.")
    temporary.replace(path)
    return result


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def update_manifest(path, manifest):
    pending = path.with_suffix(".part.json")
    pending.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def cache_test(ensemble, output, holdout, weight, expected_sha):
    catalog, playlists, title = test_store(ensemble.root, ensemble.base, ensemble.threads)
    test_store(ensemble.root, ensemble.alt, ensemble.threads)
    rows = np.arange(len(playlists))
    source = fresh_neighbors(ensemble, rows, holdout, test_title=title)
    frame = collect(ensemble, rows, source, weight, original=True, labelled=False)
    frame["playlist_ids"] = np.asarray(playlists)
    ranked = frame["final_ids"]
    if ranked.min() < 0 or ranked.max() >= catalog.metadata.num_rows:
        raise ValueError("The test replay left the official track catalog.")
    for i, arranged in enumerate(ranked):
        start, stop = frame["seed_ptr"][i:i + 2]
        if len(np.unique(arranged)) != 50 or np.isin(arranged, frame["seed_idx"][start:stop]).any():
            raise ValueError(f"Test row {i} has invalid tracks or repeats a seen seed.")
    unique, mapping = np.unique(ranked, return_inverse=True)
    songs = read_song_ids(catalog, unique)
    if not all(map(valid_id, songs)):
        raise ValueError("Test replay produced invalid track IDs.")
    checksum = sha256(b"playlist_id,rank,track_id\n")
    for playlist, group in zip(playlists, mapping.reshape(ranked.shape), strict=True):
        checksum.update("".join(f"{playlist},{rank},{songs[index]}\n" for rank, index in enumerate(group, 1)).encode("utf-8"))
    observed_sha = checksum.hexdigest()
    if observed_sha != expected_sha:
        raise ValueError(f"Test cache differs from the checkpoint CSV SHA-256: {observed_sha} != {expected_sha}.")
    frame["submission_sha256"] = np.asarray(observed_sha)
    write_panel(output / "test.npz", frame, ensemble.near)
    print(f"Verified exact test replay: {len(rows) * 50:,} rows, SHA-256 {observed_sha}", flush=True)
    return {"rows": [0, len(playlists)], "mode": "test", "sparse": "original test graph", "submission_sha256": observed_sha}


def run(args):
    started = monotonic()
    root = args.root
    path = root / RECIPE
    recipe = json.loads(path.read_text())
    expected = recipe["validation"]["blended"]["overall"]["score"]
    if recipe["challenger"] != "wider-interest" or not np.isclose(expected, EXPECTED, rtol=0, atol=1e-12):
        raise ValueError("This recipe does not describe the frozen 0.2275213750210994 wider-interest ensemble.")
    weight = recipe["selected_weight"]
    ensemble = Ensemble(root, recipe["challenger"], args.threads)
    with np.load(root / "proc/holdout.npz", allow_pickle=False) as a:
        holdout = {"pl": a["pl"]}
    if args.test_only:
        manifest_path = args.output / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        if manifest["schema_version"] != SCHEMA or manifest["source_recipe_sha256"] != digest(path):
            raise ValueError("The existing head manifest uses a different recipe.")
        expected_sha = recipe["submission_sha256"]
        test_path = args.output / "test.npz"
        if test_path.exists():
            with np.load(test_path, allow_pickle=False) as data:
                if str(data["submission_sha256"]) != expected_sha or not np.array_equal(replay_top50(data, ensemble.near), data["final_ids"]):
                    raise ValueError("The existing test head cache did not replay.")
                meta = {"rows": [0, len(data["rows"])], "mode": "test", "sparse": "original test graph", "submission_sha256": expected_sha}
        else:
            meta = cache_test(ensemble, args.output, holdout, weight, expected_sha)
        manifest["files"]["test.npz"] = meta
        update_manifest(manifest_path, manifest)
        if args.reserve:
            start, stop = args.reserve
            reserve = np.arange(start, stop)
            name = f"reserve_{start}_{stop}.npz"
            if name in manifest["files"] and (args.output / name).is_file():
                return
            used = [v["rows"] for v in manifest["files"].values() if v["mode"] != "test"]
            if any(start < right and stop > left for left, right in used):
                raise ValueError("The auxiliary reserve overlaps a published labelled panel.")
            # Test preparation replaced the feature stores. Restore their holdout views.
            ensemble = Ensemble(root, recipe["challenger"], args.threads)
            source = fresh_neighbors(ensemble, reserve, holdout, also_exclude=np.arange(60_000, 65_000))
            frame = collect(ensemble, reserve, source, weight, original=False, labelled=True)
            outcome = write_panel(args.output / name, frame, ensemble.near, ensemble.base)
            manifest["files"][name] = {"rows": [start, stop], "mode": "auxiliary-reserve",
                                       "sparse": "rebuilt excluding reserve and 60–65k calibration panels",
                                       "score": outcome, "selection_allowed": False,
                                       "history": "Prior title or adaptive-dense experiments may have touched these rows."}
            print(f"Published auxiliary reserve [{start}, {stop}) for post-selection confirmation only", flush=True)
        update_manifest(manifest_path, manifest)
        return
    with np.load(root / NEIGHBOR / "near_duplicate_expanded_shortlists.npz", allow_pickle=False) as a:
        if not np.array_equal(a["rows"], np.r_[NEAR_DEV, VAL]):
            raise ValueError("The original sparse shortlist archive has different rows.")
        frozen = tuple(a[name] for name in ("ids", "scores", "confidence", "exact"))
    args.output.mkdir(parents=True, exist_ok=False)
    fixed = collect(ensemble, VAL, [a[len(NEAR_DEV):] for a in frozen], weight, original=True, labelled=True)
    metrics = write_panel(args.output / "validation.npz", fixed, ensemble.near, ensemble.base, expected)
    del fixed
    print(f"Verified exact frozen validation at {metrics['score']:.15f}", flush=True)
    files = {"validation.npz": {"rows": [0, 10000], "mode": "original", "sparse": "archived", "score": metrics}}
    for start, stop in args.development or WINDOWS:
        rows = np.arange(start, stop)
        if NEAR_DEV[0] <= start < stop <= NEAR_DEV[-1] + 1:
            source = [a[start - NEAR_DEV[0]:stop - NEAR_DEV[0]] for a in frozen]
            sparse = "archived"
        else:
            source = fresh_neighbors(ensemble, rows, holdout)
            sparse = "rebuilt excluding development, fixed validation, and prior sparse calibration rows"
        frame = collect(ensemble, rows, source, weight, original=False, labelled=True)
        name = f"development_{start}_{stop}.npz"
        outcome = write_panel(args.output / name, frame, ensemble.near, ensemble.base)
        files[name] = {"rows": [start, stop], "mode": "out-of-fold", "sparse": sparse, "score": outcome}
        print(f"Verified development [{start}, {stop}) score {outcome['score']:.12f}", flush=True)
    if args.test:
        files["test.npz"] = cache_test(ensemble, args.output, holdout, weight, recipe["submission_sha256"])
    manifest = {"schema_version": SCHEMA, "source_recipe": RECIPE, "source_recipe_sha256": digest(path),
                "wider_interest_weight": weight, "files": files, "seconds": monotonic() - started,
                "normalization": "scores are the exact float64 frozen dense_blend output in ranking order; "
                "lengths remove id=-1 and score=-inf padding before sparse ranking. near_scores are native float32 votes; "
                "near_weights are the exact float64 frozen adaptive strengths. final_ids are the exact replayed top50.",
                "selection_caveat": "The 70–80k panel was used by the original ensemble and sparse gate. "
                "Use the 60–65k panel to screen changes independent of those selection rows."}
    update_manifest(args.output / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--development", nargs=2, type=int, metavar=("START", "STOP"), action="append")
    test_mode = parser.add_mutually_exclusive_group()
    test_mode.add_argument("--test", action="store_true", help="Also cache the original 7,000 test heads and playlist IDs.")
    test_mode.add_argument("--test-only", action="store_true", help="Append verified test heads to an existing cache.")
    parser.add_argument("--reserve", nargs=2, type=int, metavar=("START", "STOP"),
                        help="Also append an auxiliary post-selection reserve with --test-only.")
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if not all(10_000 <= start < stop <= 110_000 for start, stop in args.development or WINDOWS):
        parser.error("Development panels must lie in holdout rows [10000, 110000).")
    if args.reserve and (not args.test_only or not 10_000 <= args.reserve[0] < args.reserve[1] <= 110_000):
        parser.error("Use an auxiliary reserve within holdout rows [10000, 110000) with --test-only.")
    run(args)


if __name__ == "__main__":
    main()
