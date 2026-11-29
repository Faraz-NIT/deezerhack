"""Materialize a promoted ranking mixture as the next batch's exact head cache."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from bag_wider_interest import ranks
from cache_interest_width_heads import digest, update_manifest, write_panel
from directional_sequence_control import read_panel, validate_lists
from export_interest_union import load_near
from replay_v3t3 import read_song_ids, valid_id
from scenario_union import test_store
from train_union_scale import WideInterestStore


FILES = ("development_60000_65000.npz", "validation.npz", "test.npz", "development_70000_80000.npz",
         "reserve_65000_70000.npz")


def replace_heads(panel, heads, final):
    lengths = np.asarray([len(ids) for ids, _ in heads], dtype=np.int32)
    ids = np.full((len(lengths), lengths.max()), -1, dtype=np.int32)
    values = np.full(ids.shape, -np.inf, dtype=np.float64)
    for i, (head, scores) in enumerate(heads):
        ids[i, :lengths[i]], values[i, :lengths[i]] = head, scores
    panel.update(ids=ids, scores=values, lengths=lengths, final_ids=final)


def csv_digest(catalog, playlists, tracks):
    unique, inverse = np.unique(tracks, return_inverse=True)
    songs = read_song_ids(catalog, unique)
    if not all(map(valid_id, songs)):
        raise ValueError("Test cache maps to an invalid official song ID.")
    checksum = sha256(b"playlist_id,rank,track_id\n")
    for playlist, row in zip(playlists, inverse.reshape(tracks.shape), strict=True):
        checksum.update("".join(f"{playlist},{i},{songs[j]}\n" for i, j in enumerate(row, 1)).encode("utf-8"))
    return checksum.hexdigest()


def run(args):
    report_path = args.fit / "metrics.json"
    report = json.loads(report_path.read_text())
    parent_path = args.parent / "manifest.json"
    parent = json.loads(parent_path.read_text())
    if not report["promoted"] or "submission_sha256" not in report:
        raise ValueError("Only an independently confirmed and exported winner can become a parent.")
    if abs(float(parent["validation_score"]) - report["base_score"]) > 1e-12:
        raise ValueError("The supplied parent's score disagrees with the fitted recipe.")
    selected = tuple(report["selected"])
    expected = report["validation"][str(selected)]["overall"]["score"]
    names = ("bootstrap_31171", "bootstrap_31172") if selected[0] == "bagged_weighted" else (selected[0],)
    sources = {name: args.fit / f"{name}.ubj" for name in names}
    weight_hashes = {str(path): digest(path) for path in sources.values()}
    options = {name: xgb.Booster(model_file=str(path), params={"device": "cpu", "nthread": args.threads})
               for name, path in sources.items()}
    store = WideInterestStore(args.root)
    near = load_near(args.root)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {"schema_version": 1, "parent_manifest": str(parent_path), "parent_manifest_sha256": digest(parent_path),
                "recipe": str(report_path), "recipe_sha256": digest(report_path), "models": weight_hashes,
                "validation_score": expected, "test_sha256": report["submission_sha256"], "selected": selected,
                "attention_gate_fit_rows": [60_000, 62_000], "selection_rows": report["selection_rows"],
                "confirmation_rows": report["confirmation_rows"], "sparse_actions": "exact frozen parent actions",
                "selection_caveat": "60–62k belongs to the parent attention gate fit. The 65–70k reserve is diagnostic only. "
                "The 70–80k panel intersects earlier ensemble selection and sparse gate calibration.", "files": {}, "complete": False}
    for name in FILES:
        panel = read_panel(args.parent / name)
        prior_final = panel["final_ids"].copy()
        prior_weights = panel["near_weights"].copy()
        is_test = name == "test.npz"
        if is_test:
            catalog, playlists, _ = test_store(args.root, store, args.threads)
            if not np.array_equal(panel["playlist_ids"], playlists):
                raise ValueError("The official test playlist IDs changed.")
        heads = []
        final = ranks(store, options, panel, near, (selected,), original=is_test or name == "validation.npz", pre_near=heads)[0]
        validate_lists(panel, final)
        replace_heads(panel, heads, final)
        if not np.array_equal(panel["near_weights"], prior_weights):
            raise ValueError("Successor changed the frozen sparse actions.")
        if is_test:
            observed = csv_digest(catalog, playlists, panel["final_ids"])
            if observed != manifest["test_sha256"]:
                raise ValueError(f"Test cache does not reproduce the winner's exact CSV digest: {observed}.")
            panel["submission_sha256"] = np.asarray(observed)
        destination = args.output / name
        score = write_panel(destination, panel, near, store if not is_test else None,
                            expected if name == "validation.npz" else None)
        manifest["files"][name] = {"rows": [int(panel["rows"][0]), int(panel["rows"][-1]) + 1],
                                   "sha256": digest(destination), "score": score,
                                   "mode": "test" if is_test else "labelled",
                                   "changed": int(np.count_nonzero(np.any(final != prior_final, axis=1)))}
        if name.startswith("reserve_"):
            manifest["files"][name]["selection_allowed"] = False
        update_manifest(args.output / "manifest.json", manifest)
        print(f"Verified {name} ({len(panel['rows']):,} playlists)", flush=True)
        if is_test:
            store = WideInterestStore(args.root)
    manifest["complete"] = True
    update_manifest(args.output / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
