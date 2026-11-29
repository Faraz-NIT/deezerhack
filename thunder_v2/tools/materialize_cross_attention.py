"""Publish exact head panels for the accepted candidate-to-seed attention gate."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import torch
import xgboost as xgb

from blend_union_models import Ensemble
from cache_interest_width_heads import digest, replay_top50, update_manifest, write_panel
from gate_cross_attention import DEV, EXPECTED, RESERVE, VAL, Evidence, actions, adjusted_dense, candidates, playlist_metrics, read_heads
from replay_v3t3 import read_song_ids, valid_id
from scenario_union import test_store
from tail_ceiling import summarize
from transfer_cross_attention import CHECKPOINT, MIN_SHARED, Corrections, map_correction


PANELS = (
    ("validation", VAL, True, True, None),
    ("development_60000_65000", DEV, False, True, None),
    ("reserve_65000_70000", RESERVE, False, True, "reserve_65000_70000"),
    ("development_70000_80000", np.arange(70_000, 80_000), False, True, "development_70000_80000"),
    ("test", np.arange(7000), True, False, None),
)


def submission_digest(root, frame):
    catalog = pq.ParquetFile(root / "proc/track_ids.parquet")
    ranks = frame["final_ids"]
    if (ranks < 0).any() or ranks.max() >= catalog.metadata.num_rows:
        raise ValueError("The modified ranks contain an invalid catalog track ID.")
    unique, inverse = np.unique(ranks, return_inverse=True)
    tracks = read_song_ids(catalog, unique)
    if not all(map(valid_id, tracks)):
        raise ValueError("The modified ranks refer to invalid official track IDs.")
    hasher = sha256(b"playlist_id,rank,track_id\n")
    for playlist, order in zip(frame["playlist_ids"], inverse.reshape(ranks.shape), strict=True):
        hasher.update("".join(f"{playlist},{rank},{tracks[index]}\n" for rank, index in enumerate(order, 1)).encode("utf-8"))
    return hasher.hexdigest()


def materialize(frame, old_ids, delta, evidence, gate, route_name, near):
    old, new, feature = candidates(frame, old_ids, delta, evidence, near)
    route = actions(gate.inplace_predict(feature))[route_name]
    ranked = np.where(route[:, None], new, old)
    for i in np.flatnonzero(route):
        width = frame["lengths"][i]
        ids, scores = frame["ids"][i, :width], frame["scores"][i, :width]
        correction, overlap = map_correction(ids, old_ids[i], delta[i])
        if overlap >= MIN_SHARED:
            ordered, logits = adjusted_dense(ids, scores, correction)
            frame["ids"][i, :width] = ordered
            frame["scores"][i, :width] = logits
    frame["final_ids"] = ranked
    frame["attention_enabled"] = route
    if not np.array_equal(ranked, replay_top50(frame, near)):
        raise ValueError("The promoted head's sparse replay changed the selected rankings.")
    return int((route & np.any(old != new, axis=1)).sum())


def run(args):
    start = monotonic()
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    metrics = args.run / "metrics.json"
    report = json.loads(metrics.read_text())
    if not report["promoted"] or not report.get("submission_sha256") or report["validation"]["frozen"]["overall"]["score"] != EXPECTED:
        raise ValueError("The stored gate did not produce an accepted and verified submission.")
    args.output.mkdir(parents=True, exist_ok=False)
    ensemble = Ensemble(args.root, "wider-interest", args.threads)
    corr = Corrections(args.root, args.cache)
    evidence = Evidence(args.root)
    gate_path = args.run / "gate.ubj"
    gate = xgb.Booster(model_file=str(gate_path), params={"nthread": args.threads, "device": "cpu"})
    selected_score = report["validation"]["selected"]["overall"]["score"]
    manifest = {"schema_version": 1, "parent_head_recipe": str(args.reference / "manifest.json"),
                "parent_manifest_sha256": digest(args.reference / "manifest.json"), "gate_recipe": str(metrics),
                "gate_recipe_sha256": digest(metrics), "gate_model_sha256": digest(gate_path), "cross_attention_checkpoint": CHECKPOINT,
                "cross_attention_sha256": corr.digest, "validation_score": selected_score, "test_sha256": report["submission_sha256"],
                "sparse_actions": "unchanged from exact wider-interest incumbent", "selection_caveat": "The 65–70k reserve remains diagnostic only. The 70–80k panel intersects the earlier ensemble and attention checkpoint selection.",
                "files": {}}
    for name, rows, original, labelled, key in PANELS:
        filename = f"{name}.npz"
        frame = read_heads(args.reference / filename, rows, ensemble.near)
        if not labelled and not (args.cache / "test.npz").exists():
            test_store(args.root, ensemble.base, args.threads)
        from_ids, delta = corr.read(ensemble, rows, original=original, labelled=labelled, cache_key=key)
        changed = materialize(frame, from_ids, delta, evidence, gate, report["selected"], ensemble.near)
        outcome = summarize(playlist_metrics(frame["final_ids"], frame), frame["scenario"])["overall"] if labelled else None
        if name == "validation":
            with np.load(args.run / "validation_rankings.npz", allow_pickle=False) as archive:
                if not (np.array_equal(archive["rows"], rows) and np.array_equal(archive["selected_ids"], frame["final_ids"]) and
                        np.isclose(outcome["score"], selected_score, atol=1e-12, rtol=0)):
                    raise ValueError("The materialized fixed validation does not replay the accepted attention gate.")
        if not labelled:
            actual = submission_digest(args.root, frame)
            if actual != report["submission_sha256"]:
                raise ValueError(f"The promoted test heads do not replay the scored submission: {actual}.")
            frame["submission_sha256"] = np.asarray(actual)
        write_panel(args.output / filename, frame, ensemble.near)
        manifest["files"][filename] = {"rows": [int(rows[0]), int(rows[-1] + 1)], "changed": changed, "score": outcome,
                                        "sha256": digest(args.output / filename), "mode": "test" if not labelled else "labelled"}
        if name == "reserve_65000_70000":
            manifest["files"][filename]["selection_allowed"] = False
        update_manifest(args.output / "manifest.json", manifest)
        print(f"Verified {filename}: {changed:,} changed playlists | {monotonic() - start:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
