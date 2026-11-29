"""Produce rankings and CSVs containing only tracks present in the supplied metadata."""

import argparse
from pathlib import Path
from time import monotonic, sleep

import numpy as np
import pyarrow.parquet as pq

from cache_interest_width_heads import digest, replay_top50, update_manifest, write_panel
from directional_sequence_control import export, read_panel, score, validate_lists
from export_interest_union import load_near


FILES = ("validation.npz", "test.npz", "development_60000_65000.npz",
         "development_70000_80000.npz", "reserve_65000_70000.npz")


def metadata_size(root):
    # prep.py writes all metadata songs in input order, then appends playlist-only IDs.
    # track_text.parquet is written from that same metadata table before any append.
    n = pq.ParquetFile(root / "proc/track_text.parquet").metadata.num_rows
    total = pq.ParquetFile(root / "proc/track_ids.parquet").metadata.num_rows
    if not 0 < n <= total:
        raise ValueError("Inconsistent original metadata and union catalogs")
    return n, total


def restrict(panel, n, near):
    before = panel["final_ids"]
    invalid = before >= n
    for i, size in enumerate(panel["lengths"]):
        ids = panel["ids"][i, :size]
        keep = np.flatnonzero((ids >= 0) & (ids < n))
        if len(keep) < 50:
            raise ValueError(f"Playlist {panel['rows'][i]} has fewer than 50 eligible candidates")
        if len(keep) != size:
            panel["ids"][i, :len(keep)] = ids[keep]
            panel["scores"][i, :len(keep)] = panel["scores"][i, keep]
            panel["ids"][i, len(keep):] = -1
            panel["scores"][i, len(keep):] = -np.inf
            panel["lengths"][i] = len(keep)
        extra = panel["near_ids"][i]
        if np.any(extra >= n):
            allowed = np.flatnonzero((extra >= 0) & (extra < n))
            extra[:len(allowed)] = extra[allowed]
            panel["near_scores"][i, :len(allowed)] = panel["near_scores"][i, allowed]
            extra[len(allowed):] = -1
            panel["near_scores"][i, len(allowed):] = 0
    after = replay_top50(panel, near)
    validate_lists(panel, after)
    if np.any(after >= n) or np.any(panel["ids"] >= n) or np.any(panel["near_ids"] >= n):
        raise ValueError("Metadata membership validation failed")
    panel["final_ids"] = after
    return {"removed_prediction_rows":int(invalid.sum()), "affected_playlists":int(invalid.any(axis=1).sum()),
            "reranked_playlists":int(np.any(after != before, axis=1).sum())}


def run(args):
    n, total = metadata_size(args.root)
    near = load_near(args.root)
    args.out.mkdir(parents=True, exist_ok=False)
    result = {"metadata_count":n, "catalog_count_including_playlist_only_ids":total, "complete":False,
              "source_heads":str(args.parent), "files":{}}
    pending = set(FILES)
    end = monotonic()+args.wait
    while pending:
        ready = [name for name in FILES if name in pending and (args.parent/name).is_file()]
        if not ready:
            if monotonic() > end:
                raise TimeoutError(f"Source ranking panels missing: {sorted(pending)}")
            sleep(4)
        for name in ready:
            panel = read_panel(args.parent/name)
            old = panel["final_ids"].copy()
            entry = restrict(panel, n, near)
            if name == "test.npz":
                result["test_sha256"] = export(args.root,args.out/"submission.csv",panel,panel["final_ids"])
                panel["submission_sha256"] = np.asarray(result["test_sha256"])
            else:
                entry["source_metrics"] = score(panel,old)["overall"]
                entry["metrics"] = score(panel,panel["final_ids"])["overall"]
                if name == "validation.npz":
                    result["validation_score"] = entry["metrics"]["score"]
                if name == "development_60000_65000.npz":
                    for label, lo, hi in (("selection",62000,63500),("confirmation",63500,65000)):
                        rows = (panel["rows"] >= lo) & (panel["rows"] < hi)
                        entry[label] = score(panel,panel["final_ids"],rows)["overall"]
            write_panel(args.out/name,panel,near)
            entry["rows"] = [int(panel["rows"][0]), int(panel["rows"][-1])+1]
            entry["sha256"] = digest(args.out/name)
            result["files"][name] = entry
            update_manifest(args.out/"manifest.json",result)
            print(name,entry.get("metrics"),"removed",entry["removed_prediction_rows"],flush=True)
            pending.remove(name)
    result["source_manifest_sha256"] = digest(args.parent/"manifest.json")
    result["complete"] = True
    update_manifest(args.out/"manifest.json",result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.home()/"dz")
    parser.add_argument("--parent",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--wait",type=int,default=2400)
    run(parser.parse_args())
