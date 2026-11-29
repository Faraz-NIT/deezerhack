"""Independently score the support-only control and verify its rendered official CSV."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from exchange import OUT, ROOT, SCENARIO_MIX


def score():
    with np.load(ROOT / "dz/proc/holdout.npz") as d:
        hp, hi, sp, si, sc = [d[k] for k in ("hid_ptr", "hid_idx", "seed_ptr", "seed_idx", "scenario")]
    output = {}
    discount = 1 / np.log2(np.arange(2, 52))
    ideal = np.r_[0, discount.cumsum()]
    rng = np.random.default_rng(45123)
    harmonic = lambda x: 2 * x[..., 0] * x[..., 1] / x.sum(-1)
    for panel in ("confirmation", "fixed", "reserve"):
        with np.load(OUT / f"{panel}_ranks.npz") as d:
            rows, out = d["rows"], d["support_only"]
        with np.load(ROOT / f"public_recall_resume/r16_combined/{panel}_ranks.npz") as d:
            assert np.array_equal(d["rows"], rows)
            parent = d["parent"]
        both = np.stack((parent, out), axis=1)
        obs = np.zeros((len(rows), 2, 2))
        moved = np.any(parent != out, axis=1)
        hits = np.zeros((len(rows), 2), int)
        for i, row in enumerate(rows):
            y = np.unique(hi[hp[row]:hp[row + 1]])
            assert len(y) and not np.isin(both[i], si[sp[row]:sp[row + 1]]).any()
            flags = np.isin(both[i], y)
            hits[i] = flags.sum(axis=-1)
            obs[i, :, 0] = flags @ discount / ideal[min(50, len(y))]
            obs[i, :, 1] = hits[i] / len(y)
        per_sc = []
        weighted = np.zeros((2, 2))
        draws = np.zeros((1000, 2, 2))
        for s, mix in enumerate(SCENARIO_MIX):
            take = sc[rows] == s
            selected = obs[take]
            means = selected.mean(0)
            weighted += mix * means
            sample = np.zeros_like(draws)
            for idx in range(0, len(draws), 20):
                block = rng.integers(len(selected), size=(20, len(selected)))
                sample[idx:idx+20] = selected[block].mean(axis=1)
            draws += mix * sample
            h = harmonic(means)
            gain = np.diff(hits[take], axis=1)
            per_sc.append({"scenario": s, "n": len(selected), "changes": int(moved[take].sum()),
                           "gained": int((gain > 0).sum()), "lost": int((gain < 0).sum()),
                           "r16": h[0], "support": h[1], "delta": h[1] - h[0],
                           "paired_95": np.quantile(np.diff(harmonic(sample), axis=1), [.025, .975]).tolist()})
        h = harmonic(weighted)
        output[panel] = {"r16": h[0], "support": h[1], "delta": h[1]-h[0],
                         "r16_ndcg_recall": weighted[0].tolist(), "support_ndcg_recall": weighted[1].tolist(),
                         "changes": int(moved.sum()), "paired_95": np.quantile(np.diff(harmonic(draws), axis=1), [.025, .975]).tolist(),
                         "scenarios": per_sc}
    (OUT / "support_audit.json").write_text(json.dumps(output, indent=2))
    print({k: [v["r16"], v["support"], v["delta"], v["paired_95"]] for k,v in output.items()})


def read_csv(path, numeric, playlists, mapped, verify_only=False):
    with path.open(encoding="utf-8", newline="") as f:
        lines = csv.reader(f)
        assert next(lines) == ["playlist_id", "rank", "track_id"]
        digest = hashlib.sha256()
        count = 0
        uncovered = set()
        for pid, row in zip(playlists, numeric, strict=True):
            for pos, number in enumerate(row, start=1):
                p, rank, song = next(lines)
                assert p == pid and rank == str(pos) and song
                number = int(number)
                if verify_only and number not in mapped:
                    uncovered.add(number)
                assert mapped.setdefault(number, song) == song, (p, pos, number)
                digest.update(song.encode("utf-8") + b"\n")
                count += 1
        assert next(lines, None) is None and count == 350000
    return digest.hexdigest(), uncovered


def audit_csv(path):
    playlists = pq.read_table(ROOT / "dz/proc/test_meta.parquet", columns=["playlist_id"]).column(0).to_pylist()
    sub = ROOT.parent / "submissions_v2"
    p = np.load(ROOT / "public_recall_resume/r16_combined/test_ranks.npz")["parent"]
    j = np.load(ROOT / "checkpoints/retrained-towers-experiment/official_test_ranks.npz")["top50"]
    with np.load(OUT / "test_ranks.npz") as saved:
        array = saved["support_only"]
        assert np.array_equal(saved["rows"], np.arange(7000))
    assert array.shape == (7000, 50) and np.all(np.diff(np.sort(array, axis=1)) > 0)
    assert array.min() >= 0 and array.max() < 8249131
    sp = np.load(ROOT / "dz/proc/test_indptr.npy")
    si = np.load(ROOT / "dz/proc/test_indices.npy")
    assert not any(np.isin(row, si[sp[i]:sp[i+1]]).any() for i, row in enumerate(array))
    mapped = {}
    read_csv(sub / "submission_val0.22786815_paired_taste.csv", p, playlists, mapped)
    read_csv(sub / "submission_experimental_val0.22792757_joint_tower.csv", j, playlists, mapped)
    extra = OUT / "extra_map.json"
    if extra.exists():
        for k, v in json.loads(extra.read_text(encoding="utf-8-sig")).items():
            assert mapped.setdefault(int(k), v) == v
    digest, missing = read_csv(path, array, playlists, mapped, True)
    assert len(set(mapped.values())) == len(mapped)
    changed = np.sum(p != array, axis=1)
    assert changed.max() == 1
    audit = {"rows": array.size, "playlists": len(playlists), "changed_playlists": int((changed > 0).sum()),
             "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "ordered_track_column_sha256":digest,
             "cross_file_lookup_missing_unique": sorted(missing), "track_count": len(np.unique(array))}
    remote = OUT / "experimental_csv_audit.json"
    if remote.exists():
        canonical = json.loads(remote.read_text(encoding="utf-8-sig"))
        assert audit["file_sha256"] == canonical["sha256"]
        assert audit["ordered_track_column_sha256"] == canonical["track_column_sha256"]
        assert hashlib.sha256((OUT / "test_ranks.npz").read_bytes()).hexdigest() == canonical["rank_sha256"]
        assert audit["rows"] == canonical["predictions"] and audit["track_count"] == canonical["unique_tracks"]
        assert canonical["duplicate_tracks"] == 0 and canonical["visible_seed_tracks"] == 0
        audit["matched_remote_catalog_render"] = True
    (OUT / "official_csv_audit.json").write_text(json.dumps(audit,indent=2))
    print(audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.csv:
        audit_csv(args.csv)
    else:
        score()
