"""Independently audit fresh donor rosters, membership gains, and held-out recall."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np


ROOT = Path.home() / "dz"
OUT = Path("/dev/shm/deezer_artist_album_choice")


def main():
    report = json.loads((OUT / "metrics.json").read_text())
    assert (
        sha256((OUT / "artist_album.ubj").read_bytes()).hexdigest()
        == report["model_sha256"]
    )
    with np.load(OUT / "rosters.npz") as f:
        counts, fit, val, test = (
            f[k] for k in ("counts", "fit", "tuning", "independent")
        )
    all_rows = np.r_[counts, fit, val, test]
    assert len(np.unique(all_rows)) == len(all_rows) == 186000
    with np.load(ROOT / "proc/holdout.npz") as f:
        h = {
            name: f[name]
            for name in ("pl", "seed_ptr", "seed_idx", "hid_idx", "hid_ptr")
        }
    assert not np.intersect1d(h["pl"], all_rows).size
    assert (
        sha256(all_rows.astype("<i8").tobytes()).hexdigest()
        == report["training"]["roster_sha256"]
    )
    ptr = np.load(ROOT / "proc/train_indptr.npy", mmap_mode="r")
    songs = np.load(ROOT / "proc/train_indices.npy", mmap_mode="r")
    records = {}
    for part in ("independent", "fixed", "reserve"):
        with np.load(OUT / (part + ".npz")) as z:
            rows = z["rows"]
            left = z["popularity"]
            right = z[f"trees_{report['selected_trees']}"]
        values = []
        added = []
        outside = []
        all_hits = []
        if part == "independent":
            assert np.array_equal(rows, test)
        else:
            with np.load(
                Path("/dev/shm/dz-paired-taste-r16/results") / (part + "_ranks.npz")
            ) as z:
                assert np.array_equal(rows, z["rows"])
                parent = z["late"]
        for j, row in enumerate(rows):
            if part == "independent":
                raw = songs[ptr[row] : ptr[row + 1]]
                gen = np.random.default_rng([int(row), 7310841])
                proportions = np.array([682, 710, 722, 3500, 684], float)
                scenario = gen.choice(5, p=proportions / proportions.sum())
                k = (1, 5, 10, 10, 25)[scenario]
                if len(raw) <= k:
                    scenario = 3 if len(raw) > 10 else 1 if len(raw) > 5 else 0
                    k = (1, 5, 10, 10, 25)[scenario]
                seeds = set(
                    (
                        raw[np.sort(gen.choice(len(raw), k, replace=False))]
                        if scenario == 4
                        else raw[:k]
                    ).tolist()
                )
                hidden = set(raw.tolist()) - seeds
            else:
                a, b = h["seed_ptr"][row : row + 2]
                seeds = set(h["seed_idx"][a:b].tolist())
                a, b = h["hid_ptr"][row : row + 2]
                hidden = set(h["hid_idx"][a:b].tolist())
            if not seeds or not hidden:
                continue
            metrics = []
            matches = []
            for ranks in (left[j], right[j]):
                valid = ranks[ranks >= 0]
                assert len(np.unique(valid)) == len(valid) and not seeds.intersection(
                    valid.tolist()
                )
                assert (valid < 8249131).all()
                h50 = set(valid[:50].tolist()) & hidden
                h100 = set(valid.tolist()) & hidden
                metrics.extend([len(h50) / len(hidden), len(h100) / len(hidden)])
                matches.append((h50, h100))
            values.append([*metrics, len(hidden)])
            added.append(
                [len(matches[1][i] - matches[0][i]) for i in (0, 1)]
                + [len(matches[0][i] - matches[1][i]) for i in (0, 1)]
            )
            all_hits.append([len(matches[0][1]), len(matches[1][1])])
            if part != "independent":
                native = set(parent[j].tolist())
                outside.append(
                    [len(matches[0][1] - native), len(matches[1][1] - native)]
                )
        arr = np.asarray(values)
        long = arr[:, 4] > 50
        entry = report["untouched_donors" if part == "independent" else part]
        for i, name in enumerate(("popularity", f"trees_{report['selected_trees']}")):
            for ix, key in ((0, "recall50"), (1, "recall100")):
                assert abs(arr[:, 2 * i + ix].mean() - entry[name][key]) < 1e-12
                assert (
                    abs(arr[long, 2 * i + ix].mean() - entry[name]["long_" + key])
                    < 1e-12
                )
        rng = np.random.default_rng(21761)
        delta = arr[:, 2:4] - arr[:, :2]
        draws = np.stack(
            [
                delta[rng.integers(len(delta), size=len(delta))].mean(axis=0)
                for _ in range(600)
            ]
        )
        rec = dict(
            evaluated=len(arr),
            long_count=int(long.sum()),
            paired_delta95=np.quantile(draws, [0.025, 0.975], axis=0).T.tolist(),
            at50_recovered=int(np.sum(added, axis=0)[0]),
            at50_lost=int(np.sum(added, axis=0)[2]),
            at100_recovered=int(np.sum(added, axis=0)[1]),
            at100_lost=int(np.sum(added, axis=0)[3]),
        )
        if outside:
            rec["correct_hits_at100_absent_from_r16_top50"] = np.sum(
                outside, axis=0
            ).tolist()
            assert rec["correct_hits_at100_absent_from_r16_top50"] == [
                entry[name]["hits100_outside_parent"]
                for name in ("popularity", f"trees_{report['selected_trees']}")
            ]
        records[part] = rec
    (OUT / "independent_audit.json").write_text(json.dumps(records, indent=2))
    print(
        "Verified 186,000 disjoint raw identities, saved artifact and all three retrieval panels"
    )


if __name__ == "__main__":
    main()
