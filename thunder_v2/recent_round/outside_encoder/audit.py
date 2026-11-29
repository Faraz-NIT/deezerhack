"""Verify rankings and check all incoming IDs against actual source and v3 rosters."""

import argparse
import json
from pathlib import Path
import numpy as np


def main(args):
    expected = json.loads((args.run / "metrics.json").read_text())
    with np.load(args.holdout) as z:
        scene, hidden, hp, seeds, sp = [
            z[k] for k in ("scenario", "hid_idx", "hid_ptr", "seed_idx", "seed_ptr")
        ]
    orig = None if args.v3 is None else np.load(args.v3, mmap_mode="r")
    weights = np.array([702, 682, 710, 722, 3500, 684]) / 7000
    disc = 1 / np.log2(np.arange(2, 52))
    out = {"original_v3_checked": orig is not None}
    for s, lo, hi in (
        ("confirmation", 63500, 65000),
        ("fixed", 0, 10000),
        ("reserve", 65000, 70000),
        ("replication", 76000, 80000),
    ):
        with np.load(args.sources / (s + ".npz")) as z:
            rows = z["rows"]
            proposals = np.concatenate([z[k] for k in z.files if k != "rows"], axis=1)
        with np.load(args.run / (s + "_ranks.npz")) as z:
            np.testing.assert_array_equal(z["rows"], rows)
            ranks = {k: z[k] for k in z.files if k != "rows"}
        if not np.all((rows >= lo) & (rows < hi)):
            raise ValueError("Incorrect reporting roster")
        parent = ranks["parent"]
        truth = [set(hidden[hp[r] : hp[r + 1]]) for r in rows]
        raw_scene = scene[rows]
        stats = {}
        summary = {}
        for k, track in ranks.items():
            assert (
                track.min() >= 0
                and track.max() < 8249131
                and (np.diff(np.sort(track, axis=1), axis=1) > 0).all()
            )
            changed = track != parent
            assert not changed[:, :38].any() and (changed.sum(1) <= 4).all()
            gained = lost = 0
            vals = []
            for j, r in enumerate(rows):
                t = track[j]
                mask = changed[j]
                assert not set(t) & set(seeds[sp[r] : sp[r + 1]])
                if mask.any():
                    incoming = t[mask]
                    assert not np.isin(incoming, parent[j]).any()
                    assert np.isin(incoming, proposals[j]).all()
                    if orig is not None:
                        assert not np.isin(incoming, orig[r]).any()
                    gained += len(set(incoming) & truth[j])
                    lost += len(set(parent[j, mask]) & truth[j])
                hits = np.array([int(i) in truth[j] for i in t])
                vals.append(
                    [
                        hits @ disc / disc[: min(len(truth[j]), 50)].sum(),
                        hits.sum() / len(truth[j]),
                    ]
                )
            stats[k] = np.array(vals)
            n, recall = weights @ np.stack(
                [stats[k][raw_scene == g].mean(0) for g in range(6)]
            )
            score = 2 * n * recall / (n + recall)
            expected_row = expected[s][k]
            assert (
                gained == expected_row["gained"]
                and lost == expected_row["displaced"]
                and abs(score - expected_row["harmonic"]) < 1e-12
            )
            assert changed.sum() == expected_row["slots"]
            summary[k] = dict(
                harmonic=float(score),
                gained=gained,
                displaced=lost,
                changed_slots=int(changed.sum()),
            )
        rng = np.random.default_rng(60273)
        keys = list(ranks)
        boot = np.zeros((600, len(keys), 2))
        for g in range(6):
            ix = np.flatnonzero(raw_scene == g)
            for b in range(0, 600, 50):
                take = rng.choice(ix, (50, len(ix)))
                for j, k in enumerate(keys):
                    boot[b : b + 50, j] += weights[g] * stats[k][take].mean(1)
        H = 2 * boot.prod(2) / boot.sum(2)
        for a, b in (
            ("real_locked", "parent"),
            ("real_locked", "missing_matched"),
            ("real_active", "parent"),
            ("real_active", "missing_active"),
        ):
            summary[a]["delta_vs_" + b] = np.quantile(
                H[:, keys.index(a)] - H[:, keys.index(b)], [0.025, 0.975]
            ).tolist()
        out[s] = summary
    (
        args.run
        / (
            "independent_full_audit.json"
            if orig is not None
            else "independent_audit.json"
        )
    ).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("--run", type=Path, required=True)
    q.add_argument("--v3", type=Path)
    q.add_argument("--holdout", type=Path, required=True)
    q.add_argument("--sources", type=Path, required=True)
    main(q.parse_args())
