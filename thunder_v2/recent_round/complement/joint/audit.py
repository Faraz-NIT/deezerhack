"""Score every saved list against original labels and a separately archived copy of R16."""

import argparse
import json
from pathlib import Path
import numpy as np


def main(run, root):
    expected = json.loads((run / "metrics.json").read_text())
    with np.load(root / "dz/proc/holdout.npz") as z:
        scene, hidden, hp, seeds, sp = [
            z[k] for k in ("scenario", "hid_idx", "hid_ptr", "seed_idx", "seed_ptr")
        ]
    mix = np.array([702, 682, 710, 722, 3500, 684]) / 7000
    disc = 1 / np.log2(np.arange(2, 52))
    out = {}
    for part, lo, hi in (
        ("confirmation", 63500, 65000),
        ("fixed", 0, 10000),
        ("reserve", 65000, 70000),
        ("replication", 76000, 80000),
    ):
        with np.load(run / (part + "_ranks.npz")) as z:
            rows = z["rows"]
            np.testing.assert_array_equal(rows, np.arange(lo, hi))
            ranks = {k: z[k] for k in z.files if k != "rows"}
        reference = (
            root / "native_cutoff_pairs/r16/separate_ranks.npz"
            if part == "replication"
            else root / "recsys25/title/seeded" / (part + "_ranks.npz")
        )
        with np.load(reference) as z:
            np.testing.assert_array_equal(
                ranks["parent"], z["parent"][np.searchsorted(z["rows"], rows)]
            )
        gold = [set(hidden[hp[i] : hp[i + 1]].tolist()) for i in rows]
        visible = [set(seeds[sp[i] : sp[i + 1]].tolist()) for i in rows]
        parent = [set(v.tolist()) for v in ranks["parent"]]
        stats = {}
        summary = {}
        for arm, tracks in ranks.items():
            np.testing.assert_array_equal(
                tracks[scene[rows] == 0], ranks["parent"][scene[rows] == 0]
            )
            assert (
                tracks.min() >= 0
                and tracks.max() < 8249131
                and (np.diff(np.sort(tracks, axis=1), axis=1) > 0).all()
            )
            vals = []
            gained = lost = 0
            for j, t in enumerate(tracks):
                now = set(t.tolist())
                assert not now.intersection(visible[j])
                hit = np.array([s in gold[j] for s in t])
                vals.append(
                    [
                        hit @ disc / disc[: min(50, len(gold[j]))].sum(),
                        hit.sum() / len(gold[j]),
                    ]
                )
                gained += len((now - parent[j]) & gold[j])
                lost += len((parent[j] - now) & gold[j])
            vals = np.array(vals)
            n, r = mix @ np.stack([vals[scene[rows] == g].mean(0) for g in range(6)])
            harmonic = 2 * n * r / (n + r)
            em = expected[part][arm]
            assert (
                abs(em["harmonic"] - harmonic) < 1e-12
                and gained == em["gained"]
                and lost == em["displaced"]
            )
            stats[arm] = vals
            summary[arm] = dict(
                harmonic=float(harmonic),
                ndcg=float(n),
                recall=float(r),
                gained=gained,
                displaced=lost,
            )
        rng = np.random.default_rng(4559)
        arms = list(ranks)
        boot = np.zeros((750, len(arms), 2))
        for g in range(6):
            idx = np.flatnonzero(scene[rows] == g)
            for i in range(0, 750, 50):
                sample = rng.choice(idx, (50, len(idx)))
                for a, arm in enumerate(arms):
                    boot[i : i + 50, a, :] += mix[g] * stats[arm][sample].mean(1)
        harmonic = 2 * boot.prod(2) / boot.sum(2)
        for arm, base in (
            ("context_locked", "parent"),
            ("item_locked", "parent"),
            ("context_locked", "item_matched"),
            ("context_active", "item_active"),
        ):
            summary[arm]["paired_delta_vs_" + base] = np.quantile(
                harmonic[:, arms.index(arm)] - harmonic[:, arms.index(base)],
                [0.025, 0.975],
            ).tolist()
        out[part] = summary
    (run / "independent_audit.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--root", type=Path, required=True)
    args = cli.parse_args()
    main(args.run, args.root)
