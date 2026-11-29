"""Check full-catalog retrieved tracks, conditional coverage and published ranking metrics."""

import argparse
import json
from pathlib import Path

import numpy as np


def audit(run, root):
    with np.load(root / "dz/proc/holdout.npz") as z:
        sc, h, hp, seeds, sp = [
            z[k] for k in ("scenario", "hid_idx", "hid_ptr", "seed_idx", "seed_ptr")
        ]
        alias = z["pl"]
    donors = np.load(run / "donors.npy")
    assert (
        len(np.unique(donors)) == len(donors) and not np.intersect1d(donors, alias).size
    )
    discount = 1 / np.log2(np.arange(2, 52))
    mass = np.asarray([702, 682, 710, 722, 3500, 684]) / 7000
    expected = json.loads((run / "metrics.json").read_text())
    report = {"unique_donors": len(donors)}
    for part, lo, hi in (
        ("confirmation", 63500, 65000),
        ("fixed", 0, 10000),
        ("reserve", 65000, 70000),
    ):
        with np.load(run / (part + "_ranks.npz")) as z:
            rows = z["rows"]
            np.testing.assert_array_equal(rows, np.arange(lo, hi))
            ranks = {k: z[k] for k in z.files if k != "rows"}
        with np.load(root / "recsys25/title/seeded" / (part + "_ranks.npz")) as z:
            np.testing.assert_array_equal(z["parent"], ranks["parent"])
        with np.load(run / (part + "_offers.npz")) as z:
            np.testing.assert_array_equal(rows, z["rows"])
            sources = {k: z[k] for k in z.files if k != "rows"}
        gold = [set(h[hp[r] : hp[r + 1]].tolist()) for r in rows]
        visible = [set(seeds[sp[r] : sp[r + 1]].tolist()) for r in rows]
        active = sources["native"][:, 0] >= 0
        if not (
            (sc[rows][~active] == 0)
            | np.array([not any(0 <= s < 8249131 for s in v) for v in visible])[~active]
        ).all():
            raise ValueError("Eligible seeded queries omitted")
        scores = {}
        stat = {}
        for arm, tracks in ranks.items():
            assert (
                tracks.min() >= 0
                and tracks.max() < 8249131
                and (np.diff(np.sort(tracks, axis=1), axis=1) > 0).all()
            )
            np.testing.assert_array_equal(tracks[~active], ranks["parent"][~active])
            vals = []
            gained = lost = 0
            for j, t in enumerate(tracks):
                hit = np.array([int(s) in gold[j] for s in t])
                now = set(t.tolist())
                was = set(ranks["parent"][j].tolist())
                assert not (now & visible[j])
                vals.append(
                    (
                        hit @ discount / discount[: min(50, len(gold[j]))].sum(),
                        hit.sum() / len(gold[j]),
                    )
                )
                gained += len((now - was) & gold[j])
                lost += len((was - now) & gold[j])
            stat[arm] = np.array(vals)
            avg = mass @ np.stack([stat[arm][sc[rows] == s].mean(0) for s in range(6)])
            score = 2 * avg.prod() / avg.sum()
            e = expected[part]["score"][arm]
            assert (
                abs(score - e["harmonic"]) < 1e-12
                and gained == e["gained"]
                and lost == e["displaced"]
            )
            scores[arm] = {
                "harmonic": float(score),
                "gained": gained,
                "displaced": lost,
            }
        per_source = {}
        eligible = np.flatnonzero(active)
        missing = np.array([len(gold[j] - set(sources["native"][j])) for j in eligible])
        novel = {}
        for arm, offers in sources.items():
            tracks = offers[active]
            assert (
                tracks.min() >= 0
                and tracks.max() < 8249131
                and (np.diff(np.sort(tracks, axis=1), axis=1) > 0).all()
            )
            hits = []
            outside = []
            for j in np.flatnonzero(active):
                candidate = set(offers[j].tolist())
                assert not (candidate & visible[j])
                hit = candidate & gold[j]
                hits.append(len(hit) / len(gold[j]))
                outside.append(len(hit - set(sources["native"][j].tolist())))
            assert (
                abs(np.mean(hits) - expected[part]["candidates"][arm]["recall120"])
                < 1e-12
            )
            assert (
                sum(outside)
                == expected[part]["candidates"][arm]["correct_outside_native"]
            )
            valid_scene = sc[rows][active]
            novel[arm] = np.array(outside)
            per_source[arm] = {
                "recall120": float(np.mean(hits)),
                "native_missed_count": int(missing.sum()),
                "native_missed_recovered": int(sum(outside)),
                "share_of_native_misses_recovered": float(
                    sum(outside) / max(missing.sum(), 1)
                ),
                "by_seeded_scenario": {
                    str(s): {
                        "n": int(np.sum(valid_scene == s)),
                        "recall120": float(np.mean(np.array(hits)[valid_scene == s])),
                        "correct_outside_native120": int(
                            np.sum(np.array(outside)[valid_scene == s])
                        ),
                    }
                    for s in range(1, 6)
                },
            }
        combined_difference = novel["decorrelated"] - novel["ordinary"]
        solo_difference = novel["decorrelated_solo"] - novel["ordinary_solo"]
        per_source["specialist_comparison"] = dict(
            extra_native_misses_recovered_in_combined_retrieval=int(
                combined_difference.sum()
            ),
            extra_native_misses_recovered_in_specialist_only_retrieval=int(
                solo_difference.sum()
            ),
            ordinary_and_decorrelated_combined_candidate_overlap=float(
                np.mean(
                    [
                        len(
                            set(sources["decorrelated"][j])
                            & set(sources["ordinary"][j])
                        )
                        for j in eligible
                    ]
                )
            ),
        )
        rng = np.random.default_rng(7043)
        arms = list(ranks)
        bootstrap = np.zeros((500, len(arms), 2))
        for s in range(6):
            idx = np.flatnonzero(sc[rows] == s)
            for lo in range(0, len(bootstrap), 50):
                sampled = rng.choice(idx, (50, len(idx)))
                for i, arm in enumerate(arms):
                    bootstrap[lo : lo + 50, i] += mass[s] * stat[arm][sampled].mean(
                        axis=1
                    )
        harm = 2 * bootstrap.prod(2) / bootstrap.sum(2)
        for arm, baseline in (
            ("decorrelated_locked", "parent"),
            ("ordinary_locked", "parent"),
            ("decorrelated_active", "parent"),
            ("decorrelated_locked", "ordinary_matched"),
            ("decorrelated_active", "ordinary_active"),
        ):
            scores[arm]["delta_vs_" + baseline] = np.quantile(
                harm[:, arms.index(arm)] - harm[:, arms.index(baseline)], [0.025, 0.975]
            ).tolist()
        report[part] = {"score": scores, "retrieval": per_source}
    (run / "independent_audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--root", type=Path, required=True)
    args = cli.parse_args()
    audit(args.run, args.root)
