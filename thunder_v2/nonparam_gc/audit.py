"""Re-score the learned base and R16 against original hidden tracks, with paired intervals."""

import argparse
import json
from pathlib import Path

import numpy as np


MIX = np.array([702, 682, 710, 722, 3500, 684]) / 7000
DISCOUNT = 1 / np.log2(2 + np.arange(50))
IDCG = np.r_[0.0, DISCOUNT.cumsum()]
SCORE_PAIRS = {
    "graph_vs_base": ("native_head", "graph_head"),
    "locked_vs_r16": ("parent", "locked"),
    "prespecified_movement_vs_r16": ("parent", "joint"),
    "original_anchor_025_vs_r16": ("parent", "anchored"),
}


def harmonic(a):
    return 2 * a[..., 0] * a[..., 1] / a.sum(axis=-1)


def compare(scenario, obs):
    rng = np.random.default_rng(45751)
    boot = np.zeros((1800, 2, 2))
    means = np.zeros((2, 2))
    for i, w in enumerate(MIX):
        x = obs[scenario == i]
        means += w * x.mean(axis=0)
        for j in range(0, len(boot), 50):
            boot[j : j + 50] += w * x[rng.integers(len(x), size=(50, len(x)))].mean(
                axis=1
            )
    delta = np.diff(harmonic(boot), axis=1)[:, 0]
    return {
        "harmonics": harmonic(means).tolist(),
        "delta_harmonic": float(np.diff(harmonic(means))[0]),
        "delta_harmonic_95": np.quantile(delta, [0.025, 0.975]).tolist(),
        "recalls": means[:, 1].tolist(),
        "delta_recall_95": np.quantile(
            boot[:, 1, 1] - boot[:, 0, 1], [0.025, 0.975]
        ).tolist(),
    }


def run(args):
    out = args.out
    with np.load(args.holdout) as data:
        sc, sp, sx, hp, hx = (
            data[key]
            for key in ("scenario", "seed_ptr", "seed_idx", "hid_ptr", "hid_idx")
        )
    report = json.loads((out / "metrics.json").read_text())
    audit = {}
    for role in ("confirmation", "fixed", "reserve"):
        with np.load(out / (role + "_ranks.npz")) as f:
            rows = f["rows"]
            all_ranks = {k: f[k] for k in f.files if k != "rows"}
        expected = {
            "confirmation": (63500, 65000),
            "fixed": (0, 10000),
            "reserve": (65000, 70000),
        }[role]
        if not np.array_equal(rows, np.arange(*expected)):
            raise ValueError(f"Roster mismatch for {role}")
        values = {k: np.empty((len(rows), 2)) for k in all_ranks}
        counts = {k: np.zeros((6, 4), np.int64) for k in SCORE_PAIRS}
        for j, r in enumerate(rows):
            truth = set(hx[hp[r] : hp[r + 1]])
            visible = set(sx[sp[r] : sp[r + 1]])
            sets = {}
            for k, a in all_ranks.items():
                ranked = a[j]
                songs = set(ranked)
                if (
                    len(songs) != 50
                    or songs & visible
                    or min(songs) < 0
                    or max(songs) >= 8_249_131
                ):
                    raise ValueError((role, r, k))
                hits = np.array([s in truth for s in ranked])
                values[k][j] = [
                    hits @ DISCOUNT / IDCG[min(len(truth), 50)],
                    hits.sum() / len(truth),
                ]
                sets[k] = songs
            for k, (old, new) in SCORE_PAIRS.items():
                extra = sets[new] - sets[old]
                counts[k][sc[r]] += [
                    len(extra & truth),
                    len((sets[old] - sets[new]) & truth),
                    len(extra),
                    bool(extra),
                ]
        audit[role] = {}
        ref = {
            "graph_vs_base": "base_joint_prob",
            "locked_vs_r16": "locked",
            "prespecified_movement_vs_r16": "joint_diagnostic",
            "original_anchor_025_vs_r16": "anchored_025",
        }
        for k, (old, new) in SCORE_PAIRS.items():
            arr = np.stack([values[old], values[new]], axis=1)
            result = compare(sc[rows], arr)
            check = report[role][ref[k]]
            if abs(result["harmonics"][1] - check["harmonic"]) > 1e-10:
                raise ValueError(f"Independent harmonic mismatch {role}/{k}")
            total = counts[k].sum(axis=0).tolist()
            if total != [
                check[s]
                for s in (
                    "correct_added",
                    "correct_displaced",
                    "membership_slots",
                    "changed_playlists",
                )
            ]:
                raise ValueError(f"Independent membership mismatch {role}/{k}")
            result["added_displaced_slots_changed"] = total
            result["scenario_counts"] = counts[k].tolist()
            audit[role][k] = result
    (out / "independent_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    for role, arms in audit.items():
        print(
            role,
            [
                (
                    k,
                    v["delta_harmonic"],
                    v["delta_harmonic_95"],
                    v["added_displaced_slots_changed"],
                )
                for k, v in arms.items()
            ],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument(
        "--holdout",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "dz/proc/holdout.npz",
    )
    run(p.parse_args())
