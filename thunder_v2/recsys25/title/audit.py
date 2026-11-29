"""Verify single-scenario ranks independently against the original hidden tracks."""

import argparse
import json
from pathlib import Path

import numpy as np


def run(folder, holdout):
    with np.load(holdout) as h:
        scene, ptr, hidden, sp, seeds = (
            h[k] for k in ("scenario", "hid_ptr", "hid_idx", "seed_ptr", "seed_idx")
        )
    result = {}
    expected = json.loads((folder / "metrics.json").read_text())
    target = expected.get("target_scenario", 0)
    rng = np.random.default_rng(2945)
    discounts = 1 / np.log2(np.arange(2, 52))
    weights = np.array([702, 682, 710, 722, 3500, 684]) / 7000
    for split, roster in (
        ("confirmation", np.arange(63500, 65000)),
        ("fixed", np.arange(10000)),
        ("reserve", np.arange(65000, 70000)),
    ):
        with np.load(folder / f"{split}_ranks.npz") as z:
            rows = z["rows"]
            if not np.array_equal(rows, roster):
                raise ValueError(f"Wrong {split} roster")
            cols = {k: z[k] for k in z.files if k != "rows"}
        result[split] = {}
        stats = {}
        for k, ranks in cols.items():
            assert np.array_equal(
                ranks[scene[rows] != target], cols["parent"][scene[rows] != target]
            )
            if (
                ranks.min() < 0
                or ranks.max() >= 8249131
                or np.any(np.diff(np.sort(ranks), axis=1) == 0)
            ):
                raise ValueError("Duplicate or outside catalog")
            added = lost = slots = 0
            vals = []
            for j, i in enumerate(rows):
                truth = set(hidden[ptr[i] : ptr[i + 1]])
                old, new = set(cols["parent"][j]), set(ranks[j])
                assert not (new & set(seeds[sp[i] : sp[i + 1]]))
                added += len((new - old) & truth)
                lost += len((old - new) & truth)
                slots += len(new - old)
                mask = np.fromiter((v in truth for v in ranks[j]), bool)
                vals.append(
                    (
                        mask @ discounts / discounts[: min(len(truth), 50)].sum(),
                        mask.sum() / len(truth),
                    )
                )
            vals = np.asarray(vals)
            stats[k] = vals
            avg = weights @ np.stack(
                [vals[scene[rows] == s].mean(axis=0) for s in range(6)]
            )
            score = 2 * avg.prod() / avg.sum()
            v = expected[split][k]
            if "admission" in v:
                v = v["admission"]
            assert (
                v["added"] == added
                and v["displaced"] == lost
                and v["membership_slots"] == slots
                and abs(v["overall"]["harmonic"] - score) < 1e-12
            )
            scenario_means = vals[scene[rows] == target].mean(axis=0)
            if "scenario" in v:
                np.testing.assert_allclose(
                    scenario_means, [v["scenario"]["ndcg"], v["scenario"]["recall"]], rtol=0, atol=1e-12
                )
            result[split][k] = dict(
                harmonic=float(score),
                scenario_ndcg=float(scenario_means[0]),
                scenario_recall=float(scenario_means[1]),
                gained=added,
                displaced=lost,
            )
        if "frozen_locked" in cols:
            arms = ("locked", "frozen_locked", "topic_025")
        elif "locked" in cols:
            arms = ("locked", "delta_075")
        else:
            arms = ("adapted", "frozen")
        comparisons = [(arm, "parent") for arm in arms]
        if "frozen_matched" in cols:
            comparisons.append(("locked", "frozen_matched"))
        if "topic_025" in cols and "frozen_025" in cols:
            comparisons.append(("topic_025", "frozen_025"))
        for arm, reference in comparisons:
            boot = np.zeros((500, 2, 2))
            for s in range(6):
                idx = np.flatnonzero(scene[rows] == s)
                for j in range(0, 500, 50):
                    q = rng.choice(idx, size=(50, len(idx)))
                    for t, k in enumerate((reference, arm)):
                        boot[j : j + 50, t, :] += weights[s] * stats[k][q].mean(axis=1)
            harm = 2 * boot.prod(2) / boot.sum(2)
            label = "paired_95_harmonic_delta" if reference == "parent" else "paired_95_delta_vs_frozen_at_same_strength"
            result[split][arm][label] = np.quantile(
                harm[:, 1] - harm[:, 0], [0.025, 0.975]
            ).tolist()
    (folder / "independent_audit.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, required=True)
    cli.add_argument("--holdout", type=Path, required=True)
    args = cli.parse_args()
    run(args.folder, args.holdout)
