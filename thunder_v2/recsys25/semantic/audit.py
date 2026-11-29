"""Independently recompute paired challenge scores for the learned-code controls."""

import argparse
import json
from pathlib import Path

import numpy as np


MIX = np.array([702, 682, 710, 722, 3500, 684]) / 7000


def harmonic(x):
    return 2 * x[..., 0] * x[..., 1] / x.sum(axis=-1)


def run(args):
    with np.load(args.holdout) as z:
        h = dict(z)
    orig = json.loads((args.run / "metrics.json").read_text())
    disc = 1 / np.log2(np.arange(2, 52))
    ideal = np.r_[0, disc.cumsum()]
    rng = np.random.default_rng(70014)
    proof = {}
    for role, lo, hi in (
        ("selection", 62000, 63500),
        ("confirmation", 63500, 65000),
        ("fixed", 0, 10000),
        ("reserve", 65000, 70000),
    ):
        with np.load(args.run / (role + "_ranks.npz")) as f:
            data = dict(f)
        rows = data.pop("rows")
        assert np.array_equal(rows, np.arange(lo, hi))
        names = list(data)
        assert names[0] == "parent"
        values = np.zeros((len(rows), len(names), 2))
        hits = np.zeros((len(names), 2), int)
        for j, i in enumerate(rows):
            seen = set(h["seed_idx"][h["seed_ptr"][i] : h["seed_ptr"][i + 1]])
            hidden = h["hid_idx"][h["hid_ptr"][i] : h["hid_ptr"][i + 1]]
            target = set(hidden)
            base = set(data["parent"][j])
            for a, name in enumerate(names):
                rank = data[name][j]
                r = set(rank)
                assert (
                    len(r) == 50
                    and not (r & seen)
                    and rank.min() >= 0
                    and rank.max() < 8249131
                )
                hit = np.isin(rank, hidden)
                values[j, a] = [
                    hit @ disc / ideal[min(50, len(target))],
                    hit.sum() / len(target),
                ]
                hits[a] += [len((r - base) & target), len((base - r) & target)]
        baseline = np.zeros((len(names), 2))
        boot = np.zeros((1000, len(names), 2))
        scenarios = h["scenario"][rows]
        for s, m in enumerate(MIX):
            part = values[scenarios == s]
            baseline += m * part.mean(axis=0)
            for k in range(0, 1000, 40):
                d = rng.integers(len(part), size=(40, len(part)))
                boot[k : k + 40] += m * part[d].mean(axis=1)
        baseline = harmonic(baseline)
        boot = harmonic(boot)
        out = {}
        for a, name in enumerate(names):
            expect = (
                orig[role]["scorer_on_r16_head"][name.removesuffix("_standalone")]
                if name.endswith("_standalone")
                else orig[role][name]
            )
            assert abs(expect["harmonic"] - baseline[a]) < 1e-12 and list(hits[a]) == [
                expect["gained"],
                expect["displaced"],
            ]
            out[name] = dict(
                score=baseline[a],
                gained=int(hits[a, 0]),
                displaced=int(hits[a, 1]),
                paired95=np.quantile(boot[:, a] - boot[:, 0], [0.025, 0.975]).tolist(),
            )
        a, b = (names.index(n + "_standalone") for n in ("semantic", "shuffled"))
        out["semantic_minus_shuffled_standalone"] = dict(
            delta=baseline[a] - baseline[b],
            paired95=np.quantile(boot[:, a] - boot[:, b], [0.025, 0.975]).tolist(),
        )
        proof[role] = out
    (args.run / "independent_audit.json").write_text(json.dumps(proof, indent=2) + "\n")
    print(
        proof["fixed"]["locked"], proof["fixed"]["semantic_minus_shuffled_standalone"]
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--holdout", type=Path, required=True)
    cli.add_argument("--run", type=Path, required=True)
    run(cli.parse_args())
