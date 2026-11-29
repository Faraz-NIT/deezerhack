"""Verify track-triplet outputs against original local hidden tracks and R16 ranks."""

import argparse
import json
from pathlib import Path

import numpy as np


def audit(output, root):
    metrics = json.loads((output / "metrics.json").read_text())
    with np.load(root / "dz/proc/holdout.npz") as z:
        labels = dict(z)
    mix = np.array([702, 682, 710, 722, 3500, 684]) / 7000
    discount = 1 / np.log2(np.arange(2, 52))
    rng = np.random.default_rng(77483)
    report = {}
    for part, (lo, hi) in {
        "confirmation": (63500, 65000),
        "fixed": (0, 10000),
        "reserve": (65000, 70000),
    }.items():
        with np.load(output / f"{part}_ranks.npz") as z:
            arms = dict(z)
        with np.load(root / f"recsys25/semantic/{part}_ranks.npz") as z:
            np.testing.assert_array_equal(z["parent"], arms["parent"])
        rows = arms.pop("rows")
        np.testing.assert_array_equal(rows, np.arange(lo, hi))
        names = list(arms)
        vals = np.zeros((len(rows), len(arms), 2))
        swaps = np.zeros((len(arms), 2), int)
        for i, row in enumerate(rows):
            hp = labels["hid_ptr"][row : row + 2]
            sp = labels["seed_ptr"][row : row + 2]
            truth = set(labels["hid_idx"][slice(*hp)])
            seed = set(labels["seed_idx"][slice(*sp)])
            base = set(arms["parent"][i])
            for j, name in enumerate(names):
                ids = arms[name][i]
                items = set(ids)
                assert (
                    len(items) == 50
                    and not (items & seed)
                    and ids.min() >= 0
                    and ids.max() < 8249131
                )
                hit = np.array([s in truth for s in ids], bool)
                vals[i, j, :] = [
                    hit @ discount / discount[: min(50, len(truth))].sum(),
                    hit.sum() / len(truth),
                ]
                swaps[j] += [len((items - base) & truth), len((base - items) & truth)]
        mean = np.zeros((len(names), 2))
        boot = np.zeros((1000, len(names), 2))
        scenario = labels["scenario"][rows]
        for s, weight in enumerate(mix):
            v = vals[scenario == s]
            mean += weight * v.mean(axis=0)
            for i in range(0, len(boot), 25):
                sample = rng.integers(0, len(v), size=(25, len(v)))
                boot[i : i + 25] += weight * v[sample].mean(axis=1)
        score = 2 * mean.prod(axis=-1) / mean.sum(axis=-1)
        boot = 2 * boot.prod(axis=-1) / boot.sum(axis=-1)
        proof = {}
        for j, name in enumerate(names):
            old = metrics[part][name]
            np.testing.assert_allclose(score[j], old["harmonic"], rtol=0, atol=1e-12)
            assert swaps[j].tolist() == [old["gained"], old["displaced"]]
            proof[name] = dict(
                score=score[j],
                delta=score[j] - score[0],
                hits=swaps[j].tolist(),
                paired95=np.quantile(boot[:, j] - boot[:, 0], [0.025, 0.975]).tolist(),
            )
        if "actual" in names:
            full, matched = "actual", "margins"
        elif "joint_forced" in names:
            full, matched = "joint_forced", "marginal_forced"
        elif "real" in names and "shuffle" in names:
            full, matched = "real", "shuffle"
        else:
            full, matched = "learned_forced", "uniform_forced"
        j, k = names.index(full), names.index(matched)
        proof[full + "_minus_" + matched] = dict(
            delta=score[j] - score[k],
            paired95=np.quantile(boot[:, j] - boot[:, k], [0.025, 0.975]).tolist(),
        )
        candidates = output / (part + "_candidates.npz")
        if candidates.exists():
            with np.load(candidates) as q:
                np.testing.assert_array_equal(rows, q["rows"])
                sz = (q["uniform"] >= 0).sum(1)
                gains = {}
                for method in ("learned", "uniform", "cf", "audio"):
                    pool = q[method]
                    np.testing.assert_array_equal((pool >= 0).sum(1), sz)
                    correct = np.zeros(len(rows))
                    recall = np.zeros(len(rows))
                    for j, row in enumerate(rows):
                        truth = set(
                            labels["hid_idx"][slice(*labels["hid_ptr"][row : row + 2])]
                        )
                        seed = set(
                            labels["seed_idx"][
                                slice(*labels["seed_ptr"][row : row + 2])
                            ]
                        )
                        vals = set(pool[j][pool[j] >= 0])
                        assert (
                            len(vals) == sz[j]
                            and not vals & seed
                            and not vals & set(arms["parent"][j])
                        )
                        correct[j] = len(vals & truth)
                        recall[j] = correct[j] / len(truth)
                    m = metrics[part]["retrieval"][method]
                    assert (
                        int(correct.sum()) == m["hits"]
                        and int(sz.sum()) == m["proposals"]
                    )
                    np.testing.assert_allclose(
                        recall.mean(), m["recall32"], rtol=0, atol=1e-12
                    )
                    gains[method] = recall
                for alternative in ("uniform", "cf"):
                    pairs = gains["learned"] - gains[alternative]
                    boot = np.concatenate(
                        [
                            pairs[rng.integers(len(rows), size=(25, len(rows)))].mean(1)
                            for _ in range(40)
                        ]
                    )
                    proof["retrieval_learned_minus_" + alternative] = dict(
                        mean=pairs.mean(),
                        paired95=np.quantile(boot, [0.025, 0.975]).tolist(),
                    )
        report[part] = proof
    (output / "independent_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print({p: v["locked"] for p, v in report.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--project", type=Path, required=True)
    args = p.parse_args()
    audit(args.out, args.project)
