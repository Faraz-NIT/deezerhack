"""Replay the retrieval and R16 metrics against original visible masks and hidden tracks."""

import argparse
import json
from pathlib import Path

import numpy as np

MIX = np.array([702, 682, 710, 722, 3500, 684]) / 7000
DISCOUNT = 1 / np.log2(np.arange(2, 52))
NORM = np.r_[0, np.cumsum(DISCOUNT)]

def harmonic(t):
    return 2 * t[..., 0] * t[..., 1] / (t[..., 0] + t[..., 1])


def audit(args):
    with np.load(args.holdout) as z:
        h = dict(z)
    recipe = json.loads((args.run / "metrics.json").read_text())
    donors = np.load(args.run / "fit_donors.npy")
    assert len(donors) == len(np.unique(donors)) == 32768
    assert not np.intersect1d(donors, h["pl"]).size
    out = {}
    rng = np.random.default_rng(43573)
    for role in ("selection", "confirmation", "fixed", "reserve"):
        with np.load(args.run / f"{role}_ranks.npz") as z:
            data = dict(z)
        rows = data["rows"]
        roster = {
            "selection": (62000, 63500),
            "confirmation": (63500, 65000),
            "fixed": (0, 10000),
            "reserve": (65000, 70000),
        }[role]
        assert np.array_equal(rows, np.arange(*roster))
        baseline = data["parent"]
        names = [
            "parent",
            "locked",
            "conditional_fixed",
            "static_fixed",
            "static_matched",
        ]
        summary = {}
        detail = np.zeros((len(rows), len(names), 2))
        count = np.zeros((len(names), 2), int)
        retrieval = np.zeros((len(rows), 2))
        rcount = [0, 0]
        present = np.zeros(len(rows), bool)
        for j, i in enumerate(rows):
            seed = set(h["seed_idx"][h["seed_ptr"][i] : h["seed_ptr"][i + 1]].tolist())
            target = h["hid_idx"][h["hid_ptr"][i] : h["hid_ptr"][i + 1]]
            hidden = set(target.tolist())
            assert len(hidden) == len(target)
            ref = set(baseline[j])
            for a, name in enumerate(names):
                rank = data[name][j]
                got = set(rank)
                assert (
                    len(got) == 50
                    and not (got & seed)
                    and rank.min() >= 0
                    and rank.max() < 8249131
                )
                assert np.array_equal(rank[:40], baseline[j, :40])
                hits = np.isin(rank, target)
                detail[j, a] = [
                    hits @ DISCOUNT / NORM[min(50, len(target))],
                    hits.sum() / len(target),
                ]
                count[a] += [len((got - ref) & hidden), len((ref - got) & hidden)]
            s0, s1 = data["static_offers"][j], data["conditional_offers"][j]
            if s0[0] < 0:
                assert np.all(s0 == -1) and np.all(s1 == -1)
                continue
            present[j] = True
            for a, source in enumerate((s0, s1)):
                offered = set(source)
                assert (
                    len(offered) == 120
                    and source.min() >= 0
                    and source.max() < 8249131
                    and not (offered & seed)
                )
                retrieval[j, a] = len(hidden & offered) / len(hidden)
                rcount[a] += len((offered - set((s1, s0)[a])) & hidden)
        scans = h["scenario"][rows]
        val = np.einsum(
            "s,sak->ak",
            MIX,
            np.stack([detail[scans == s].mean(axis=0) for s in range(6)]),
        )
        boot = np.zeros((1000, len(names), 2))
        for s in range(6):
            chunk = detail[scans == s]
            for start in range(0, 1000, 40):
                sample = rng.integers(len(chunk), size=(40, len(chunk)))
                boot[start : start + 40] += MIX[s] * chunk[sample].mean(axis=1)
        metrics = harmonic(val)
        bh = harmonic(boot)
        for a, k in enumerate(names):
            expected = recipe[role][k]
            assert abs(metrics[a] - expected["harmonic"]) < 1e-12
            assert (count[a] == [expected["gained"], expected["displaced"]]).all()
            summary[k] = dict(
                score=metrics[a],
                delta=metrics[a] - metrics[0],
                correct_added=int(count[a, 0]),
                correct_displaced=int(count[a, 1]),
                paired95=np.quantile(bh[:, a] - bh[:, 0], [0.025, 0.975]).tolist(),
            )
        delta = (retrieval[:, 1] - retrieval[:, 0])[present]
        ci = [
            np.mean(delta[rng.integers(len(delta), size=len(delta))])
            for _ in range(1000)
        ]
        for a, n in enumerate(("static", "conditional")):
            assert (
                abs(
                    retrieval[present, a].mean()
                    - recipe[role]["sources"][n]["recall120"]
                )
                < 1e-12
            )
        summary["candidate_coverage"] = dict(
            seed_playlists=int(present.sum()),
            static_unique_hits=int(rcount[0]),
            conditional_unique_hits=int(rcount[1]),
            conditional_minus_static_recall120=delta.mean(),
            paired95=np.quantile(ci, [0.025, 0.975]).tolist(),
        )
        out[role] = summary
    (args.run / "independent_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["fixed"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--holdout", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    audit(p.parse_args())
