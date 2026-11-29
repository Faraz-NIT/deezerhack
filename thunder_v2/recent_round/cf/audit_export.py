"""Check frozen source exports and measure overlap on pre-existing reporting panels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def audit(args):
    manifest = json.loads((args.sources / "manifest.json").read_text())
    outside = json.loads((args.outside / "metrics.json").read_text())
    triggers = json.loads((args.triggers / "metrics.json").read_text())
    with np.load(args.holdout) as z:
        sp, seeds, hp, truth = (
            z[k] for k in ("seed_ptr", "seed_idx", "hid_ptr", "hid_idx")
        )
    rosters = {
        "fit": np.r_[np.arange(60000, 62000), np.arange(73000, 76000)],
        "select": np.arange(62000, 63500),
        "confirmation": np.arange(63500, 65000),
        "fixed": np.arange(10000),
        "reserve": np.arange(65000, 70000),
        "replication": np.arange(76000, 80000),
    }
    report = {}
    methods = ("pair", "marginal", "learned", "uniform")
    for part, expected in rosters.items():
        path = args.sources / (part + ".npz")
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == manifest["panels"][part]["sha256"]
        )
        with np.load(path) as z:
            np.testing.assert_array_equal(z["rows"], expected)
            banks = {k: z[k] for k in methods}
        result = dict(
            rows=len(expected),
            proposals={k: int((a >= 0).sum()) for k, a in banks.items()},
        )
        assert result["proposals"] == manifest["panels"][part]["proposals"]
        if part in ("confirmation", "fixed", "reserve"):
            counts = {k: 0 for k in methods}
            diagnostics = {
                k: 0
                for k in (
                    "any_source",
                    "pair_only_vs_learned",
                    "learned_only_vs_pair",
                    "pair_learned_both",
                    "enhanced_only_vs_controls",
                    "controls_only_vs_enhanced",
                )
            }
            for j, r in enumerate(expected):
                seen = set(seeds[sp[r] : sp[r + 1]])
                hidden = set(truth[hp[r] : hp[r + 1]])
                h = {}
                for k, bank in banks.items():
                    row = bank[j]
                    good = row[row >= 0]
                    assert not (set(good) & seen) and len(set(good)) == len(good)
                    h[k] = set(good) & hidden
                    counts[k] += len(h[k])
                a, b = h["pair"], h["learned"]
                enhanced = a | b
                controls = h["marginal"] | h["uniform"]
                diagnostics["any_source"] += len(enhanced | controls)
                diagnostics["pair_only_vs_learned"] += len(a - b)
                diagnostics["learned_only_vs_pair"] += len(b - a)
                diagnostics["pair_learned_both"] += len(a & b)
                diagnostics["enhanced_only_vs_controls"] += len(enhanced - controls)
                diagnostics["controls_only_vs_enhanced"] += len(controls - enhanced)
            for k, ref in (("pair", "both_seeds"), ("marginal", "one_seed")):
                assert counts[k] == outside[part]["retrieval"][ref]["correct"]
            for k in ("learned", "uniform"):
                assert counts[k] == triggers[part]["retrieval"][k]["hits"]
            result.update(correct=counts, complementarity=diagnostics)
        report[part] = result
    (args.sources / "independent_audit.json").write_text(json.dumps(report, indent=2))
    print(
        {p: v["complementarity"] for p, v in report.items() if "complementarity" in v}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cf = Path(__file__).resolve().parent
    p.add_argument("--sources", type=Path, default=cf / "source_run")
    p.add_argument("--triggers", type=Path, default=cf / "trigger_run")
    p.add_argument("--outside", type=Path, default=cf / "outside_run")
    p.add_argument("--holdout", type=Path, default=Path.home() / "dz/proc/holdout.npz")
    audit(p.parse_args())
