"""Audit original and modified top-50 membership against unique holdout truth."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


WEIGHTS = np.array([702, 682, 710, 722, 3500, 684]) / 7000
DISCOUNT = 1 / np.log2(np.arange(2, 52))
IDCG = np.r_[0.0, DISCOUNT.cumsum()]


def inspect(rows, scenario, hidden, seeds, systems):
    n = len(rows)
    counts = np.asarray([len(h) for h in hidden])
    long = counts > 50
    hits = {}
    metrics = {}
    for name, top in systems.items():
        if top.shape != (n, 50) or np.any(top < 0) or np.any(top >= 8_249_131):
            raise ValueError("Unexpected prediction shape or index")
        mask = np.empty_like(top, dtype=bool)
        for j, (pred, truth, observed) in enumerate(
            zip(top, hidden, seeds, strict=True)
        ):
            ordered = pred.tolist()
            if len(set(ordered)) != 50 or observed.intersection(ordered):
                raise ValueError("Ineligible predictions")
            mask[j] = [p in truth for p in ordered]
        hit = mask.sum(axis=1)
        recall = hit / counts
        ndcg = mask @ DISCOUNT / IDCG[counts.clip(max=50)]
        per = np.asarray(
            [
                [ndcg[scenario == k].mean(), recall[scenario == k].mean()]
                for k in range(6)
            ]
        )
        weighted_n, weighted_r = WEIGHTS @ per
        metrics[name] = dict(
            weighted_ndcg=weighted_n,
            weighted_recall=weighted_r,
            score=2 * weighted_n * weighted_r / (weighted_n + weighted_r),
            macro_recall=recall.mean(),
            hits=int(hit.sum()),
            long_playlists=int(long.sum()),
            long_macro_recall=recall[long].mean(),
            long_hits=int(hit[long].sum()),
            long_mean_hidden=counts[long].mean(),
            short_macro_recall=recall[~long].mean(),
        )
        hits[name] = hit
    comparisons = {}
    for base in ("r13", "r16"):
        if base not in systems:
            continue
        comparisons[base] = {}
        prev = systems[base]
        for arm, pred in systems.items():
            if arm == base:
                continue
            # Count replacements by playlist. The same catalog ID can contribute on multiple playlists.
            change = np.any(pred != prev, axis=1)
            delta = np.zeros((n, 3), dtype=np.int32)
            for i in np.flatnonzero(change):
                x = set(prev[i].tolist())
                y = set(pred[i].tolist())
                add = y - x
                remove = x - y
                delta[i] = len(add), len(add & hidden[i]), len(remove & hidden[i])
            if not np.array_equal(delta[:, 1] - delta[:, 2], hits[arm] - hits[base]):
                raise ValueError("Swap counts do not reconcile")

            def counts_for(mask):
                active = delta[mask]
                swaps, added, dropped = active.sum(axis=0)
                return dict(
                    changed_rankings=int(change[mask].sum()),
                    changed_membership=int((active[:, 0] > 0).sum()),
                    swaps=int(swaps),
                    correct_added=int(added),
                    correct_displaced=int(dropped),
                    net_hits=int(added - dropped),
                )

            comparisons[base][arm] = {
                "all": counts_for(np.ones(n, bool)),
                "over_50_hidden": counts_for(long),
            }
    return {"playlists": n, "metric": metrics, "changes": comparisons}


def main(root, subfolder):
    work = root / "native_cutoff_pairs"
    out = work / subfolder if subfolder else work
    report = json.loads((out / "metrics.json").read_text())
    if not subfolder:
        for key, val in report["training"]["arms"].items():
            if sha256((out / (key + ".pt")).read_bytes()).hexdigest() != val["sha256"]:
                raise ValueError("Training checkpoint checksum mismatch")
    with np.load(root / "dz/proc/holdout.npz") as f:
        hi, hp, si, sp, sc = (
            f[k] for k in ("hid_idx", "hid_ptr", "seed_idx", "seed_ptr", "scenario")
        )
    result = {}
    for part, expected in (
        ("fixed", [0, 10000]),
        ("reserve", [65000, 70000]),
        ("separate", [70000, 80000]),
    ):
        f = out / (part + "_ranks.npz")
        if not f.is_file():
            continue
        with np.load(f) as z:
            rows = z["rows"]
            systems = {k: z[k] for k in z if k not in ("rows", "parent")}
            systems[("r16" if subfolder else "r13")] = z["parent"]
        if not np.array_equal(rows, np.arange(*expected)):
            raise ValueError("Wrong holdout roster")
        if part == "separate":
            with np.load(out / "r13_separate_ranks.npz") as z:
                systems["r13"] = z["parent"]
        else:
            with np.load(
                root / "checkpoints/paired-taste-retrieval" / (part + "_ranks.npz")
            ) as z:
                if not np.array_equal(rows, z["rows"]):
                    raise ValueError("R16 row mismatch")
                for arm, k in (("r13", "native"), ("r16", "late")):
                    if arm in systems and not np.array_equal(systems[arm], z[k]):
                        raise ValueError("Deployed parent mismatch")
                    systems[arm] = z[k]
        hidden = [set(hi[hp[i] : hp[i + 1]].tolist()) for i in rows]
        seeds = [set(si[sp[i] : sp[i + 1]].tolist()) for i in rows]
        result[part] = inspect(rows, sc[rows], hidden, seeds, systems)
        for name, value in report[part].items():
            label = ("r16" if subfolder else "r13") if name == "parent" else name
            if abs(result[part]["metric"][label]["score"] - value["score"]) > 1e-12:
                raise ValueError("Independent held-out metric differs")
        if part == "separate":
            with np.load(out / "r13_separate_ranks.npz") as z:
                sources = {k: z[k] for k in z if k not in ("rows", "parent")}
            result["r13_separate"] = inspect(
                rows,
                sc[rows],
                hidden,
                seeds,
                dict(sources, r13=systems["r13"], r16=systems["r16"]),
            )
    (out / "swap_audit.json").write_text(json.dumps(result, indent=2))
    print("Verified", list(result), "under", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--subfolder", default="")
    a = p.parse_args()
    main(a.root, a.subfolder)
