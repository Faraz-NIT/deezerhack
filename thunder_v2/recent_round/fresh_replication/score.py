"""Verify the precommitted scores and complete song sets, then evaluate the new cohort."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


COUNTS = np.array([702, 682, 710, 722, 3500, 684])
DISCOUNT = 1 / np.log2(np.arange(2, 52))
METHODS = ("ordinary", "pair", "single", "equal_blend")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def h(x):
    return 2 * x[..., 0] * x[..., 1] / x.sum(-1)


def main(args):
    run = args.run
    old = args.previous
    rec = json.loads((run / "lock.json").read_text())
    roster = json.loads((run / "roster.json").read_text())
    assert rec["previous_lock"] == sha(old / "lock.json")
    assert rec["pair_weight"] == 0.25 and rec["single_weight"] == 0.75
    fields = rec["artifacts"]
    if args.local:
        required = (
            "visible.npz",
            "blind_ranks.npz",
            "candidate_lists.npz",
            "protocol.json",
            "roster.json",
        )
    else:
        required = fields
    for k in required:
        assert fields[k] == sha(run / k), k
    assert roster["sealed"] == sha(run / "sealed.npz")
    with np.load(run / "visible.npz") as z:
        v = dict(z)
    with np.load(run / "blind_ranks.npz") as z:
        ranks = {k: z[k] for k in METHODS}
        rows = z["rows"]
        aliases = z["aliases"]
    np.testing.assert_array_equal(rows, v["rows"])
    np.testing.assert_array_equal(aliases, v["aliases"])
    with np.load(old.parent / "prior_aliases.npz") as z:
        prior = np.concatenate([z[k] for k in z.files])
    with np.load(old / "visible.npz") as z:
        prior = np.r_[prior, z["aliases"]]
    assert len(prior) == len(np.unique(prior)) == 33300
    assert (
        len(np.unique(aliases)) == len(rows) == 7000
        and not np.intersect1d(aliases, prior).size
    )
    assert (rows >= 80000).all() and (rows < 110000).all()
    with np.load(args.original) as z:
        original = {
            k: z[k]
            for k in ("pl", "scenario", "hid_ptr", "hid_idx", "seed_ptr", "seed_idx")
        }
    np.testing.assert_array_equal(original["pl"][rows], aliases)
    sc = v["scenario"]
    assert (original["scenario"][rows] != sc).all()
    np.testing.assert_array_equal(np.bincount(sc, minlength=6), COUNTS)
    with np.load(run / "sealed.npz") as z:
        np.testing.assert_array_equal(rows, z["rows"])
        ptr, gold = z["hid_ptr"], z["hid_idx"]
    with np.load(run / "candidate_lists.npz") as z:
        np.testing.assert_array_equal(rows, z["rows"])
        lists = {k: z[k] for k in ("two_seed", "one_seed")}
        depth = z["depth"]
    metrics = np.zeros((len(rows), len(METHODS), 2))
    src = {k: dict(correct=0, correct_outside_ordinary50=0, with_hit=0) for k in lists}
    unique = {"two_only": 0, "one_only": 0, "both": 0}
    comparisons = (
        ("pair", "ordinary"),
        ("pair", "single"),
        ("pair", "equal_blend"),
        ("equal_blend", "ordinary"),
    )
    change = {p: np.zeros(5, dtype=int) for p in comparisons}
    supported = 0
    slots = 0
    for i, row in enumerate(rows):
        truth = set(gold[ptr[i] : ptr[i + 1]])
        seen = v["seeds"][i]
        seen = seen[seen >= 0]
        assert len(seen) == (0, 1, 5, 10, 10, 25)[sc[i]]
        assert truth and len(truth) == ptr[i + 1] - ptr[i] and not truth & set(seen)
        ss = original["seed_idx"][slice(*original["seed_ptr"][row : row + 2])]
        yy = original["hid_idx"][slice(*original["hid_ptr"][row : row + 2])]
        assert truth | set(seen) == set(yy) | set(ss)
        pred = {}
        for j, k in enumerate(METHODS):
            songs = ranks[k][i]
            p = set(songs)
            assert (
                len(p) == 50
                and not p & set(seen)
                and songs.min() >= 0
                and songs.max() < 8249131
            )
            pred[k] = p
            hit = np.fromiter((s in truth for s in songs), bool)
            metrics[i, j] = [
                hit @ DISCOUNT / DISCOUNT[: min(50, len(truth))].sum(),
                hit.sum() / len(truth),
            ]
        for cand, base in comparisons:
            a, b = pred[cand], pred[base]
            change[(cand, base)] += [
                len((a - b) & truth),
                len((b - a) & truth),
                len(a - b),
                a != b,
                not np.array_equal(ranks[cand][i], ranks[base][i]),
            ]
        correct = {}
        for k, arr in lists.items():
            songs = arr[i]
            songs = songs[songs >= 0]
            t = set(songs)
            assert len(t) == len(songs) == depth[i] and not t & set(seen)
            c = t & truth
            correct[k] = c
            src[k]["correct"] += len(c)
            src[k]["correct_outside_ordinary50"] += len(c - pred["ordinary"])
            src[k]["with_hit"] += int(bool(c))
        unique["two_only"] += len(correct["two_seed"] - correct["one_seed"])
        unique["one_only"] += len(correct["one_seed"] - correct["two_seed"])
        unique["both"] += len(correct["one_seed"] & correct["two_seed"])
        slots += int(depth[i])
        supported += int(depth[i] > 0)
    rng = np.random.default_rng(2026112959)
    bootstrap = np.zeros((4000, len(METHODS), 2))
    means = np.zeros((len(METHODS), 2))
    for s, w in enumerate(COUNTS / 7000):
        group = metrics[sc == s]
        means += w * group.mean(0)
        for j in range(0, len(bootstrap), 32):
            draw = rng.integers(len(group), size=(32, len(group)))
            bootstrap[j : j + 32] += w * group[draw].mean(1)
    H = h(means)
    bH = h(bootstrap)
    out = dict(
        n=len(rows),
        masks_changed=7000,
        prior_aliases_excluded=33300,
        official_scenarios=COUNTS.tolist(),
        frozen_sha=fields["blind_ranks.npz"],
        bootstrap_draws=len(bootstrap),
        primary="pair_vs_ordinary",
        scores={
            k: dict(harmonic=H[j], ndcg=means[j, 0], recall=means[j, 1])
            for j, k in enumerate(METHODS)
        },
        source_counts=dict(
            channels=src,
            correct_overlap=unique,
            eligible=supported,
            slots_per_source=slots,
        ),
        comparisons={},
    )
    for a, b in comparisons:
        i, j = METHODS.index(a), METHODS.index(b)
        delta = bH[:, i] - bH[:, j]
        hit, lost, membership, changed, reordered = map(int, change[(a, b)])
        out["comparisons"][a + "_vs_" + b] = dict(
            delta=H[i] - H[j],
            paired95=np.quantile(delta, [0.025, 0.975]).tolist(),
            bootstrap_fraction_positive=float((delta > 0).mean()),
            metric_delta=(means[i] - means[j]).tolist(),
            ndcg_recall_paired95=np.quantile(
                bootstrap[:, i] - bootstrap[:, j], [0.025, 0.975], axis=0
            ).T.tolist(),
            gained=hit,
            displaced=lost,
            net=hit - lost,
            membership_slots=membership,
            changed_playlists=changed,
            changed_order=reordered,
        )
    out["scenario_metrics"] = {
        k: [metrics[sc == s, j].mean(0).tolist() for s in range(6)]
        for j, k in enumerate(METHODS)
    }
    name = "independent_audit.json" if args.local else "metrics.json"
    (run / name).write_text(json.dumps(out, indent=2))
    print(
        out["scores"],
        out["comparisons"]["pair_vs_ordinary"],
        out["comparisons"]["pair_vs_equal_blend"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--original", type=Path, default=Path.home() / "dz/proc/holdout.npz")
    p.add_argument("--local", action="store_true")
    main(p.parse_args())
