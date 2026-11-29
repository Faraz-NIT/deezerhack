"""Cross-family rank consensus. Freeze on development, then audit the identical policy."""
import argparse
import json
from pathlib import Path

import numpy as np


PANELS = ("selection", "confirmation", "fixed", "reserve", "replication", "official")
STARTS = (62000, 63500, 0, 65000, 77000, 0)
WEIGHTS = (0, .08, .2, .4)
ARMS = [("parent", 0)] + [(family, w) for family in ("median", "mean", "corroborated") for w in WEIGHTS[1:]]
MIX = np.array([702, 682, 710, 722, 3500, 684]) / 7000
RANK_DISC = 1 / np.log2(np.arange(2, 52))


def units(raw, parent, arms):
    ids, indices = np.unique(np.concatenate([parent, *raw]), return_inverse=True)
    ranks = np.full((5, len(ids)), 160, np.int32)
    start = 0
    for i, length in enumerate([len(parent), *map(len, raw)]):
        ranks[i, indices[start:start + length]] = np.arange(length) + 1
        start += length
    use = ids >= 0
    ids, ranks = ids[use], ranks[:, use]
    v = 20 / (20 + ranks.astype(float))
    # Missing parent tracks start just below the known cutoff. Source-only
    # evidence can win a slot when two independently trained families agree.
    v[0, ranks[0] == 160] = 20 / 85
    present = ranks[1:] < 160
    families = np.stack([v[1], v[2], .5 * (v[3] + v[4])])
    scores = {"median": np.median(families, axis=0), "mean": families.mean(axis=0)}
    votes = present[0].astype(int) + present[1] + (present[2] | present[3])
    scores["corroborated"] = np.where(votes >= 2, scores["median"], v[0])
    out = {}
    for arm in arms:
        family, weight = ARMS[arm]
        if not arm:
            out[arm] = parent
            continue
        score = (1 - weight) * v[0] + weight * scores[family]
        out[arm] = ids[np.lexsort((ids, ranks[0], -score))[:50]]
    return out


def metric(pair, scenario, select):
    s = scenario[select]
    pairs = pair[select]
    represented = np.unique(s)
    values = np.average([pairs[s == k].mean(axis=0) for k in represented], axis=0, weights=MIX[represented])
    n, r = values
    return float(2 * n * r / (n + r)) if n + r else 0.


def main(args):
    import pyarrow.parquet as pq
    args.out.mkdir(exist_ok=True, parents=True)
    root = args.root / "proc"
    with np.load(root / "holdout.npz") as z:
        hp, hi, hs = z["hid_ptr"], z["hid_idx"], z["scenario"]
    ref = np.load(args.parents)
    result = {}
    policy = None
    for name, start in zip(PANELS, STARTS):
        base = ref[name]
        with np.load(args.sources / (name + "_sources.npz")) as z:
            rows = z["rows"]
            sources = [z[k] for k in ("xenc", "native", "mm", "tail")]
        assert np.array_equal(rows, np.arange(start, start + len(base)))
        if name == "official":
            titles = pq.read_table(root / "test_meta.parquet", columns=["title"])["title"].to_pylist()
            counts = np.diff(np.load(root / "test_indptr.npy"))
            sc = np.array([0 if n == 0 else 1 if n == 1 else 2 if n == 5 else 5 if n == 25 else 4 if t else 3 for n, t in zip(counts,titles)])
            np.testing.assert_array_equal(np.bincount(sc, minlength=6), np.round(MIX * 7000).astype(int))
        else:
            sc = hs[rows]
        development = name == "selection"
        metrics = np.zeros((len(ARMS) if development else 2, len(rows), 2))
        ranked = np.empty_like(base)
        new_slots = added = lost = 0
        for j, row in enumerate(rows):
            arm = None if development else policy[sc[j]]
            choices = range(len(ARMS)) if development else tuple(set([0, arm]))
            rr = units([s[j] for s in sources], base[j], choices)
            if not development:
                ranked[j] = rr[arm]
                new_slots += 50 - len(np.intersect1d(base[j], ranked[j], assume_unique=True))
            if name != "official":
                target = np.unique(hi[hp[row]:hp[row+1]])
                truths = np.isin(np.stack([rr[a] for a in (choices if development else [0, arm])]), target)
                metrics[:,j,0] = truths @ RANK_DISC / RANK_DISC[:len(target)].sum() if len(target) else 0
                metrics[:,j,1] = truths.sum(axis=1) / max(1, len(target))
                if not development:
                    added += np.isin(ranked[j][~np.isin(ranked[j], base[j])], target).sum()
                    lost += np.isin(base[j][~np.isin(base[j], ranked[j])], target).sum()
        if development:
            # Two preassigned folds. Use only arms that improve in each fold.
            # Shrink per-scenario choices toward a pooled selection.
            halves = [(np.arange(len(sc)) % 2) == k for k in range(2)]
            global_delta = np.array([[metric(m, sc, h) - metric(metrics[0], sc, h) for h in halves] for m in metrics])
            policy = []
            for k in range(6):
                local = np.array([[metric(m, sc, h & (sc==k)) - metric(metrics[0], sc, h & (sc==k)) for h in halves] for m in metrics])
                shrunk = .5 * local + .5 * global_delta
                eligible = np.all(shrunk >= 0, axis=1)
                policy.append(int(np.argmax(np.where(eligible, np.min(shrunk, axis=1), -np.inf))))
            (args.out / "lock.json").write_text(json.dumps(dict(arms=ARMS, policy=policy, per_fold_global_delta=global_delta.tolist()),indent=2))
            print("LOCK", policy, flush=True)
        elif name != "official":
            scores = [metric(m, sc, np.ones(len(sc), bool)) for m in metrics]
            by_sc = [[metric(m, sc, sc == k) for m in metrics] for k in range(6)]
            result[name] = dict(parent=scores[0], consensus=scores[1], delta=scores[1]-scores[0], scenario=by_sc, slots=int(new_slots), correct_added=int(added), correct_lost=int(lost))
            print(name, result[name], flush=True)
        else:
            result[name] = dict(changed_slots=int(new_slots), changed_rows=int(np.any(base != ranked, axis=1).sum()))
        if not development:
            np.savez_compressed(args.out / (name + "_ranks.npz"), rows=rows, parent=base, consensus=ranked)
            (args.out / "metrics.json").write_text(json.dumps(result,indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    p.add_argument("--parents", type=Path, default=Path("parents.npz"))
    p.add_argument("--sources", type=Path, default=Path("sources"))
    p.add_argument("--out", type=Path, default=Path("run"))
    main(p.parse_args())
