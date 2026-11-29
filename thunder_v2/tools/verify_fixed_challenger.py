"""Rescore two submitted ranking arrays against the original fixed playlist masks."""

import argparse
import json
from pathlib import Path

import numpy as np


WEIGHTS = np.array([702, 682, 710, 722, 3500, 684]) / 7000
DISCOUNT = 1 / np.log2(np.arange(2, 52))
IDEAL = np.r_[0., DISCOUNT.cumsum()]


def load_ranks(path, key):
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data["rows"], np.arange(10_000)):
            raise ValueError(f"Unexpected fixed validation roster in {path.name}")
        ranks = data[key]
    if ranks.shape != (10_000, 50) or ranks.dtype.kind not in "iu":
        raise ValueError(f"Invalid ranking shape or identifiers in {path.name}")
    if ranks.min() < 0 or ranks.max() >= 8_249_131 or np.any(np.diff(np.sort(ranks), axis=1) == 0):
        raise ValueError(f"Repeated or ineligible song in {path.name}")
    return ranks


def harmonic(pair):
    return 2 * pair[..., 0] * pair[..., 1] / np.maximum(pair.sum(axis=-1), 1e-30)


def verify(args):
    base = load_ranks(args.parent, args.parent_key)
    new = load_ranks(args.challenger, args.key)
    with np.load(args.holdout, allow_pickle=False) as data:
        scenario = data["scenario"][:len(base)]
        sp, seeds = data["seed_ptr"], data["seed_idx"]
        hp, targets = data["hid_ptr"], data["hid_idx"]
    observations = np.empty((len(base), 2, 2), np.float64)
    for i in range(len(base)):
        truth = np.unique(targets[hp[i]:hp[i+1]])
        visible = seeds[sp[i]:sp[i+1]]
        rows = np.stack([base[i], new[i]])
        if not len(truth) or np.isin(rows, visible).any():
            raise ValueError(f"Visible seed in rankings or empty truth on row {i}")
        hits = np.isin(rows, truth)
        observations[i, :, 0] = (hits @ DISCOUNT) / IDEAL[min(len(truth), 50)]
        observations[i, :, 1] = hits.sum(axis=1) / len(truth)
    rng = np.random.default_rng(35897)
    draws = np.zeros((args.draws, 2, 2))
    macro = np.zeros((2, 2))
    per_scenario = []
    for label, weight in enumerate(WEIGHTS):
        sample = observations[scenario == label]
        means = sample.mean(axis=0)
        macro += weight * means
        per_scenario.append(dict(scenario=label, n=len(sample), parent=float(harmonic(means[0])),
                                 challenger=float(harmonic(means[1]))))
        for start in range(0, args.draws, 40):
            end = min(start+40, args.draws)
            ids = rng.integers(len(sample), size=(end-start,len(sample)))
            draws[start:end] += weight * sample[ids].mean(axis=1)
    result = {}
    for name, pair in zip(("parent", "challenger"),macro,strict=True):
        result[name] = dict(ndcg=float(pair[0]), recall=float(pair[1]), score=float(harmonic(pair)))
    delta = np.diff(harmonic(draws), axis=1).ravel()
    result.update(delta=result["challenger"]["score"]-result["parent"]["score"],
                  paired_interval_95=np.quantile(delta,[.025,.975]).tolist(),
                  paired_draws=args.draws, changed_lists=int(np.any(base!=new,axis=1).sum()),
                  changed_memberships=int(np.any(np.sort(base)!=np.sort(new),axis=1).sum()),
                  per_scenario=per_scenario)
    if abs(args.expected-result["challenger"]["score"])>1e-12:
        raise ValueError("Independent score differs from the research report")
    args.out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("parent","challenger","delta","paired_interval_95")}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("holdout","parent","challenger","out"):
        p.add_argument("--"+field,type=Path,required=True)
    p.add_argument("--parent-key",default="top50")
    p.add_argument("--key",default="top50")
    p.add_argument("--expected",type=float,required=True)
    p.add_argument("--draws",type=int,default=2000)
    verify(p.parse_args())
