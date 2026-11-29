"""Greedy popularity calibration of R16's top 120, evaluated at 50 tracks."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import rel_entr


CATALOG = 8_249_131
MIX = np.array([702, 682, 710, 722, 3500, 684]) / 7000
DISC = 1 / np.log2(np.arange(2, 52))
IDEAL = np.r_[0, DISC.cumsum()]
LAMBDAS = (0.0, 0.025, 0.1, 0.25, 0.5)
GROUPS = np.arange(3)


def bins(proc, excluded):
    ptr = np.load(proc / "train_indptr.npy", mmap_mode="r")
    ix = np.load(proc / "train_indices.npy", mmap_mode="r")
    keep = np.ones(len(ptr) - 1, bool)
    keep[excluded] = False
    x = csr_matrix(
        (np.ones(len(ix), np.int32), ix, ptr), shape=(len(keep), int(ix.max()) + 1)
    )
    x = x[keep, :CATALOG].tocsr()
    x.sum_duplicates()
    freq = np.bincount(x.indices, minlength=CATALOG)
    # Paper uses quantiles of items. Also prespecify the same quantiles of
    # donor encounters, since the Deezer catalog contains millions of rare tracks.
    pop, num = np.unique(freq, return_counts=True)
    cdf = (pop * num).cumsum()
    thresholds = {
        "catalog": np.quantile(freq, [0.2, 0.8], method="inverted_cdf"),
        "encounter": pop[np.searchsorted(cdf, [0.2 * cdf[-1], 0.8 * cdf[-1]])],
    }
    table = {
        name: np.searchsorted(cuts, freq, side="left").astype(np.uint8)
        for name, cuts in thresholds.items()
    }
    prior = {
        k: np.bincount(v, weights=freq, minlength=3) / freq.sum()
        for k, v in table.items()
    }
    info = {
        "donors": int(keep.sum()),
        "unique_edges": int(x.nnz),
        "thresholds_in_distinct_donors": {k: t.tolist() for k, t in thresholds.items()},
        "bin_interaction_share": {k: p.tolist() for k, p in prior.items()},
    }
    return table, prior, info


def profiles(rows, table, sp, si):
    count = np.zeros((len(rows), 3), float)
    for i, row in enumerate(rows):
        seed = np.unique(si[sp[row] : sp[row + 1]])
        seed = seed[(seed >= 0) & (seed < len(table))]
        count[i] = np.bincount(table[seed], minlength=3)
    total = count.sum(axis=1)
    return count / np.maximum(total[:, None], 1), total > 0


def js(p, q):
    mean = (p + q) / 2
    return (rel_entr(p, mean) + rel_entr(q, mean)).sum(axis=-1) / (2 * np.log(2.0))


def rerank(ids, base, groups, target, active, tradeoff):
    if tradeoff == 0:
        return ids[:, :50].copy()
    n, w = ids.shape
    row = np.arange(n)[:, None]
    raw = base.astype(float)
    util = (raw - raw[:, -1:]) / np.maximum(raw[:, :1] - raw[:, -1:], 1e-12)
    # Items within a bucket have identical calibration value. Only the first
    # unchosen candidate in each bucket competes at each step.
    ordinals = np.arange(w)
    pools = np.stack(
        [
            np.argsort(np.where(groups == g, ordinals, w), axis=1, kind="stable")
            for g in GROUPS
        ],
        axis=1,
    )
    sizes = np.stack([(groups == g).sum(axis=1) for g in GROUPS], axis=1)
    count = np.zeros_like(sizes)
    ranks = np.empty((n, 50), dtype=np.int32)
    offsets = np.eye(3)[None, :, :]
    for j in range(50):
        pos = pools[row, GROUPS, np.minimum(count, w - 1)]
        candidate_dist = (count[:, None, :] + offsets) / (j + 1)
        penalty = js(target[:, None, :], candidate_dist)
        utility = (1 - tradeoff) * util[row, pos] - tradeoff * (j + 1) * penalty
        utility[count >= sizes] = -np.inf
        tiepos = np.where(utility == utility.max(axis=1, keepdims=True), pos, w)
        g = tiepos.argmin(axis=1)
        idx = np.arange(n)
        ranks[:, j] = ids[idx, pos[idx, g]]
        count[idx, g] += 1
    ranks[~active] = ids[~active, :50]
    return ranks


def playlist_stats(ranks, baseline, rows, hp, hi):
    y = np.zeros((len(rows), 4))
    for j, i in enumerate(rows):
        hidden = hi[hp[i] : hp[i + 1]]
        hit = np.isin(ranks[j], hidden)
        dropped = baseline[j][~np.isin(baseline[j], ranks[j])]
        new = ~np.isin(ranks[j], baseline[j])
        y[j] = [
            hit @ DISC / IDEAL[min(len(hidden), 50)],
            hit.sum() / len(hidden),
            (new & hit).sum(),
            np.isin(dropped, hidden).sum(),
        ]
    return y


def metrics(stats, sc):
    ndcg, recall = MIX @ np.stack([stats[sc == s, :2].mean(axis=0) for s in range(6)])
    return dict(
        harmonic=2 * ndcg * recall / (ndcg + recall),
        ndcg=ndcg,
        recall=recall,
        gained=int(stats[:, 2].sum()),
        displaced=int(stats[:, 3].sum()),
    )


def grouped_distribution(slates, all_groups):
    return np.stack([(all_groups[slates] == g).mean(axis=1) for g in GROUPS], axis=1)


def run(args):
    with np.load(args.proc / "holdout.npz") as h:
        sc, sp, si, hp, hi, excluded = (
            h[k]
            for k in ("scenario", "seed_ptr", "seed_idx", "hid_ptr", "hid_idx", "pl")
        )
    tables, priors, proof = bins(args.proc, excluded)
    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "source": "https://arxiv.org/abs/2507.03503",
        "graph": proof,
        "grid": LAMBDAS,
        "selection": "Official-mix harmonic on original holdout [62000,63500); parent at ties; reference with empty seeds preserved",
        "scaling": "Mean min-max normalized R16 relevance on the resulting partial list minus Jensen-Shannon divergence in bits",
    }
    for split in ("development", "confirmation", "fixed", "reserve"):
        source = "development" if split == "confirmation" else split
        with np.load(args.heads / (source + ".npz")) as f:
            rows = f["rows"]
            mask = (
                rows < 63500
                if split == "development"
                else rows >= 63500
                if split == "confirmation"
                else np.ones(len(rows), bool)
            )
            rows, ids, scores, parent = (
                rows[mask],
                f["broad_ids"][mask],
                f["broad_scores"][mask],
                f["final_ids"][mask],
            )
        expected = {
            "development": (62000, 63500),
            "confirmation": (63500, 65000),
            "fixed": (0, 10000),
            "reserve": (65000, 70000),
        }[split]
        if not np.array_equal(rows, np.arange(*expected)) or not np.array_equal(
            ids[:, :50], parent
        ):
            raise ValueError(f"Unexpected released parent roster for {split}")
        if split == "development":
            choices = []
            for scheme, table in tables.items():
                target, active = profiles(rows, table, sp, si)
                for lam in LAMBDAS:
                    ranked = rerank(ids, scores, table[ids], target, active, lam)
                    met = metrics(
                        playlist_stats(ranked, parent, rows, hp, hi), sc[rows]
                    )
                    choices.append(dict(scheme=scheme, weight=lam, **met))
            locked = max(choices, key=lambda v: (v["harmonic"], -v["weight"]))
            matched = max(
                (c for c in choices if c["weight"]),
                key=lambda v: (v["harmonic"], -v["weight"]),
            )
            report.update(development=choices, locked=locked, challenger=matched)
            (args.out / "selection.json").write_text(json.dumps(report, indent=2))
            print("locked", locked, "active diagnostic", matched, flush=True)
            continue
        scheme = matched["scheme"]
        table = tables[scheme]
        target, active = profiles(rows, table, sp, si)
        random = np.random.default_rng(20250322)
        shuffled = target.copy()
        for s in range(6):
            ix = np.where((sc[rows] == s) & active)[0]
            shuffled[ix] = target[random.permutation(ix)]
        arms = {
            k: rerank(ids, scores, table[ids], dist, active, matched["weight"])
            for k, dist in (
                ("personal", target),
                ("global", np.broadcast_to(priors[scheme], target.shape)),
                ("shuffled", shuffled),
            )
        }
        arms["parent"] = parent
        arms["locked"] = arms["personal"] if locked["weight"] else parent
        measures = {}
        for name, ranks in arms.items():
            y = playlist_stats(ranks, parent, rows, hp, hi)
            result = metrics(y, sc[rows])
            changed = np.any(np.sort(ranks) != np.sort(parent), axis=1)
            result.update(
                changed_memberships=int(changed.sum()),
                mean_seed_list_js=float(
                    js(
                        target[active], grouped_distribution(ranks[active], table)
                    ).mean()
                ),
            )
            measures[name] = result
        report[split] = measures
        np.savez_compressed(args.out / f"{split}_ranks.npz", rows=rows, **arms)
        (args.out / "metrics.json").write_text(json.dumps(report, indent=2))
        print(split, measures["parent"], measures["personal"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--heads", type=Path, default=Path("/dev/shm/deezer_nonparam_gc/heads")
    )
    parser.add_argument("--proc", type=Path, default=Path.home() / "dz/proc")
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
