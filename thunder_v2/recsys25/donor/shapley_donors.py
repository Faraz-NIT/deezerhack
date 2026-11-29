"""Value individual members of a six-neighbor voting game on the released R16 slate."""

import argparse
from functools import lru_cache
import json
from math import comb
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from calibrated_popularity import DISC, IDEAL, metrics, playlist_stats
from r16_frozen_head_fusion import aggregate_head


K = 6
GROUP = np.arange(K)
MASK = (np.arange(2**K)[:, None] >> GROUP) & 1
SHAP = np.zeros((K, len(MASK)))
for k in GROUP:
    for s in np.where(MASK[:, k] == 0)[0]:
        w = 1 / (K * comb(K - 1, int(MASK[s].sum())))
        SHAP[k, s] -= w
        SHAP[k, s + 2**k] += w
STRENGTH = (0.0, 0.005, 0.015, 0.04, 0.1)


def learn_heads():
    prefix = Path("/dev/shm")
    with (
        np.load(prefix / "deezer_native_cutoff_pairs/r16/separate_head.npz") as d,
        np.load(
            prefix / "deezer_native_sl001_round13_heads/development_70000_80000.npz"
        ) as f,
    ):
        rows = d["rows"]
        if not np.array_equal(rows, f["rows"]):
            raise ValueError("Fit head rows do not match")
        mask = (rows >= 70000) & (rows < 76000)
        fields = [
            d["ids"][mask],
            d["scores"][mask],
            f["lengths"][mask],
            f["near_ids"][mask],
            f["near_scores"][mask],
            f["near_weights"][mask],
        ]
        result = [
            aggregate_head(ids[:n], val[:n], near, votes, w)
            for ids, val, n, near, votes, w in zip(*fields, strict=True)
        ]
        ids, sc = map(np.stack, zip(*result))
        if not np.array_equal(ids[:, :50], d["final_ids"][mask]):
            raise ValueError("Fit head cannot reproduce R16")
    return rows[mask], ids, sc


def reserve_neighbors(root, idx, keep):
    import torch

    nn = root / "nn/out_v2"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("highest")
    full = np.load(nn / "p_train_pref10.npy", mmap_mode="r")
    q = np.load(nn / "q_holdout.npy", mmap_mode="r")
    gallery = torch.nn.functional.normalize(
        torch.as_tensor(full[keep], dtype=torch.float32, device=device)
    )
    donors = []
    sim = []
    for s in range(0, len(idx), 64):
        query = torch.nn.functional.normalize(
            torch.as_tensor(q[idx[s : s + 64]], dtype=torch.float32, device=device)
        )
        v, n = torch.topk(query @ gallery.T, K)
        donors.append(keep[n.cpu().numpy()])
        sim.append(v.cpu().numpy())
    return np.vstack(donors), np.vstack(sim)


def prepare(xrows, ids, donor, sim, sc, sp, visible, songs):
    n = len(ids)
    feats = np.zeros((n, K, 14), np.float32)
    votes = np.zeros((n, K, ids.shape[1]), np.float32)
    for j, r in enumerate(xrows):
        seed = np.unique(visible[sp[r] : sp[r + 1]])
        lengths = []
        overlaps = []
        for k, raw in enumerate(donor[j]):
            tracks = songs(int(raw))
            lengths.append(len(tracks))
            overlaps.append(np.isin(seed, tracks).sum())
            votes[j, k] = np.isin(ids[j], tracks)
        v = votes[j]
        support = v.sum(axis=0)
        head = v[:, :50].sum(axis=1)
        any_hits = v.sum(axis=1)
        feats[j] = np.stack(
            [
                GROUP,
                sim[j],
                sim[j] - sim[j, 0],
                np.full(K, len(seed)),
                np.full(K, sc[r]),
                np.log1p(lengths),
                np.array(overlaps) / max(1, len(seed)),
                head / 50,
                (any_hits - head) / 70,
                v[:, :10].sum(axis=1) / 10,
                (v * (support > 1)).sum(axis=1) / np.maximum(any_hits, 1),
                (v * (support - 1)).sum(axis=1) / np.maximum(any_hits, 1),
                np.full(K, sim[j, 0] - sim[j, -1]),
                np.full(K, (support > 0).mean()),
            ],
            axis=1,
        )
    return feats, votes


def normalize(scores):
    return (scores - scores[:, 49:50]) / np.maximum(
        1e-6, scores[:, :1] - scores[:, 49:50]
    )


def shapley(rows, ids, scores, votes, hp, hx):
    scores = normalize(scores)
    out = []
    errors = []
    for j, r in enumerate(rows):
        truth = hx[hp[r] : hp[r + 1]]
        y = np.isin(ids[j], truth)
        # Single fixed denominator K keeps the contribution of one donor the
        # same when other members of a coalition are removed.
        slate = scores[j] + 0.35 * (MASK @ votes[j]) / K
        rank = np.argsort(-slate, kind="stable", axis=1)[:, :50]
        h = y[rank]
        value = 0.4 * (h @ DISC) / IDEAL[min(50, len(truth))] + 0.6 * h.sum(
            axis=1
        ) / len(truth)
        marginal = SHAP @ value
        out.append(marginal)
        errors.append(abs(marginal.sum() - (value[-1] - value[0])))
    if max(errors) > 1e-10:
        raise ValueError("Shapley efficiency identity failed")
    return np.stack(out)


def signals(model, delta_id, x, d, vote, scale):
    predicted = model.predict(x.reshape(-1, x.shape[-1])).reshape(d.shape)
    weight = np.clip(1 + (predicted + delta_id[d]) / scale, 0, 3)
    perm = np.random.default_rng(250976).random(weight.shape).argsort(axis=1)
    random = np.take_along_axis(weight, perm, axis=1)
    ordinary = vote.mean(axis=1)
    learned = (vote * weight[:, :, None]).mean(axis=1)
    shuffle = (vote * random[:, :, None]).mean(axis=1)
    return {
        "full": learned,
        "residual": learned - ordinary,
        "ordinary": ordinary,
        "shuffle_full": shuffle,
        "shuffle_residual": shuffle - ordinary,
        "weights": weight,
    }


def top(ids, scaled, delta, level):
    ix = np.argsort(-(scaled + level * delta), kind="stable", axis=1)[:, :50]
    return np.take_along_axis(ids, ix, axis=1)


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    proc = args.root / "proc"
    with np.load(proc / "holdout.npz") as z:
        sc, sp, sx, hp, hx, pl = [
            z[k]
            for k in ("scenario", "seed_ptr", "seed_idx", "hid_ptr", "hid_idx", "pl")
        ]
    ptr = np.load(proc / "train_indptr.npy", mmap_mode="r")
    idx = np.load(proc / "train_indices.npy", mmap_mode="r")
    ok = np.diff(ptr) > 0
    ok[pl] = False

    @lru_cache(maxsize=10000)
    def songs(raw):
        return np.unique(idx[ptr[raw] : ptr[raw + 1]])

    with np.load(args.families) as z:
        row = z["rows"]
        by = np.full(len(pl), -1, np.int64)
        by[row] = np.arange(len(row))
        donor, cos = z["donors"][:, :K], z["cosine"][:, :K]
    if not ok[donor].all():
        raise ValueError("A held playlist entered the voting pool")

    def group(rows):
        if np.all(by[rows] >= 0):
            return donor[by[rows]], cos[by[rows]]
        if np.any(by[rows] >= 0):
            raise ValueError("Partly cached roster")
        d, c = reserve_neighbors(args.root, rows, np.flatnonzero(ok))
        if not ok[d].all():
            raise ValueError("Fresh donor pool leaks held-out playlists")
        return d, c

    fit, ids, scores = learn_heads()
    if not np.array_equal(fit, np.arange(70000, 76000)):
        raise ValueError("Wrong fit roster")
    d, s = group(fit)
    x, v = prepare(fit, ids, d, s, sc, sp, sx, songs)
    y = shapley(fit, ids, scores, v, hp, hx)
    model = HistGradientBoostingRegressor(
        max_iter=90,
        max_leaf_nodes=12,
        min_samples_leaf=140,
        l2_regularization=0.05,
        learning_rate=0.06,
        early_stopping=False,
        random_state=46521,
    )
    flat = x.reshape(-1, x.shape[-1])
    model.fit(flat, y.ravel())
    residual = y.ravel() - model.predict(flat)
    cnt = np.bincount(d.ravel(), minlength=len(ok))
    adjustment = np.bincount(d.ravel(), weights=residual, minlength=len(ok)) / (8 + cnt)
    scale = max(y.std() / 2, 1e-5)
    report = {
        "source": "https://doi.org/10.1145/3705328.3748049",
        "fit_rows": [70000, 76000],
        "coalitions_per_query": len(MASK),
        "total_exact_coalitions": len(fit) * len(MASK),
        "distinct_fit_donors": len(np.unique(d)),
        "donor_gallery": int(ok.sum()),
        "shapley_std": float(y.std()),
        "nonzero_valuations": int((abs(y) > 1e-10).sum()),
        "fit_target": "40% NDCG@50 + 60% Recall@50 in R16-plus-0.35*sum(donor votes)/6 six-player game",
        "selection": "highest challenge harmonic on 62–63.5k; ties weaker level then residual",
        "grid": STRENGTH,
    }
    print(
        "Valued",
        report["total_exact_coalitions"],
        "coalitions",
        report["nonzero_valuations"],
        "nonzero donor valuations",
        flush=True,
    )
    for split in ("development", "confirmation", "fixed", "reserve"):
        prefix = "development" if split == "confirmation" else split
        with np.load(args.heads / f"{prefix}.npz") as z:
            rows = z["rows"]
            use = (
                rows < 63500
                if split == "development"
                else rows >= 63500
                if split == "confirmation"
                else np.ones(len(rows), bool)
            )
            rows, ids, scores, parent = (
                rows[use],
                z["broad_ids"][use],
                z["broad_scores"][use],
                z["final_ids"][use],
            )
        if np.intersect1d(rows, fit).size or not np.array_equal(ids[:, :50], parent):
            raise ValueError("R16 split mismatch")
        d, s = group(rows)
        x, v = prepare(rows, ids, d, s, sc, sp, sx, songs)
        sig = signals(model, adjustment, x, d, v, scale)
        score = normalize(scores)

        def rank(arm, level):
            return parent if not level else top(ids, score, sig[arm], level)

        def evaluate(ranked):
            return metrics(playlist_stats(ranked, parent, rows, hp, hx), sc[rows])

        if split == "development":
            grid = []
            for arm in ("residual", "full"):
                for w in STRENGTH:
                    grid.append(dict(arm=arm, w=w, **evaluate(rank(arm, w))))
            best = max(grid, key=lambda q: (q["harmonic"], -q["w"]))
            match = max(
                (q for q in grid if q["w"]), key=lambda q: (q["harmonic"], -q["w"])
            )
            report.update(locked=best, challenger=match, development=grid)
            (out / "selection.json").write_text(json.dumps(report, indent=2))
            print("Locked", best, "active", match, flush=True)
            continue
        arm, w = match["arm"], match["w"]
        arms = {
            "personal": rank(arm, w),
            "ordinary": rank("ordinary", w),
            "shuffled": rank("shuffle_" + arm, w),
            "parent": parent,
            "locked": rank(best["arm"], best["w"]),
        }
        report[split] = {k: evaluate(a) for k, a in arms.items()}
        report[split]["seen_fit_donor_fraction"] = float((cnt[d] > 0).mean())
        report[split]["mean_predicted_weight"] = float(sig["weights"].mean())
        np.savez_compressed(out / f"{split}_ranks.npz", rows=rows, **arms)
        (out / "metrics.json").write_text(json.dumps(report, indent=2))
        print(split, report[split]["parent"], report[split]["personal"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    p.add_argument(
        "--heads", type=Path, default=Path("/dev/shm/deezer_nonparam_gc/heads")
    )
    p.add_argument(
        "--families",
        type=Path,
        default=Path.home()
        / "dz/experiment_parallel/research_next/donor_reliability/families.npz",
    )
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
