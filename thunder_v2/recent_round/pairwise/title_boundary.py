"""Compare the signed utility of exact swaps with separate song relevance estimates."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
import xgboost as xgb


def previous_trial():
    roots = (
        Path("/dev/shm/deezer_recsys25/title"),
        Path(__file__).resolve().parents[2] / "recsys25/title",
    )
    title = next(p for p in roots if (p / "joint/seeded.py").exists())
    sys.path[:0] = [str(title / "joint"), str(title)]


previous_trial()
from seeded import FEATURES, SCENE, examples, prepare, titles
from topic_votes import DISCOUNT, SCENARIO, write

SLOTS = np.arange(42, 50)
FRACTIONS = (0.0, 0.025, 0.075, 0.20, 0.50, 1.0)
IDCG = np.r_[0, np.cumsum(DISCOUNT)]


def load(root, work, donor_support):
    proc = root / "proc"
    with np.load(proc / "holdout.npz") as z:
        aliases, sc, sp, seeds, hp, hid = (
            z[k]
            for k in ("pl", "scenario", "seed_ptr", "seed_idx", "hid_ptr", "hid_idx")
        )
    panels = {}
    for part in ("train", "development", "fixed", "reserve"):
        path = (
            work / "seed_train.npz"
            if part == "train"
            else Path("/dev/shm/deezer_nonparam_gc/heads") / (part + ".npz")
        )
        with np.load(path) as z:
            p = {k: z[k] for k in ("rows", "broad_ids", "broad_scores", "final_ids")}
        r = p["rows"]
        if not np.array_equal(p["broad_ids"][:, :50], p["final_ids"]):
            raise ValueError(f"R16 replay failure on {part}")
        if part == "train" and not np.all(
            ((r >= 60000) & (r < 62000)) | ((r >= 70000) & (r < 80000))
        ):
            raise ValueError("Unexpected fit rows")
        p["scenario"] = sc[r]
        panels[part] = p
    seen = np.concatenate([aliases[p["rows"]] for p in panels.values()])
    if len(np.unique(seen)) != len(seen):
        raise ValueError("Fit and reporting playlists overlap")
    names = titles(root / "title/out/titles.parquet")
    lookup = {s: i for i, s in enumerate(names) if s}
    tid = np.array([lookup.get(t, -1) for t in titles(proc / "train_meta.parquet")])
    ptr = np.load(proc / "train_indptr.npy", mmap_mode="r")
    songs = np.load(proc / "train_indices.npy", mmap_mode="r")
    support = None
    if donor_support:
        from playlist_support import PlaylistSupport

        support = PlaylistSupport(ptr, songs, aliases)
    keep = (tid >= 0) & (np.diff(ptr) > 0)
    keep[aliases] = False
    qtid = {k: tid[aliases[p["rows"]]] for k, p in panels.items()}
    banks = prepare(
        root,
        work / "result/topic_adapter.pt",
        panels,
        qtid,
        tid,
        np.flatnonzero(keep),
        ptr,
        songs,
    )
    store = [
        np.load(root / "nn/out_v2" / k, mmap_mode="r")
        for k in ("q_holdout.npy", "item_emb.npy", "item_bias.npy")
    ]
    store += [
        np.load(proc / k, mmap_mode="r")
        for k in (
            "track_poprank.npy",
            "track_artist.npy",
            "track_album.npy",
            "collab_i8.npy",
            "collab_scale.npy",
        )
    ]
    for part, p in panels.items():
        r = p["rows"]
        visible = [seeds[sp[j] : sp[j + 1]] for j in r]
        truth = [hid[hp[j] : hp[j + 1]] for j in r]
        data, _ = examples(p, qtid[part], names, banks, store, truth, visible)
        cases = {}
        for j, (ids, x, allowed, positions, _) in data.items():
            # Frozen E5 with seed-weighted voting. Use three paths so that exact
            # title corroboration, native logits and seed similarity each get slots.
            pool = np.flatnonzero(allowed & ~np.isin(ids, p["broad_ids"][j]))
            if not len(pool):
                continue
            x = x[:, : len(FEATURES)]
            offers = np.unique(
                np.concatenate(
                    [
                        pool[np.argsort(-x[pool, col], kind="stable")[:4]]
                        for col in (12, 2, 5)
                    ]
                )
            )
            ix = np.r_[positions[SLOTS], offers]
            item_ids = ids[ix]
            item_x = x[ix]
            if support is not None:
                item_x = np.column_stack((item_x, support.get(visible[j], item_ids)))
            cases[j] = item_ids, item_x, np.isin(item_ids, truth[j]).astype("float32")
        yield part, p, truth, cases


def build_pairs(x):
    n = len(SLOTS)
    n_in = len(x) - n
    incoming = np.repeat(x[n:], n, axis=0)
    outgoing = np.tile(x[:n], (n_in, 1))
    return np.column_stack((incoming, outgoing, incoming - outgoing))


def train(p, truth, cases, out):
    # A weighted row's exact gain in NDCG and recall is g_N * dN + g_R * dR.
    # g_N, g_R are frozen approximations to the harmonic derivatives at .25/.20.
    g_n, g_r = 2 * (0.20 / 0.45) ** 2, 2 * (0.25 / 0.45) ** 2
    keys = sorted(cases)
    fit = [j for j in keys if p["rows"][j] % 5 != 0]
    cal = [j for j in keys if p["rows"][j] % 5 == 0]
    X, y, weights = [], [], []
    items, hits = [], []
    for j in fit:
        _, x, label = cases[j]
        n = len(SLOTS)
        yt = (label[n:, None] - label[None, :n]).ravel()
        magnitude = (
            g_r / len(truth[j]) + g_n * DISCOUNT[SLOTS] / IDCG[min(len(truth[j]), 50)]
        )
        X.append(build_pairs(x))
        y.append(yt * np.tile(magnitude, len(label) - n) * 100)
        weights.append(np.full(len(yt), 75 / len(yt), dtype=np.float32))
        items.append(x)
        hits.append(label)
    parms = dict(
        tree_method="hist",
        max_depth=3,
        eta=0.055,
        min_child_weight=50,
        subsample=0.85,
        colsample_bytree=0.8,
        reg_lambda=15,
        max_bin=96,
        nthread=3,
        seed=1933,
    )
    point = xgb.train(
        dict(parms, objective="binary:logistic"),
        xgb.DMatrix(np.concatenate(items), label=np.concatenate(hits)),
        num_boost_round=105,
    )
    direct = xgb.train(
        dict(parms, objective="reg:squarederror"),
        xgb.DMatrix(
            np.concatenate(X), label=np.concatenate(y), weight=np.concatenate(weights)
        ),
        num_boost_round=105,
    )
    point.save_model(out / "item.ubj")
    direct.save_model(out / "pair.ubj")
    return (
        (point, direct),
        cal,
        dict(
            fit_playlists=len(fit),
            calibration_playlists=len(cal),
            pairs=sum(map(len, y)),
            discordant_pairs=int(np.count_nonzero(np.concatenate(y))),
        ),
    )


def proposals(models, cases, keys):
    point, direct = models
    chosen = {k: {} for k in ("item", "pair")}
    for start in range(0, len(keys), 128):
        segment = keys[start : start + 128]
        xs = [cases[j][1] for j in segment]
        pp = point.inplace_predict(np.concatenate(xs))
        pr = direct.inplace_predict(np.concatenate([build_pairs(x) for x in xs]))
        i0 = p0 = 0
        for j, x in zip(segment, xs):
            n = len(SLOTS)
            pos = len(x)
            npair = (pos - n) * n
            single = pp[i0 : i0 + pos]
            advantage = (single[n:, None] - single[None, :n]).ravel()
            for k, possible in (("item", advantage), ("pair", pr[p0 : p0 + npair])):
                t = int(np.argmax(possible))
                u, v = divmod(t, n)
                chosen[k][j] = (
                    float(possible[t]),
                    int(SLOTS[v]),
                    int(cases[j][0][n + u]),
                )
            i0 += pos
            p0 += npair
    return chosen


def evaluate(p, truth, which, actions, cutoff):
    pred = p["final_ids"][which].copy()
    hits_in = hits_out = swaps = 0
    for k, j in enumerate(which):
        if j not in actions:
            continue
        value, slot, track = actions[j]
        if value < cutoff:
            continue
        if track in p["broad_ids"][j]:
            raise ValueError("A proposed song was in the R16 top 120")
        hits_in += int(track in truth[j])
        hits_out += int(pred[k, slot] in truth[j])
        swaps += 1
        pred[k, slot] = track
    perf = np.array(
        [
            [
                np.isin(pred[k], truth[j]) @ DISCOUNT / IDCG[min(len(truth[j]), 50)],
                np.isin(pred[k], truth[j]).sum() / len(truth[j]),
            ]
            for k, j in enumerate(which)
        ]
    )
    sc = p["scenario"][which]
    mean = SCENARIO @ np.stack([perf[sc == s].mean(0) for s in range(6)])
    n, r = mean
    return (
        pred,
        perf,
        dict(
            harmonic=float(2 * n * r / (n + r)),
            ndcg=float(n),
            recall=float(r),
            swaps=swaps,
            gained=hits_in,
            displaced=hits_out,
        ),
    )


def interval(scenario, baseline, challenger):
    rng = np.random.default_rng(7742)
    indices = [np.flatnonzero(scenario == s) for s in range(6)]
    draws = []
    for _ in range(250):
        selected = [rng.choice(idx, len(idx)) for idx in indices]
        vals = []
        for data in (baseline, challenger):
            n, r = SCENARIO @ np.stack([data[k].mean(0) for k in selected])
            vals.append(2 * n * r / (n + r))
        draws.append(vals[1] - vals[0])
    return np.quantile(draws, [0.025, 0.975]).tolist()


def main(args):
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    report = dict(donor_support=args.donor_support)
    for part, p, truth, cases in load(args.root, args.title, args.donor_support):
        if part == "train":
            models, cal, report["fit"] = train(p, truth, cases, out)
            winners = proposals(models, cases, cal)
            thresholds = {
                k: [
                    (
                        float("inf")
                        if f == 0
                        else (
                            -float("inf")
                            if f == 1
                            else float(np.quantile([a[0] for a in v.values()], 1 - f))
                        )
                    )
                    for f in FRACTIONS
                ]
                for k, v in winners.items()
            }
            print("Fitted", report["fit"], flush=True)
            continue
        acts = proposals(models, cases, sorted(cases))
        if part == "development":
            sel = np.flatnonzero(p["rows"] < 63500)
            scores = {
                k: [evaluate(p, truth, sel, a, cut)[2] for cut in thresholds[k]]
                for k, a in acts.items()
            }
            chosen = {
                k: int(np.argmax([v["harmonic"] for v in grid]))
                for k, grid in scores.items()
            }
            lock = dict(
                fractions=FRACTIONS,
                selection=scores,
                chosen=chosen,
                thresholds={
                    k: [str(v) if not np.isfinite(v) else v for v in cuts]
                    for k, cuts in thresholds.items()
                },
            )
            write(out / "lock.json", lock)
            report["selection"] = lock
        which = (
            np.flatnonzero(p["rows"] >= 63500)
            if part == "development"
            else np.arange(len(p["rows"]))
        )
        role = "confirmation" if part == "development" else part
        base_rank, base_stat, base = evaluate(p, truth, which, {}, float("inf"))
        summary = {"parent": base}
        ranks = {"rows": p["rows"][which], "parent": base_rank}
        for arm, a in acts.items():
            labels = {"locked": chosen[arm], "active20": 3}
            if arm == "item":
                labels["matched"] = chosen["pair"]
            for label, c in labels.items():
                name = arm + "_" + label
                ranks[name], stat, summary[name] = evaluate(
                    p, truth, which, a, thresholds[arm][c]
                )
                summary[name]["paired_95_harmonic_delta"] = interval(
                    p["scenario"][which], base_stat, stat
                )
        report[role] = summary
        np.savez_compressed(out / (role + "_ranks.npz"), **ranks)
        write(out / "metrics.json", report)
        print(
            role,
            summary["pair_locked"],
            summary["item_locked"],
            summary["pair_active20"],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor-support", action="store_true")
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument(
        "--title", type=Path, default=Path("/dev/shm/deezer_recsys25/title")
    )
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
