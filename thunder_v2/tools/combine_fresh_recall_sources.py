"""Fit a common ranker for playlist, ALS and artist sources, then check a new locked cohort."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from train_remasked_recall_union import CATALOG, Donors, FEATURES, outcome, summary, top


NEW = (
    "als_available",
    "als_score",
    "als_outside_rank",
    "artist_prob",
    "artist_source_rank",
    "artist_in_source",
    "new_source_count",
)


def source_features(ids, native, direct, a_ids, a_scores, t_ids, t_scores):
    new = np.zeros((len(ids), len(NEW)), np.float32)
    pos = np.searchsorted(ids, a_ids)
    new[pos, 0] = 1
    new[pos, 1] = a_scores
    new[pos, 2] = 1 / np.sqrt(1 + np.arange(len(pos)))
    known = np.isfinite(direct)
    pos = np.searchsorted(ids, native[known])
    new[pos, 0] = 1
    new[pos, 1] = direct[known]
    pos = np.searchsorted(ids, t_ids)
    new[pos, 3] = t_scores
    new[pos, 4] = 1 / np.sqrt(1 + np.arange(len(pos)))
    new[pos, 5] = 1
    new[:, 6] = (new[:, 2] > 0).astype(int) + new[:, 5]
    return new


def prepare(args):
    # Preparation reads visible fields only; masks and gold are evaluated after selection.
    with np.load(args.fresh / "panels.npz") as f:
        rows, aliases, scenes, seeds = (
            f[k] for k in ("rows", "aliases", "scenario", "seeds")
        )
    with np.load(args.fresh / "native.npz") as f:
        native, sc = f["ids"], f["scores"]
    q = np.load(args.fresh / "queries.npy", mmap_mode="r")
    with np.load(args.als) as f:
        if not np.array_equal(rows, f["rows"]):
            raise ValueError("ALS row mismatch")
        ai, av, direct = f["ids"], f["scores"], f["on_native"]
        if ai.ndim == 3:
            method = list(f["names"].astype(str)).index("exposure_als")
            ai, av, direct = ai[method], av[method], direct[method]
    with np.load(args.artist) as f:
        if not np.array_equal(rows, f["rows"]) or not np.array_equal(
            aliases, f["aliases"]
        ):
            raise ValueError("Artist model row mismatch")
        ti, tv = f["ids"], f["scores"]
    if direct.shape != native.shape:
        raise ValueError(
            "ALS native scores must be aligned with all 400 native candidates"
        )
    source = Donors(args.root)
    all_features, all_ids, offsets = [], [], [0]
    for i, scene in enumerate(scenes):
        valid_a = (
            (ai[i] >= 0)
            & (ai[i] < CATALOG)
            & ~np.isin(ai[i], seeds[i])
            & np.isfinite(av[i])
        )
        valid_t = (
            (ti[i] >= 0)
            & (ti[i] < CATALOG)
            & ~np.isin(ti[i], seeds[i])
            & np.isfinite(tv[i])
        )
        a_ids, a_scores = ai[i, valid_a], av[i, valid_a]
        t_ids, t_scores = ti[i, valid_t], tv[i, valid_t]
        ids, x = source.row(
            scene,
            aliases[i],
            seeds[i],
            native[i],
            sc[i],
            q[i],
            extra_ids=np.r_[a_ids, t_ids],
        )
        new = source_features(ids, native[i], direct[i], a_ids, a_scores, t_ids, t_scores)
        all_ids.append(ids)
        all_features.append(np.column_stack([x, new]).astype(np.float16))
        offsets.append(offsets[-1] + len(ids))
        if (i + 1) % 4000 == 0:
            print("Prepared", len(offsets) - 1, offsets[-1], flush=True)
    np.save(args.out / "features.npy", np.concatenate(all_features))
    np.save(args.out / "ids.npy", np.concatenate(all_ids))
    np.save(args.out / "offsets.npy", np.array(offsets))
    print("Prepared full cohort", len(rows), offsets[-1], flush=True)


def models(folder, parent_dir, training):
    parent = xgb.Booster()
    parent.load_model(parent_dir / "ordinary.ubj")
    parent.set_param({"device": "cuda", "nthread": 3})
    if training is None:
        learned = xgb.Booster()
        learned.load_model(folder / "combined.ubj")
    else:
        x, y = training
        data = xgb.DMatrix(x, label=y, feature_names=list(FEATURES + NEW), nthread=3)
        learned = xgb.train(
            dict(
                objective="binary:logistic",
                max_depth=6,
                eta=0.09,
                subsample=0.9,
                colsample_bytree=0.9,
                max_bin=96,
                tree_method="hist",
                device="cuda",
                nthread=3,
                seed=21672,
            ),
            data,
            num_boost_round=130,
        )
        learned.save_model(folder / "combined.ubj")
    learned.set_param({"device": "cpu", "nthread": 3})
    return parent, learned


def rank_rows(x, ids, ptr, rows, original, learned):
    result = {
        k: []
        for k in (
            "parent",
            "old_sources",
            "combined",
            "no_als_outsiders",
            "no_artist_outsiders",
        )
    }
    for left in range(0, len(rows), 192):
        block = rows[left : left + 192]
        start, stop = ptr[block[0]], ptr[block[-1] + 1]
        xf = x[start:stop]
        # Replay the original GPU DMatrix scoring path, including floating-point ties.
        parent_batch = xgb.DMatrix(
            np.ascontiguousarray(xf[:, : len(FEATURES)]),
            feature_names=list(FEATURES),
            nthread=3,
        )
        base_score = original.predict(parent_batch)
        full_score = learned.inplace_predict(xf, validate_features=False)
        for i in block:
            loc = slice(ptr[i] - start, ptr[i + 1] - start)
            feats = xf[loc]
            songs = ids[ptr[i] : ptr[i + 1]]
            old = (feats[:, 2] > 0) | (feats[:, 4] > 0) | (feats[:, 6] > 0)
            a = feats[:, len(FEATURES) + 2] > 0
            t = feats[:, len(FEATURES) + 5] > 0
            f = full_score[loc]
            result["parent"].append(top(songs[old], base_score[loc][old], 50)[0])
            result["old_sources"].append(top(songs[old], f[old], 50)[0])
            result["combined"].append(top(songs, f, 50)[0])
            result["no_als_outsiders"].append(top(songs[old | t], f[old | t], 50)[0])
            result["no_artist_outsiders"].append(top(songs[old | a], f[old | a], 50)[0])
    return {k: np.array(v) for k, v in result.items()}


def paired(p, rows, new, old, new_values, old_values):
    counts = np.zeros((2, 4), dtype=int)
    for j, i in enumerate(rows):
        a, b = set(new[j]), set(old[j])
        truth = set(p["hid_idx"][p["hid_ptr"][i] : p["hid_ptr"][i + 1]])
        changes = [len((a - b) & truth), len((b - a) & truth), len(a - b), int(a != b)]
        counts[0] += changes
        if len(truth) > 50:
            counts[1] += changes
    delta = new_values[:, 1] - old_values[:, 1]
    rng = np.random.default_rng(81019)
    boot = np.array(
        [delta[rng.integers(len(delta), size=len(delta))].mean() for _ in range(1500)]
    )
    return {
        "macro_recall_delta": float(delta.mean()),
        "paired_95": np.quantile(boot, [0.025, 0.975]).tolist(),
        "all": counts[0].tolist(),
        "over_50_hidden": counts[1].tolist(),
        "count_order": [
            "gained_hits",
            "displaced_hits",
            "new_slots",
            "changed_playlists",
        ],
    }


def study(args):
    x, ids, offsets = (
        np.load(args.out / (k + ".npy"), mmap_mode="r")
        for k in ("features", "ids", "offsets")
    )
    with np.load(args.fresh / "panels.npz") as f:
        p = dict(f)
    lock = args.study / "locked.json"
    if args.lockbox:
        if np.unique(p["role"]).tolist() != ["lockbox"]:
            raise ValueError("Expected the segregated fourth cohort")
        recipe = json.loads(lock.read_text())
        with (args.study / "combined.ubj").open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != recipe["weights_sha256"]:
                raise ValueError("Changed frozen weights")
        selected = recipe["selected"]
        parent, learned = models(args.study, args.parent, None)
        samples = ("lockbox",)
        with np.load(args.original / "panels.npz") as f:
            if np.intersect1d(f["aliases"], p["aliases"]).size:
                raise ValueError("Fourth cohort shares original playlist identities")
    else:
        fit = np.flatnonzero(p["role"] == "fit")
        if not np.array_equal(fit, np.arange(len(fit))):
            raise ValueError("Wrong training layout")
        end = offsets[len(fit)]
        y = np.empty(end, np.uint8)
        for i in fit:
            sl = slice(offsets[i], offsets[i + 1])
            y[sl] = np.isin(
                ids[sl], p["hid_idx"][p["hid_ptr"][i] : p["hid_ptr"][i + 1]]
            )
        parent, learned = models(args.study, args.parent, (x[:end], y))
        samples = ("selection", "audit")
        selected = None
    report = {}
    for section in samples:
        rows = np.flatnonzero(p["role"] == section)
        pred = rank_rows(x, ids, offsets, rows, parent, learned)
        vals = {k: outcome(p, rows, v) for k, v in pred.items()}
        rec = {k: summary(p, rows, v) for k, v in vals.items()}
        if section == "selection":
            selected = max(
                ("parent", "old_sources", "combined"),
                key=lambda k: rec[k]["plain"]["recall"],
            )
            with (args.study / "combined.ubj").open("rb") as f:
                digest = file_digest(f, "sha256").hexdigest()
            lock.write_text(
                json.dumps(
                    {
                        "selected": selected,
                        "weights_sha256": digest,
                        "criterion": "Selection arithmetic-mean Recall@50",
                        "training_groups": len(fit),
                        "training_candidates": int(end),
                        "features": FEATURES + NEW,
                        "selection": rec,
                    },
                    indent=2,
                )
            )
        if section == "audit":
            with np.load(args.parent / "audit_ranks.npz") as prev:
                if not np.array_equal(prev["ordinary"], pred["parent"]):
                    raise ValueError("Original fresh-ranker replay mismatch")
        rec["selected"] = selected
        rec["vs_parent"] = paired(
            p, rows, pred[selected], pred["parent"], vals[selected], vals["parent"]
        )
        rec["added_sources"] = paired(
            p,
            rows,
            pred["combined"],
            pred["old_sources"],
            vals["combined"],
            vals["old_sources"],
        )
        report[section] = rec
        np.savez_compressed(
            args.out / (section + "_ranks.npz"),
            rows=p["rows"][rows],
            aliases=p["aliases"][rows],
            parent=pred["parent"],
            old_sources=pred["old_sources"],
            selected=pred[selected],
            combined=pred["combined"],
        )
        (args.out / "metrics.json").write_text(json.dumps(report, indent=2))
        print(section, selected, rec[selected]["plain"], rec["vs_parent"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.home() / "dz")
    for arg in ("fresh", "out", "als", "artist", "study", "parent", "original"):
        ap.add_argument("--" + arg, type=Path, required=True)
    ap.add_argument("--lockbox", action="store_true")
    ap.add_argument("--prepared", action="store_true")
    args = ap.parse_args()
    if not args.prepared:
        args.out.mkdir(parents=True, exist_ok=False)
        prepare(args)
    study(args)
