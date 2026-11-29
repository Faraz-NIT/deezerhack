"""Measure whether fresh-mask retrieval can add correct tracks to the released R16 top 50."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import xgboost as xgb

from train_remasked_recall_union import CATALOG, Donors, outcome, summary, top


def render(root, source, model, panel, split):
    official = split == "test"
    cache = root / "nn/out_v2"
    prefix = "test" if official else "holdout"
    native_ids = np.load(cache / (prefix + "_ix.npy"), mmap_mode="r")
    native_scores = np.load(cache / (prefix + "_sc.npy"), mmap_mode="r")
    queries = np.load(cache / ("q_" + prefix + ".npy"), mmap_mode="r")
    test_titles = (
        pq.read_table(root / "proc/test_meta.parquet", columns=["title"])
        .column(0)
        .to_pylist()
    )
    rows = panel["rows"]
    parent = panel["parent"]
    tail = np.empty((len(rows), 15), np.float32)
    proposals = {
        name: np.full((len(rows), 10), -1, np.int32) for name in ("donor", "native")
    }
    scores = {name: np.full((len(rows), 10), -np.inf, np.float32) for name in proposals}
    for start in range(0, len(rows), 96):
        batch = []
        for i in range(start, min(start + 96, len(rows))):
            r = rows[i]
            seed = panel["seeds"][i]
            ids = native_ids[r]
            valid = (ids >= 0) & (ids < CATALOG) & ~np.isin(ids, seed)
            matches, values = ids[valid][:400], native_scores[r][valid][:400]
            pool, features = source.row(
                panel["scenario"][i],
                panel["aliases"][i],
                seed,
                matches,
                values,
                queries[r],
                (test_titles[r] or "") if official else None,
                parent[i],
            )
            batch.append((pool, features))
        vals = model.inplace_predict(
            np.concatenate([x for _, x in batch]), validate_features=False
        )
        loc = 0
        for j, (pool, features) in enumerate(batch):
            i = start + j
            v = vals[loc : loc + len(pool)]
            loc += len(pool)
            tail[i] = v[np.searchsorted(pool, parent[i, 35:])]
            outside = ~np.isin(pool, parent[i])
            masks = {
                "donor": (features[:, 2] == 0)
                & ((features[:, 4] > 0) | (features[:, 6] > 0)),
                "native": features[:, 2] > 0,
            }
            for name, mask in masks.items():
                valid = outside & mask
                ids, sc = top(pool[valid], v[valid], 10)
                proposals[name][i, : len(ids)] = ids
                scores[name][i, : len(ids)] = sc
        if start % 1920 == 0:
            print(split, start, len(rows), flush=True)
    return tail, proposals, scores


def swap(parent, tail, offers, score, margin, budget):
    result = parent.copy()
    if not budget:
        return result
    order = np.argsort(tail, axis=1, kind="stable")[:, :budget]
    for i in range(len(parent)):
        for k, pos in enumerate(order[i]):
            if offers[i, k] < 0 or score[i, k] <= tail[i, pos] + margin:
                break
            result[i, 35 + pos] = offers[i, k]
    return result


def measure(p, rows, candidate, parent):
    values = outcome(p, rows, candidate)
    report = summary(p, rows, values)
    counts = np.zeros((2, 4), int)
    for j, i in enumerate(rows):
        before = set(parent[j])
        after = set(candidate[j])
        truth = set(p["hid_idx"][p["hid_ptr"][i] : p["hid_ptr"][i + 1]])
        c = [
            len((after - before) & truth),
            len((before - after) & truth),
            len(after - before),
            int(before != after),
        ]
        counts[0] += c
        if len(truth) > 50:
            counts[1] += c
    report["swaps"] = {
        label: dict(
            zip(
                ("correct_added", "correct_displaced", "slots", "playlists"),
                map(int, values),
                strict=True,
            )
        )
        for label, values in zip(("all", "long"), counts, strict=True)
    }
    return report


def extract(root, split, file, parent_key="late"):
    with np.load(file) as r:
        rows = r["rows"]
        keep = (
            (rows >= 62000) & (rows < 65000)
            if split == "development"
            else np.ones(len(rows), bool)
        )
        rows = rows[keep]
        parent = r[parent_key][keep]
    seeds = np.full((len(rows), 25), -1, np.int32)
    official = split == "test"
    if official:
        ptr = np.load(root / "proc/test_indptr.npy")
        idx = np.load(root / "proc/test_indices.npy")
        title = (
            pq.read_table(root / "proc/test_meta.parquet", columns=["title"])
            .column(0)
            .to_pylist()
        )
        case = {
            (0, True): 0,
            (1, True): 1,
            (5, False): 2,
            (10, False): 3,
            (10, True): 4,
            (25, True): 5,
        }
        scenes = np.array(
            [case[(ptr[r + 1] - ptr[r], title[r] is not None)] for r in rows]
        )
        aliases = np.full(len(rows), -1)
    else:
        h = np.load(root / "proc/holdout.npz")
        ptr, idx = h["seed_ptr"], h["seed_idx"]
        scenes, aliases = h["scenario"][rows], h["pl"][rows]
        hp, ht = h["hid_ptr"], h["hid_idx"]
        hidden = [np.unique(ht[hp[i] : hp[i + 1]]) for i in rows]
    for i, row in enumerate(rows):
        visible = idx[ptr[row] : ptr[row + 1]]
        seeds[i, : len(visible)] = visible
    output = dict(
        rows=rows, parent=parent, seeds=seeds, scenario=scenes, aliases=aliases
    )
    if not official:
        output.update(
            hid_ptr=np.r_[0, np.cumsum([len(x) for x in hidden])],
            hid_idx=np.concatenate(hidden),
        )
    return output


def run(args):
    args.out.mkdir(exist_ok=False, parents=True)
    locked = json.loads((args.study / "locked.json").read_text())["selected"]
    model = xgb.Booster()
    model.load_model(args.study / (locked + ".ubj"))
    model.set_param({"device": "cpu", "nthread": 3})
    source = Donors(args.root)
    panels = ("development", "fixed", "reserve", "test")
    report = {
        "fresh_model": locked,
        "baseline": "paired-taste R16",
        "policy": "Protect first 35 ranks. Select donor admissions by macro recall on selection, including zero; report native outsider control at matched threshold.",
    }
    for split in panels:
        p = extract(args.root, split, args.r16 / (split + "_ranks.npz"))
        tail, offers, scores = render(args.root, source, model, p, split)
        base = p["parent"]
        all_rows = np.arange(len(base))
        if split == "development":
            sel = all_rows[p["rows"] < 63500]
            confirm = all_rows[p["rows"] >= 63500]
            grid = []
            for budget in (0, 1, 3):
                for margin in (0.0, 0.06, 0.15, 0.30):
                    pred = swap(
                        base, tail, offers["donor"], scores["donor"], margin, budget
                    )
                    score = outcome(p, sel, pred[sel])
                    grid.append([float(score[:, 1].mean()), budget, margin])
            _, budget, margin = max(grid, key=lambda t: t[0])
            diagnostic = (budget, margin) if budget else (1, 0.06)
            report.update(grid=grid, selected=[budget, margin], diagnostic=diagnostic)
        ranks = {
            "selected": swap(
                base, tail, offers["donor"], scores["donor"], margin, budget
            ),
            "native_control": swap(
                base,
                tail,
                offers["native"],
                scores["native"],
                diagnostic[1],
                diagnostic[0],
            ),
            "donor_diagnostic": swap(
                base,
                tail,
                offers["donor"],
                scores["donor"],
                diagnostic[1],
                diagnostic[0],
            ),
        }
        if split == "test":
            report[split] = {}
            for key, values in ranks.items():
                diff = np.array(
                    [len(set(a) - set(b)) for a, b in zip(values, base, strict=True)]
                )
                for i, row in enumerate(values):
                    if (
                        len(set(row)) != 50
                        or row.min() < 0
                        or row.max() >= CATALOG
                        or np.intersect1d(row, p["seeds"][i]).size
                    ):
                        raise ValueError("Invalid personalized recommendations")
                report[split][key] = {
                    "replaced_slots": int(diff.sum()),
                    "changed_playlists": int((diff > 0).sum()),
                }
        else:
            ranks["parent"] = base
            for label, group in (
                (("selection", sel), ("confirmation", confirm))
                if split == "development"
                else ((split, all_rows),)
            ):
                report[label] = {
                    key: measure(p, group, values[group], base[group])
                    for key, values in ranks.items()
                }
            if (
                split == "fixed"
                and abs(
                    report[split]["parent"]["official_mix"]["score"] - 0.227868153103
                )
                > 1e-10
            ):
                raise ValueError("R16 fixed baseline mismatch")
        np.savez_compressed(args.out / (split + ".npz"), rows=p["rows"], **ranks)
        (args.out / "metrics.json").write_text(json.dumps(report, indent=2))
        print("finished", split, report["selected"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.home() / "dz")
    ap.add_argument("--study", type=Path, required=True)
    ap.add_argument(
        "--r16", type=Path, default=Path("/dev/shm/dz-paired-taste-r16/results")
    )
    ap.add_argument("--out", type=Path, required=True)
    run(ap.parse_args())
