"""Measure whole-catalog retrieval from frozen title themes and test one outside-track admission."""

import argparse
from pathlib import Path

import numpy as np
from scipy import sparse
import torch
from torch import nn
from torch.nn import functional as F

from topic_votes import measures, title_neighbors, titles, write


def top(scores, width):
    ids, value = scores.indices, scores.data
    if len(ids) > width:
        threshold = np.partition(value, -width)[-width]
        keep = value >= threshold
        ids, value = ids[keep], value[keep]
    return ids[np.lexsort((ids, -value))[:width]]


def run(args):
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = args.root / "proc"
    folder = args.root / "title/out"
    args.out.mkdir(parents=True, exist_ok=True)
    names = titles(folder / "titles.parquet")
    name_to_id = {s: i for i, s in enumerate(names) if s}
    tid = np.asarray(
        [name_to_id.get(s, -1) for s in titles(proc / "train_meta.parquet")]
    )
    ptr = np.load(proc / "train_indptr.npy", mmap_mode="r")
    songs = np.load(proc / "train_indices.npy", mmap_mode="r")
    with np.load(proc / "holdout.npz") as h:
        aliases, hp, hid = (h[k] for k in ("pl", "hid_ptr", "hid_idx"))
    valid = tid >= 0
    valid[aliases] = False
    train = np.flatnonzero(valid & (np.diff(ptr) > 0))
    docs = np.bincount(tid[train], minlength=len(names))
    base = F.normalize(
        torch.as_tensor(
            np.array(np.load(folder / "title_emb.npy", mmap_mode="r")), device=device
        ).float(),
        dim=1,
    )
    state = torch.load(args.model, map_location="cpu", weights_only=True)
    net = nn.Sequential(
        nn.Linear(base.shape[1], 256),
        nn.LayerNorm(256),
        nn.GELU(),
        nn.Dropout(0.10),
        nn.Linear(256, sum(state["valid_centers"])),
    )
    net.load_state_dict(state["state"])
    net = net.to(device).eval()
    with torch.no_grad():
        topic = torch.cat([net(x).softmax(1).sqrt() for x in base.split(2048)])
    panels = {}
    qids = {}
    for part in ("development", "fixed", "reserve"):
        with np.load(args.heads / (part + ".npz")) as h:
            panels[part] = dict(h)
        f = panels[part]
        qids[part] = tid[aliases[f["rows"]]]
    queries = np.unique(
        np.concatenate(
            [qids[k][(f["scenario"] == 0) & (qids[k] >= 0)] for k, f in panels.items()]
        )
    )
    banks = title_neighbors(queries, np.flatnonzero(docs), base, topic, device)
    need = np.unique(
        np.concatenate([ids for table in banks.values() for ids, _ in table])
    )
    reduced = train[np.isin(tid[train], need)]
    x = sparse.csr_matrix(
        (np.ones(len(songs), np.float32), songs, ptr),
        shape=(len(tid), int(songs.max()) + 1),
    )[reduced, :8249131].tocsr()
    x.sum_duplicates()
    x.data.fill(1)
    incidence = sparse.csr_matrix(
        (
            np.ones(len(reduced), np.float32),
            (np.searchsorted(need, tid[reduced]), np.arange(len(reduced))),
        ),
        shape=(len(need), len(reduced)),
    )
    counts = (incidence @ x).tocsr()
    counts.sort_indices()
    del incidence, x
    result = {}
    cache = {name: {} for name in banks}
    for arm, table in banks.items():
        for title, (ids, w) in zip(queries, table, strict=True):
            coef = sparse.csr_matrix(
                (
                    (w / np.sqrt(docs[ids])).astype(np.float32),
                    (np.zeros(len(ids), int), np.searchsorted(need, ids)),
                ),
                shape=(1, len(need)),
            )
            values = (coef @ counts).tocsr()
            values.sort_indices()
            tracks = top(values, 200)
            vv = values.data[np.searchsorted(values.indices, tracks)].astype(np.float64)
            cache[arm][title] = (tracks, vv)
    for split, f in panels.items():
        y = [hid[hp[i] : hp[i + 1]] for i in f["rows"]]
        cases = {}
        thresholds = {}
        stand = {}
        for arm, table in cache.items():
            offers = np.full(len(y), -1, int)
            conf = np.zeros(len(y))
            stand[arm] = np.zeros((len(y), 4))
            for j in np.flatnonzero((f["scenario"] == 0) & (qids[split] >= 0)):
                tracks, v = table[qids[split][j]]
                positive = np.isin(tracks, y[j])
                outside = ~np.isin(tracks, f["broad_ids"][j])
                top100 = positive[:100]
                stand[arm][j] = [
                    top100.sum() / len(y[j]),
                    top100.sum(),
                    np.count_nonzero(top100 & outside[:100]),
                    outside[:100].sum(),
                ]
                # Test only top-five suggestions that are absent from the released top 120.
                sel = np.flatnonzero(outside[:5])
                if sel.size:
                    pos = sel[0]
                    offers[j] = tracks[pos]
                    prior = np.flatnonzero(tracks == f["final_ids"][j, -1])
                    conf[j] = (v[pos] - (v[prior[0]] if len(prior) else 0)) / max(
                        v[0], 1e-8
                    )
            cases[arm] = offers
            thresholds[arm] = conf

        def rank(arm, cut):
            new = f["final_ids"].copy()
            take = (cases[arm] >= 0) & (thresholds[arm] > cut)
            new[take, -1] = cases[arm][take]
            return new

        if split == "development":
            sel = np.flatnonzero(f["rows"] < 63500)
            grid = {
                t: measures(sel, f, y, rank("adapted", t))
                for t in (2.0, 0.80, 0.5, 0.25, 0.1, 0.0)
            }
            cut = max(grid, key=lambda t: (grid[t]["overall"]["harmonic"], t))
            result.update(
                selection=grid,
                chosen_threshold=cut,
                rule="One top-five title-only source candidate outside R16 top 120 may replace slot 50. Lock cutoff by R16 challenge score on rows 62000:63500, prefer no change on ties.",
            )
            write(args.out / "lock.json", result)
        idx = (
            np.flatnonzero(f["rows"] >= 63500)
            if split == "development"
            else np.arange(len(y))
        )
        label = "confirmation" if split == "development" else split
        titled = idx[f["scenario"][idx] == 0]
        result[label] = {}
        saved = {"parent": f["final_ids"][idx]}
        for arm in cases:
            tab = stand[arm][titled]
            output = rank(arm, cut)
            result[label][arm] = dict(
                recall100=float(tab[:, 0].mean()),
                hit_count=int(tab[:, 1].sum()),
                correct_outside_R16_120=int(tab[:, 2].sum()),
                outside_R16_120_count=int(tab[:, 3].sum()),
                admission=measures(idx, f, y, output),
                active_diagnostic=measures(idx, f, y, rank(arm, 0.25)),
            )
            saved[arm] = output[idx]
        result[label]["parent"] = measures(idx, f, y, f["final_ids"])
        result[label]["paired_novelty"] = {}
        for arm in ("adapted", "frozen"):
            gain = 0
            other = "adapted" if arm == "frozen" else "frozen"
            for j in titled:
                title = qids[split][j]
                if title in cache[arm]:
                    n = set(cache[arm][title][0][:100]) - set(
                        cache[other][title][0][:100]
                    )
                    gain += len(n.intersection(y[j]) - set(f["broad_ids"][j]))
            result[label]["paired_novelty"][arm] = gain
        np.savez_compressed(
            args.out / (label + "_ranks.npz"), rows=f["rows"][idx], **saved
        )
        write(args.out / "metrics.json", result)
        print(label, result[label]["adapted"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    p.add_argument(
        "--heads", type=Path, default=Path("/dev/shm/deezer_nonparam_gc/heads")
    )
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
