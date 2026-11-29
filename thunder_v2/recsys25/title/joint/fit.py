"""Fit matched title-only rankers on native and full-catalog title suggestions."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy import sparse
import torch
from torch import nn
from torch.nn import functional as F
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from topic_votes import measures, title_neighbors, titles, write


CATALOG = 8249131
DEPTH = 150
GRID = (0.0, 0.10, 0.25, 0.50, 0.75, 1.0)
STATS = ("rank", "logvote", "relative_vote", "support", "best_fraction")
BASE = (
    "native_member",
    "native_rank",
    "native_strength",
    "native_dot",
    "native_dot_delta",
    "log_popularity_rank",
    "log_train_frequency",
    "log_exact_title_track",
    "exact_title_track_fraction",
    "log_title_support",
    "log_title_word_count",
    "native_artist_support",
    "native_album_support",
)


def training_slates(args, scenario):
    inputs = [(args.separate, 70000, 80000), (args.early, 60000, 62000)]
    out = defaultdict(list)
    for filename, lo, hi in inputs:
        with np.load(filename) as z:
            all_rows = z["rows"]
            use = (all_rows >= lo) & (all_rows < hi) & (scenario[all_rows] == 0)
            rows = all_rows[use]
            ids = z["ids"][use, :120]
            if np.any(ids < 0) or not np.array_equal(ids[:, :50], z["final_ids"][use]):
                raise ValueError(
                    "Dense title-only head failed exact published R16 replay"
                )
            for k, v in dict(
                rows=rows,
                broad_ids=ids,
                broad_scores=z["scores"][use, :120],
                final_ids=ids[:, :50],
                scenario=scenario[rows],
            ).items():
                out[k].append(v)
    return {k: np.concatenate(v) for k, v in out.items()}


def retrieve(coef, ids, count, doc_ids, seen, acc):
    touched = []
    # Float32 votes sum in the same ascending donor-title order as the matched catalog test.
    for j in np.argsort(ids):
        r = doc_ids[j]
        a, b = count.indptr[r : r + 2]
        songs = count.indices[a:b]
        new = songs[~seen[songs]]
        if len(new):
            touched.append(new)
            seen[new] = True
        acc[songs] += coef[j] * count.data[a:b]
    if not touched:
        return np.empty(0, np.int32)
    union = np.concatenate(touched)
    score = acc[union]
    seen[union] = False
    acc[union] = 0
    if len(union) > DEPTH:
        threshold = np.partition(score, -DEPTH)[-DEPTH]
        ok = score >= threshold
        union, score = union[ok], score[ok]
    return union[np.lexsort((union, -score))[:DEPTH]]


def lookup(count, row, targets):
    a, b = count.indptr[row : row + 2]
    tids = count.indices[a:b]
    val = np.zeros(len(targets), np.float32)
    if len(tids):
        p = np.searchsorted(tids, targets).clip(max=len(tids) - 1)
        ok = tids[p] == targets
        val[ok] = count.data[a + p[ok]]
    return val


def votes(targets, top, ids, weights, count, docs):
    total = np.zeros(len(targets), np.float32)
    best = total.copy()
    support = total.copy()
    for row, w in zip(ids, weights, strict=True):
        v = lookup(count, row, targets)
        contribution = w * v
        total += contribution
        best = np.maximum(best, contribution)
        support += v > 0
    rank = np.full(len(targets), DEPTH + 1, np.float32)
    rank[np.searchsorted(targets, top)] = np.arange(1, len(top) + 1)
    return np.column_stack(
        (
            np.log1p(rank),
            np.log1p(total),
            total / max(total.max(), 1.0e-8),
            support,
            best / np.maximum(total, 1.0e-8),
        )
    ).astype(np.float32)


def title_tables(root, model_file, panels, qtid, tid, train, ptr, songs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = F.normalize(
        torch.as_tensor(
            np.load(root / "title/out/title_emb.npy"), device=device
        ).float(),
        dim=1,
    )
    checkpoint = torch.load(model_file, map_location="cpu", weights_only=True)
    net = nn.Sequential(
        nn.Linear(base.shape[1], 256),
        nn.LayerNorm(256),
        nn.GELU(),
        nn.Dropout(0.10),
        nn.Linear(256, sum(checkpoint["valid_centers"])),
    )
    net.load_state_dict(checkpoint["state"])
    net.to(device).eval()
    with torch.no_grad():
        topic = torch.cat([net(x).softmax(1).sqrt() for x in base.split(2048)])
    request = defaultdict(list)
    for part, p in panels.items():
        for j in np.flatnonzero((p["scenario"] == 0) & (qtid[part] >= 0)):
            request[qtid[part][j]].append(p["broad_ids"][j])
    qs = np.array(sorted(request))
    docs = np.bincount(tid[train], minlength=len(base))
    banks = title_neighbors(qs, np.flatnonzero(docs), base, topic, device)
    donor_titles = np.unique(
        np.r_[qs, np.concatenate([ids for tab in banks.values() for ids, _ in tab])]
    )
    reduced = train[np.isin(tid[train], donor_titles)]
    raw = sparse.csr_matrix(
        (np.ones(len(songs), np.float32), songs, ptr),
        shape=(len(tid), int(songs.max()) + 1),
    )
    x = raw[reduced, :CATALOG].tocsr()
    x.sum_duplicates()
    x.data.fill(1)
    g = sparse.csr_matrix(
        (
            np.ones(len(reduced), np.float32),
            (np.searchsorted(donor_titles, tid[reduced]), np.arange(len(reduced))),
        ),
        shape=(len(donor_titles), len(reduced)),
    )
    counts = (g @ x).tocsr()
    counts.sort_indices()
    del raw, g, x
    seen = np.zeros(CATALOG, bool)
    acc = np.zeros(CATALOG, np.float32)
    tables = {}
    for i, q in enumerate(qs):
        top = {}
        contexts = {}
        for arm in ("frozen", "adapted"):
            ids, w = banks[arm][i]
            ix = np.searchsorted(donor_titles, ids)
            coef = (w / np.sqrt(docs[ids])).astype(np.float32)
            top[arm] = retrieve(coef, ids, counts, ix, seen, acc)
            contexts[arm] = (ix, coef)
        targets = np.unique(
            np.concatenate([*request[q], top["frozen"], top["adapted"]])
        )
        stat = {}
        for arm in top:
            ix, coef = contexts[arm]
            stat[arm] = votes(targets, top[arm], ix, coef, counts, docs)
        exact = lookup(counts, np.searchsorted(donor_titles, q), targets)
        tables[q] = (targets, top, stat, exact)
        if (i + 1) % 500 == 0:
            print("Full catalog title rows", i + 1, len(qs), flush=True)
    return tables, docs


def group_counts(values, reference):
    refs, n = np.unique(reference[reference >= 0], return_counts=True)
    if not len(refs):
        return np.zeros(len(values))
    pos = np.searchsorted(refs, values).clip(max=len(refs) - 1)
    return np.where(refs[pos] == values, n[pos], 0)


def examples(
    part, p, qt, tables, docs, names, qvec, item, bias, pop, freq, artist, album
):
    rows = {}
    for j in np.flatnonzero((p["scenario"] == 0) & (qt >= 0)):
        q = qt[j]
        all_ids, top, voteset, exact = tables[q]
        native = p["broad_ids"][j]
        ids = np.unique(np.concatenate((native, top["frozen"], top["adapted"])))
        mapping = np.searchsorted(all_ids, ids)
        pos = np.searchsorted(ids, native)
        n = len(ids)
        r = np.full(n, 151)
        r[pos] = np.arange(1, len(native) + 1)
        pscore = p["broad_scores"][j].astype(np.float64)
        span = max(pscore[19] - pscore[99], 1e-6)
        prior = np.full(n, min(-0.30, (pscore[-1] - pscore[49]) / span - 0.02))
        prior[pos] = ((pscore - pscore[49]) / span).clip(-5, 8)
        dot = (
            np.einsum(
                "ij,j->i",
                item[ids].astype(np.float32),
                qvec[p["rows"][j]].astype(np.float32),
            )
            + bias[ids]
        )
        exact_cnt = exact[mapping]
        xb = np.column_stack(
            (
                r <= 120,
                np.log1p(r),
                prior,
                dot,
                dot - dot[pos[49]],
                np.log1p(np.maximum(0, pop[ids])),
                np.log1p(freq[ids]),
                np.log1p(exact_cnt),
                exact_cnt / max(docs[q], 1),
                np.full(n, np.log1p(docs[q])),
                np.full(n, np.log1p(len(names[q].split()))),
                group_counts(artist[ids], artist[native[:50]]),
                group_counts(album[ids], album[native[:50]]),
            )
        ).astype(np.float32)
        vf, va = voteset["frozen"][mapping], voteset["adapted"][mapping]
        x = np.column_stack((xb, vf, va, va[:, 2] - vf[:, 2], va[:, 3] - vf[:, 3]))
        included = (r <= 120) | np.isin(ids, top["frozen"])
        rows[j] = (ids, x, included, pos, prior)
    return rows


def fit(p, data, gold, arm, frozen_width=len(BASE) + len(STATS)):
    xx = []
    yy = []
    ww = []
    for j, (ids, x, inc, _, _) in data.items():
        take = inc if arm == "frozen" else np.ones(len(ids), bool)
        vals = x[take, :frozen_width] if arm == "frozen" else x[take]
        xx.append(vals)
        yy.append(np.isin(ids[take], gold[j]))
        ww.append(np.full(np.sum(take), 1 / np.sqrt(max(len(gold[j]), 1))))
    y = np.concatenate(yy)
    w = np.concatenate(ww)
    m = xgb.train(
        {
            "objective": "binary:logistic",
            "tree_method": "hist",
            "max_bin": 64,
            "eta": 0.07,
            "max_depth": 3,
            "min_child_weight": 35,
            "lambda": 12,
            "subsample": 0.90,
            "colsample_bytree": 0.86,
            "seed": 7321,
            "nthread": 3,
        },
        xgb.DMatrix(np.concatenate(xx), label=y, weight=w / w.mean()),
        num_boost_round=90,
    )
    return m, dict(queries=len(data), candidates=len(y), positives=int(y.sum()))


def scores(model, data, arm, frozen_width=len(BASE) + len(STATS)):
    widths = []
    batches = []
    groups = []
    for j, (ids, x, frozen, pos, prior) in data.items():
        take = frozen if arm == "frozen" else np.ones(len(ids), bool)
        widths.append(take.sum())
        batches.append(
            x[take, :frozen_width] if arm == "frozen" else x[take]
        )
        groups.append(
            (
                j,
                ids[take],
                np.searchsorted(np.flatnonzero(take), pos),
                prior[take],
                frozen[take],
            )
        )
    values = model.inplace_predict(np.concatenate(batches), predict_type="margin")
    output = {}
    for (j, ids, pos, prior, frozen), v in zip(
        groups, np.split(values, np.cumsum(widths)[:-1]), strict=True
    ):
        native = v[pos]
        norm = (v - np.median(native[39:60])) / max(
            np.quantile(native, 0.85) - np.quantile(native, 0.15), 0.05
        )
        output[j] = (ids, norm, prior, frozen)
    return output


def rank(p, data, strength, restrict=False):
    output = p["final_ids"].copy()
    if not strength:
        return output
    for j, (ids, v, prior, inc) in data.items():
        s = (1 - strength) * prior + strength * v
        if restrict:
            s = np.where(inc, s, -np.inf)
        output[j] = ids[np.lexsort((ids, -s))[:50]]
    return output


def main(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    root = args.root
    proc = root / "proc"
    torch.set_num_threads(2)
    with np.load(proc / "holdout.npz") as h:
        alias, sc, hp, hid = (h[k] for k in ("pl", "scenario", "hid_ptr", "hid_idx"))
    p = {"train": training_slates(args, sc)}
    for part in ("development", "fixed", "reserve"):
        with np.load(args.heads / (part + ".npz")) as z:
            p[part] = dict(z)
        if not np.array_equal(p[part]["final_ids"], p[part]["broad_ids"][:, :50]):
            raise ValueError(part)
    names = titles(root / "title/out/titles.parquet")
    mapping = {s: i for i, s in enumerate(names) if s}
    tid = np.array([mapping.get(s, -1) for s in titles(proc / "train_meta.parquet")])
    ptr = np.load(proc / "train_indptr.npy", mmap_mode="r")
    songs = np.load(proc / "train_indices.npy", mmap_mode="r")
    valid = (tid >= 0) & (np.diff(ptr) > 0)
    valid[alias] = False
    train = np.flatnonzero(valid)
    qt = {part: tid[alias[a["rows"]]] for part, a in p.items()}
    tables, docs = title_tables(root, args.model, p, qt, tid, train, ptr, songs)
    nnroot = root / "nn/out_v2"
    qvec, item, bias = (
        np.load(nnroot / k, mmap_mode="r")
        for k in ("q_holdout.npy", "item_emb.npy", "item_bias.npy")
    )
    pop, artist, album = (
        np.load(proc / k, mmap_mode="r")
        for k in ("track_poprank.npy", "track_artist.npy", "track_album.npy")
    )
    with np.load(root / "feat/item_stats.npz") as z:
        freq = z["cnt"]
    gold = {
        part: [hid[hp[i] : hp[i + 1]] for i in panel["rows"]]
        for part, panel in p.items()
    }
    features = {
        part: examples(
            part,
            panel,
            qt[part],
            tables,
            docs,
            names,
            qvec,
            item,
            bias,
            pop,
            freq,
            artist,
            album,
        )
        for part, panel in p.items()
    }
    report = dict(
        train_ranges=[[60000, 62000], [70000, 80000]],
        donors=len(train),
        excluded_raw_donors=len(alias),
        features=list(BASE)
        + ["frozen_" + s for s in STATS]
        + ["theme_" + s for s in STATS]
        + ["relative_vote_delta", "support_delta"],
        grid=GRID,
        source="Frozen content-topic adapter; per query candidate union of R16 top 120 and source top 150; both arms use frozen native logits on new songs. Both protect unmodified non-title playlists.",
        selection="62k:63.5k, by highest official-mix harmonic, prefer zero or smaller strength",
        fit={},
    )
    models = {}
    for arm in ("frozen", "topic"):
        models[arm], report["fit"][arm] = fit(
            p["train"], features["train"], gold["train"], arm
        )
        models[arm].save_model(out / (arm + ".ubj"))
    print("Fitted", report["fit"], flush=True)
    for part in ("development", "fixed", "reserve"):
        panel = p[part]
        vals = {arm: scores(m, features[part], arm) for arm, m in models.items()}
        if part == "development":
            sel = np.flatnonzero(panel["rows"] < 63500)
            grid = {
                arm: {
                    w: measures(sel, panel, gold[part], rank(panel, v, w)) for w in GRID
                }
                for arm, v in vals.items()
            }
            chosen = {
                arm: max(g, key=lambda w: (g[w]["overall"]["harmonic"], -w))
                for arm, g in grid.items()
            }
            report.update(chosen=chosen, selection_results=grid)
            write(out / "lock.json", report)
        use = (
            np.flatnonzero(panel["rows"] >= 63500)
            if part == "development"
            else np.arange(len(panel["rows"]))
        )
        role = "confirmation" if part == "development" else part
        answers = {
            "parent": panel["final_ids"],
            "locked": rank(panel, vals["topic"], chosen["topic"]),
            "frozen_locked": rank(panel, vals["frozen"], chosen["frozen"]),
            "frozen_matched": rank(panel, vals["frozen"], chosen["topic"]),
            "topic_frozen_pool": rank(panel, vals["topic"], chosen["topic"], True),
            "topic_025": rank(panel, vals["topic"], 0.25),
            "frozen_025": rank(panel, vals["frozen"], 0.25),
        }
        report[role] = {}
        for arm, ranking in answers.items():
            v = measures(use, panel, gold[part], ranking)
            novel = correct = 0
            for i in use[panel["scenario"][use] == 0]:
                outside = np.setdiff1d(ranking[i], panel["broad_ids"][i])
                novel += len(outside)
                correct += int(np.isin(outside, gold[part][i]).sum())
            v.update(outside_native_120=novel, correct_outside_native_120=correct)
            report[role][arm] = v
        np.savez_compressed(
            out / (role + "_ranks.npz"),
            rows=panel["rows"][use],
            **{k: r[use] for k, r in answers.items()},
        )
        write(out / "metrics.json", report)
        print(role, chosen, report[role]["locked"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    p.add_argument(
        "--heads", type=Path, default=Path("/dev/shm/deezer_nonparam_gc/heads")
    )
    p.add_argument(
        "--separate",
        type=Path,
        default=Path("/dev/shm/deezer_native_cutoff_pairs/r16/separate_head.npz"),
    )
    p.add_argument(
        "--early",
        type=Path,
        default=Path("/dev/shm/deezer_native_cutoff_pairs/r16/development_head.npz"),
    )
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())
