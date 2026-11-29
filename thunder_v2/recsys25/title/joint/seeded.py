"""Test seed-conditioned donor title votes on the title + first ten scenario."""

import argparse
from pathlib import Path

import numpy as np
from scipy import sparse
import torch
from torch import nn
from torch.nn import functional as F

from fit import CATALOG, fit, group_counts, rank, scores
from topic_votes import (
    DISCOUNT,
    content_vectors,
    measures,
    title_neighbors,
    titles,
    write,
)

SCENE = 4
GRID = (0.0, 0.025, 0.075, 0.15, 0.30, 0.50, 0.75)
FEATURES = (
    "native_rank",
    "native_strength",
    "native_dot",
    "native_dot_delta",
    "log_poprank",
    "seed_cosine",
    "max_seed_cosine",
    "seed_artist_support",
    "seed_album_support",
    "log_title_frequency",
    "log_title_words",
    "log_frozen_raw_vote",
    "log_frozen_conditioned_vote",
    "frozen_conditioned_rank",
    "frozen_seed_weight_ratio",
)
EXTRA = (
    "log_theme_raw_vote",
    "log_theme_conditioned_vote",
    "theme_conditioned_rank",
    "theme_seed_weight_ratio",
    "candidate_joint_theme",
    "candidate_title_theme",
    "seed_title_agreement",
    "title_theme_confidence",
)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def top_idx(ids, value, k):
    if len(ids) > k:
        bound = np.partition(value, -k)[-k]
        idx = np.flatnonzero(value >= bound)
    else:
        idx = np.arange(len(ids))
    return idx[np.lexsort((ids[idx], -value[idx]))[:k]]


def prepare(root, checkpoint_file, panels, qids, tid, donors, ptr, songs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    docs = np.bincount(tid[donors], minlength=int(tid.max()) + 1)
    emb = F.normalize(
        torch.as_tensor(
            np.load(root / "title/out/title_emb.npy"), device=device
        ).float(),
        dim=1,
    )
    docs = np.pad(docs, (0, len(emb) - len(docs)))
    ck = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
    centers = ck["centers"][np.asarray(ck["valid_centers"])].numpy()
    net = nn.Sequential(
        nn.Linear(emb.shape[1], 256),
        nn.LayerNorm(256),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(256, len(centers)),
    )
    net.load_state_dict(ck["state"])
    net.to(device).eval()
    with torch.no_grad():
        post = torch.cat([net(x).softmax(1).sqrt() for x in emb.split(2048)])
    queries = np.unique(
        np.concatenate(
            [
                qids[k][(p["scenario"] == SCENE) & (qids[k] >= 0)]
                for k, p in panels.items()
            ]
        )
    )
    src = title_neighbors(queries, np.flatnonzero(docs), emb, post, device)
    sample = np.random.default_rng(8131).choice(
        donors, min(len(donors), 215000), replace=False
    )
    observed, mode = content_vectors(root, sample, ptr, songs, device)
    centroid = torch.zeros((len(emb), observed.shape[1]), device=device)
    centroid.index_add_(0, torch.as_tensor(tid[sample], device=device), observed)
    centroid = F.normalize(centroid, dim=1).cpu().numpy()
    support = np.bincount(tid[sample], minlength=len(emb))
    posterior = post.square().cpu().numpy()
    need = np.unique(
        np.concatenate([ids[:24] for group in src.values() for ids, _ in group])
    )
    reduced = donors[np.isin(tid[donors], need)]
    x = sparse.csr_matrix(
        (np.ones(len(songs), np.float32), songs, ptr),
        shape=(len(tid), int(songs.max()) + 1),
    )[reduced, :CATALOG].tocsr()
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
    del incidence, x
    donor_songs = {}
    for i, name in enumerate(need):
        a, b = counts.indptr[i : i + 2]
        ids, val = counts.indices[a:b], counts.data[a:b]
        take = top_idx(ids, val, 96)
        donor_songs[name] = (ids[take], val[take] / np.sqrt(docs[name]))
    del counts
    tables = {}
    for i, q in enumerate(queries):
        tables[q] = {}
        for arm, group in src.items():
            ids, weights = group[i]
            ids = ids[:24]
            entries = [donor_songs[g] for g in ids]
            tracks, inv = np.unique(
                np.concatenate([e[0] for e in entries]), return_inverse=True
            )
            offsets = np.repeat(
                np.arange(len(ids), dtype=np.int8), [len(e[0]) for e in entries]
            )
            values = (
                np.concatenate([e[1] for e in entries]).astype(np.float32)
                * weights[offsets]
            )
            tables[q][arm] = (ids, tracks, inv.astype(np.int32), offsets, values)
    print("Built conditional title banks", len(queries), len(need), mode, flush=True)
    return tables, docs, centroid, support, posterior, centers


def vote(bank, seed, seed_ids, empirical, support):
    donors, tracks, inv, offsets, value = bank
    agreement = empirical[donors] @ seed
    # A donor with sparse evidence receives an agreement weight shrunk toward one.
    reliability = support[donors] / (support[donors] + 3)
    weights = np.exp(np.clip(5 * agreement * reliability, -3, 3))
    ordinary = np.bincount(inv, weights=value, minlength=len(tracks))
    gated = np.bincount(inv, weights=value * weights[offsets], minlength=len(tracks))
    allowed = ~np.isin(tracks, seed_ids)
    eligible = tracks[allowed]
    rawtop = eligible[top_idx(eligible, ordinary[allowed], 100)]
    top = eligible[top_idx(eligible, gated[allowed], 100)]
    rank = np.full(len(tracks), 101)
    rank[np.searchsorted(tracks, top)] = np.arange(1, len(top) + 1)
    return (
        tracks,
        top,
        rawtop,
        np.column_stack(
            (
                np.log1p(ordinary),
                np.log1p(gated),
                np.log1p(rank),
                np.log(np.maximum(gated, 1e-8) / np.maximum(ordinary, 1e-8)),
            )
        ),
    )


def expand(ids, table):
    tracks, top, _, feats = table
    out = np.zeros((len(ids), 4), np.float32)
    out[:, 2] = np.log1p(101)
    if len(tracks):
        ix = np.searchsorted(tracks, ids).clip(max=len(tracks) - 1)
        hit = tracks[ix] == ids
        out[hit] = feats[ix[hit]]
    return out


def examples(panel, qtid, names, prepared, storage, query_gold, seeds):
    tables, docs, empirical, support, post, centers = prepared
    qvec, item, bias, pop, artist, album, codes, scale = storage
    result, diagnostics = {}, {}
    for j in np.flatnonzero((panel["scenario"] == SCENE) & (qtid >= 0)):
        q = qtid[j]
        native = panel["broad_ids"][j]
        sid = seeds[j]
        seed_vecs = unit(codes[sid].astype(np.float32)) * (scale[sid] > 0).reshape(
            -1, 1
        )
        seed = unit(seed_vecs.mean(axis=0))
        vt = {a: vote(t, seed, sid, empirical, support) for a, t in tables[q].items()}
        ids = np.unique(np.r_[native, vt["frozen"][1], vt["adapted"][1]])
        pos = np.searchsorted(ids, native)
        native_value = panel["broad_scores"][j].astype(float)
        span = max(native_value[19] - native_value[99], 1e-6)
        prior = np.full(
            len(ids), min(-0.30, (native_value[-1] - native_value[49]) / span - 0.02)
        )
        prior[pos] = ((native_value - native_value[49]) / span).clip(-5, 8)
        native_rank = np.full(len(ids), 151)
        native_rank[pos] = np.arange(1, len(native) + 1)
        dot = (
            item[ids].astype(np.float32) @ qvec[panel["rows"][j]].astype(np.float32)
            + bias[ids]
        )
        content = unit(codes[ids].astype(np.float32)) * (scale[ids] > 0).reshape(-1, 1)
        base = np.column_stack(
            (
                np.log1p(native_rank),
                prior,
                dot,
                dot - dot[pos[49]],
                np.log1p(np.maximum(0, pop[ids])),
                content @ seed,
                (content @ seed_vecs.T).max(1),
                group_counts(artist[ids], artist[sid]),
                group_counts(album[ids], album[sid]),
                np.full(len(ids), np.log1p(docs[q])),
                np.full(len(ids), np.log1p(len(names[q].split()))),
            )
        )
        visible_logits = centers @ seed / 0.08
        visible = np.exp(visible_logits - visible_logits.max())
        visible /= visible.sum()
        joint = np.sqrt(visible * post[q])
        agree = joint.sum()
        extra = np.column_stack(
            (
                content @ unit(joint @ centers),
                content @ unit(post[q] @ centers),
                np.full(len(ids), agree),
                np.full(len(ids), post[q].max()),
            )
        )
        x = np.column_stack(
            (base, expand(ids, vt["frozen"]), expand(ids, vt["adapted"]), extra)
        ).astype(np.float32)
        inc = (native_rank <= 120) | np.isin(ids, vt["frozen"][1])
        result[j] = (ids, x, inc, pos, prior)
        d = {}
        for a, t in vt.items():
            for label, offers in (("raw", t[2]), ("conditioned", t[1])):
                hit = np.isin(offers, query_gold[j])
                d[a + "_" + label] = [
                    hit.sum() / len(query_gold[j]),
                    hit.sum(),
                    (hit & ~np.isin(offers, native)).sum(),
                ]
        diagnostics[j] = d
    return result, diagnostics


def evaluate(index, panel, gold, ranked):
    v = measures(index, panel, gold, ranked)
    ids = index[panel["scenario"][index] == SCENE]
    s = []
    outside = correct = 0
    for j in ids:
        hit = np.isin(ranked[j], gold[j])
        s.append(
            (
                hit @ DISCOUNT / DISCOUNT[: min(50, len(gold[j]))].sum(),
                hit.sum() / len(gold[j]),
            )
        )
        new = ~np.isin(ranked[j], panel["broad_ids"][j])
        outside += new.sum()
        correct += (new & hit).sum()
    n, r = np.mean(s, axis=0)
    v.update(
        scenario=dict(
            rows=len(s),
            ndcg=float(n),
            recall=float(r),
            harmonic=float(2 * n * r / (n + r)),
        ),
        outside_native_120=int(outside),
        correct_outside_native_120=int(correct),
    )
    return v


def main(args):
    torch.set_num_threads(2)
    out, root = args.out, args.root
    out.mkdir(parents=True, exist_ok=True)
    proc = root / "proc"
    with np.load(proc / "holdout.npz") as h:
        alias, scene, hp, hidden, sp, seed = (
            h[k]
            for k in ("pl", "scenario", "hid_ptr", "hid_idx", "seed_ptr", "seed_idx")
        )
    panels = {}
    for part, path in [("train", args.training)] + [
        (k, args.heads / (k + ".npz")) for k in ("development", "fixed", "reserve")
    ]:
        with np.load(path) as z:
            p = {k: z[k] for k in ("rows", "broad_ids", "broad_scores", "final_ids")}
        p["scenario"] = scene[p["rows"]]
        if part == "train":
            r = p["rows"]
            ok = ((r >= 60000) & (r < 62000) | (r >= 70000) & (r < 80000)) & (
                p["scenario"] == SCENE
            )
            eligible = np.flatnonzero(ok)
            take = np.sort(
                np.random.default_rng(617).choice(
                    eligible, min(3000, len(eligible)), replace=False
                )
            )
            p = {k: v[take] for k, v in p.items()}
        if not np.array_equal(p["broad_ids"][:, :50], p["final_ids"]):
            raise ValueError(part + " failed native replay")
        panels[part] = p
    names = titles(root / "title/out/titles.parquet")
    mapping = {s: i for i, s in enumerate(names) if s}
    tid = np.array(
        [mapping.get(s, -1) for s in titles(proc / "train_meta.parquet")],
        dtype=np.int64,
    )
    ptr = np.load(proc / "train_indptr.npy", mmap_mode="r")
    songs = np.load(proc / "train_indices.npy", mmap_mode="r")
    valid = (tid >= 0) & (np.diff(ptr) > 0)
    valid[alias] = False
    donors = np.flatnonzero(valid)
    qt = {k: tid[alias[p["rows"]]] for k, p in panels.items()}
    prepared = prepare(root, args.model, panels, qt, tid, donors, ptr, songs)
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
    report = dict(
        target_scenario=SCENE,
        train_ranges=[[60000, 62000], [70000, 80000]],
        train_limit=3000,
        donors=len(donors),
        grid=GRID,
        features=list(FEATURES),
        extra=list(EXTRA),
        fit={},
        candidates={},
    )
    models = {}
    for part, p in panels.items():
        rows = p["rows"]
        gold = [hidden[hp[r] : hp[r + 1]] for r in rows]
        seeds = [seed[sp[r] : sp[r + 1]] for r in rows]
        data, diag = examples(p, qt[part], names, prepared, store, gold, seeds)
        if part == "train":
            for a in ("frozen", "topic"):
                models[a], report["fit"][a] = fit(
                    p, data, gold, a, frozen_width=len(FEATURES)
                )
                models[a].save_model(out / (a + ".ubj"))
            print("Training complete", report["fit"], flush=True)
            continue
        vals = {
            a: scores(m, data, a, frozen_width=len(FEATURES)) for a, m in models.items()
        }
        if part == "development":
            sel = np.flatnonzero(rows < 63500)
            grid = {
                a: {
                    w: measures(sel, p, gold, rank(p, z, w))["overall"]["harmonic"]
                    for w in GRID
                }
                for a, z in vals.items()
            }
            chosen = {a: max(g, key=lambda w: (g[w], -w)) for a, g in grid.items()}
            report.update(chosen=chosen, selection_results=grid)
            write(out / "lock.json", report)
        use = (
            np.flatnonzero(rows >= 63500)
            if part == "development"
            else np.arange(len(rows))
        )
        role = "confirmation" if part == "development" else part
        ans = dict(
            parent=p["final_ids"],
            locked=rank(p, vals["topic"], chosen["topic"]),
            frozen_locked=rank(p, vals["frozen"], chosen["frozen"]),
            frozen_matched=rank(p, vals["frozen"], chosen["topic"]),
            topic_025=rank(p, vals["topic"], 0.025),
            frozen_025=rank(p, vals["frozen"], 0.025),
        )
        report[role] = {a: evaluate(use, p, gold, r) for a, r in ans.items()}
        case_rows = use[p["scenario"][use] == SCENE]
        diagnostics = {}
        for a in (
            "frozen_raw",
            "frozen_conditioned",
            "adapted_raw",
            "adapted_conditioned",
        ):
            acc = np.sum([diag.get(j, {}).get(a, [0, 0, 0]) for j in case_rows], axis=0)
            diagnostics[a] = dict(
                recall100=float(acc[0] / len(case_rows)),
                hits=int(acc[1]),
                correct_outside_native120=int(acc[2]),
            )
        report["candidates"][role] = diagnostics
        np.savez_compressed(
            out / (role + "_ranks.npz"),
            rows=rows[use],
            **{k: v[use] for k, v in ans.items()}
        )
        write(out / "metrics.json", report)
        print(role, chosen, report[role]["locked"], diagnostics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument(
        "--heads", type=Path, default=Path("/dev/shm/deezer_nonparam_gc/heads")
    )
    parser.add_argument(
        "--training",
        type=Path,
        default=Path("/dev/shm/deezer_recsys25/title/seed_train.npz"),
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
