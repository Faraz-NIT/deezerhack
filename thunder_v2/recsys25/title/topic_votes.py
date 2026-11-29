"""Use content-cluster supervision to adapt multilingual playlist-title neighbor voting."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
import torch
from torch import nn
from torch.nn import functional as F


SCENARIO = np.array([702, 682, 710, 722, 3500, 684]) / 7000
DISCOUNT = 1 / np.log2(np.arange(2, 52))
WEIGHTS = (0.0, 0.025, 0.075, 0.15, 0.30)


def titles(path):
    return pq.read_table(path, columns=["title"])["title"].to_pylist()


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def content_vectors(root, rows, ptr, songs, device):
    cached = root / "title/cache/content.npy"
    if cached.is_file():
        x = np.load(cached, mmap_mode="r")
        if len(x) != len(ptr) - 1:
            raise ValueError("Content cache roster differs")
        return F.normalize(
            torch.as_tensor(x[rows], device=device).float(), dim=1
        ), "cached mean of normalized collaborative embeddings"
    codes = np.load(root / "proc/collab_i8.npy", mmap_mode="r")
    scale = np.load(root / "proc/collab_scale.npy", mmap_mode="r")
    out = []
    for ids in np.array_split(rows, (len(rows) + 2047) // 2048):
        # Average up to 32 evenly spaced tracks. Positive per-track scales cancel under unit normalization.
        length = np.diff(ptr)[ids]
        n = np.minimum(length, 32)
        pos = np.arange(32)[None, :] * length[:, None] // np.maximum(1, n[:, None])
        idx = songs[ptr[ids, None] + np.minimum(pos, length[:, None] - 1)]
        ok = (np.arange(32)[None, :] < n[:, None]) & (scale[idx] > 0)
        x = F.normalize(torch.as_tensor(codes[idx], device=device).float(), dim=2)
        out.append(
            F.normalize(
                (x * torch.as_tensor(ok, device=device)[:, :, None]).sum(1), dim=1
            )
        )
    return torch.cat(
        out
    ), "up to 32 evenly spaced tracks with normalized collaborative embeddings"


def fit_topics(root, train, tid, ptr, songs, emb, device, out):
    rng = np.random.default_rng(8131)
    sample = rng.choice(train, min(215000, len(train)), replace=False)
    x, mode = content_vectors(root, sample, ptr, songs, device)
    ok = x.square().sum(1) > 0.5
    x = x[ok]
    sample = sample[ok.cpu().numpy()]
    centers = x[torch.randperm(len(x), device=device)[:200]].clone()
    for _ in range(15):
        chosen = torch.cat([(block @ centers.T).argmax(1) for block in x.split(12000)])
        total = torch.zeros_like(centers).index_add_(0, chosen, x)
        empty = total.square().sum(1) == 0
        total[empty] = centers[empty]
        centers = F.normalize(total, dim=1)
    labels = (
        torch.cat([(block @ centers.T).argmax(1) for block in x.split(12000)])
        .cpu()
        .numpy()
    )
    topic = sparse.coo_matrix(
        (np.ones(len(sample), np.int32), (labels, tid[sample])), shape=(200, len(emb))
    ).tocsr()
    size = np.asarray(topic.sum(axis=1)).ravel()
    coherence = topic.max(axis=1).toarray().ravel() / size.clip(1)
    good = coherence >= 0.02
    accept = good[labels]
    if good.sum() < 2:
        raise ValueError("Insufficient coherent topics")
    # Split by distinct title for a generalization diagnostic. Evaluation identities remain disjoint from all donors.
    held_ids = rng.random(len(emb)) < 0.08
    tr = accept & ~held_ids[tid[sample]]
    val = accept & held_ids[tid[sample]]
    remap = np.cumsum(good) - 1
    y = torch.as_tensor(remap[labels], device=device).long()
    ids = torch.as_tensor(tid[sample], device=device).long()
    fit_idx = torch.as_tensor(np.flatnonzero(tr), device=device)
    val_idx = torch.as_tensor(np.flatnonzero(val), device=device)
    net = nn.Sequential(
        nn.Linear(emb.shape[1], 256),
        nn.LayerNorm(256),
        nn.GELU(),
        nn.Dropout(0.10),
        nn.Linear(256, int(good.sum())),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    for epoch in range(7):
        net.train()
        for batch in fit_idx[torch.randperm(len(fit_idx), device=device)].split(1024):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(emb[ids[batch]]), y[batch])
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        posterior = torch.cat([net(v).softmax(1) for v in emb.split(2048)])
    accuracy = (posterior[ids[val_idx]].argmax(1) == y[val_idx]).float().mean().item()
    freqs = np.bincount(remap[labels[tr]], minlength=int(good.sum()))
    maj = float((remap[labels[val]] == freqs.argmax()).mean())
    torch.save(
        dict(
            state=net.cpu().state_dict(),
            centers=centers.cpu(),
            valid_centers=good.tolist(),
        ),
        out / "topic_adapter.pt",
    )
    return posterior.sqrt(), dict(
        content=mode,
        sample=len(sample),
        clusters=200,
        coherent=int(good.sum()),
        fit_examples=int(tr.sum()),
        validation_examples=int(val.sum()),
        title_disjoint_topic_accuracy=accuracy,
        most_common_accuracy=maj,
    )


def title_neighbors(query, train_ids, base, topics, device):
    training = torch.as_tensor(train_ids, device=device)
    result = {"frozen": [], "adapted": []}
    for q in np.array_split(query, max(1, (len(query) + 95) // 96)):
        ix = torch.as_tensor(q, device=device)
        ordinary = base[ix] @ base[training].T
        thematic = topics[ix] @ topics[training].T
        same = training[None, :] == ix[:, None]
        for name, score in (
            ("frozen", ordinary),
            ("adapted", 0.5 * ordinary + 0.5 * thematic),
        ):
            # R16 itself retains exact title votes; here compare the semantic generalization component.
            score = score.masked_fill(same, -torch.inf)
            values, indices = score.topk(32, dim=1)
            weights = (values.clamp_min(0) / values[:, :1].clamp_min(1e-6)).pow(20)
            result[name].extend(
                zip(
                    train_ids[indices.cpu().numpy()], weights.cpu().numpy(), strict=True
                )
            )
    return result


def signals(frame, query_ids, query_slot, banks, counts, docs, cat_ids):
    choose = np.flatnonzero((frame["scenario"] == 0) & (query_ids >= 0))
    result = {
        name: np.zeros_like(frame["broad_scores"], dtype=np.float64) for name in banks
    }
    for r in choose:
        slate = np.searchsorted(cat_ids, frame["broad_ids"][r])
        for name, bank in banks.items():
            nn_ids, weights = bank[query_slot[query_ids[r]]]
            votes = np.zeros(len(slate))
            for t, w in zip(nn_ids, weights, strict=True):
                lo, hi = counts.indptr[t : t + 2]
                tracks = counts.indices[lo:hi]
                if not len(tracks):
                    continue
                pos = np.searchsorted(tracks, slate).clip(max=len(tracks) - 1)
                ok = tracks[pos] == slate
                votes[ok] += w * counts.data[lo + pos[ok]] / np.sqrt(docs[t])
            votes = np.log1p(votes)
            result[name][r] = (votes - votes.mean()) / max(votes.std(), 0.10)
    result["delta"] = result["adapted"] - result["frozen"]
    return result


def rank(frame, values, weight):
    if not weight:
        return frame["final_ids"]
    base = frame["broad_scores"]
    spread = np.maximum(base[:, 0] - base[:, 49], 1e-6)
    order = np.argsort(
        -(base + weight * spread[:, None] * values), kind="stable", axis=1
    )[:, :50]
    ranked = np.take_along_axis(frame["broad_ids"], order, axis=1)
    ranked[frame["scenario"] != 0] = frame["final_ids"][frame["scenario"] != 0]
    return ranked


def measures(idx, f, gold, ranking):
    stats = np.zeros((len(idx), 2), float)
    added = lost = slots = 0
    for j, i in enumerate(idx):
        base = f["final_ids"][i]
        new = ranking[i]
        truth = gold[i]
        hit = np.isin(new, truth)
        stats[j] = [
            hit @ DISCOUNT / DISCOUNT[: min(len(truth), 50)].sum(),
            hit.sum() / len(truth),
        ]
        membership = ~np.isin(new, base)
        if membership.any():
            added += int(hit[membership].sum())
            lost += int(np.isin(base[~np.isin(base, new)], truth).sum())
            slots += int(membership.sum())
    sc = f["scenario"][idx]
    means = np.stack([stats[sc == s].mean(0) for s in range(6)])

    def met(p):
        n, r = p
        return dict(ndcg=float(n), recall=float(r), harmonic=float(2 * n * r / (n + r)))

    return dict(
        overall=met(SCENARIO @ means),
        title_only=met(means[0]),
        title_only_count=int((sc == 0).sum()),
        added=added,
        displaced=lost,
        membership_slots=slots,
    )


def run(args):
    torch.manual_seed(207)
    torch.set_num_threads(3)
    root = args.root
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = root / "proc"
    title = root / "title/out"
    names = titles(title / "titles.parquet")
    mapping = {s: i for i, s in enumerate(names) if s}
    tid = np.array(
        [mapping.get(s, -1) for s in titles(proc / "train_meta.parquet")], np.int32
    )
    ptr = np.load(proc / "train_indptr.npy", mmap_mode="r")
    songs = np.load(proc / "train_indices.npy", mmap_mode="r")
    with np.load(proc / "holdout.npz") as h:
        alias, hp, hidden = (h[k] for k in ("pl", "hid_ptr", "hid_idx"))
    keep = np.ones(len(tid), bool)
    keep[alias] = False
    train = np.flatnonzero(keep & (tid >= 0) & (np.diff(ptr) > 0))
    fname = title / "title_emb.npy"
    emb = F.normalize(
        torch.as_tensor(np.array(np.load(fname, mmap_mode="r")), device=device).float(),
        dim=1,
    )
    topics, training = fit_topics(root, train, tid, ptr, songs, emb, device, out)
    print("Trained", training, flush=True)
    panels = {}
    for role in ("development", "fixed", "reserve"):
        with np.load(args.heads / f"{role}.npz") as f:
            panels[role] = dict(f)
        if not np.array_equal(
            panels[role]["broad_ids"][:, :50], panels[role]["final_ids"]
        ):
            raise ValueError("Original ranks do not replay")
    groups = {k: tid[alias[f["rows"]]] for k, f in panels.items()}
    query = np.unique(
        np.concatenate(
            [
                groups[k][(f["scenario"] == 0) & (groups[k] >= 0)]
                for k, f in panels.items()
            ]
        )
    )
    slot = {q: i for i, q in enumerate(query)}
    cat = np.unique(
        np.concatenate(
            [f["broad_ids"][f["scenario"] == 0].ravel() for f in panels.values()]
        )
    )
    docs = np.bincount(tid[train], minlength=len(emb))
    banks = title_neighbors(query, np.flatnonzero(docs), emb, topics, device)
    x = sparse.csr_matrix(
        (np.ones(len(songs), np.float32), songs, ptr),
        shape=(len(tid), max(int(songs.max()), int(cat.max())) + 1),
    )[train][:, cat].tocsr()
    x.sum_duplicates()
    x.data.fill(1)
    g = sparse.csr_matrix(
        (np.ones(len(train), np.float32), (tid[train], np.arange(len(train)))),
        shape=(len(emb), len(train)),
    )
    counts = (g @ x).tocsr()
    counts.sort_indices()
    report = dict(
        training=training,
        method="200 content topics, 2% theme-purity filter, 7-epoch title classifier adapter on frozen multilingual E5; 32 distinct other titles vote on R16's top 120; only title-only evaluation queries change",
        donors=len(train),
        excluded_holdout=len(alias),
        query_titles=len(query),
        candidate_tracks=len(cat),
        supervision="collaborative track vectors rather than pretrained track-text vectors",
        selection="62000:63500 by scenario-weighted NDCG/recall harmonic; smaller weight wins tie",
        weights=WEIGHTS,
    )
    for role, f in panels.items():
        v = signals(f, groups[role], slot, banks, counts, docs, cat)
        y = [hidden[hp[r] : hp[r + 1]] for r in f["rows"]]
        if role == "development":
            fit = np.flatnonzero(f["rows"] < 63500)
            grid = {w: measures(fit, f, y, rank(f, v["delta"], w)) for w in WEIGHTS}
            w = max(grid, key=lambda w: (grid[w]["overall"]["harmonic"], -w))
            report["chosen"] = w
            report["selection"] = grid
            write(out / "lock.json", report)
        use = (
            np.flatnonzero(f["rows"] >= 63500)
            if role == "development"
            else np.arange(len(y))
        )
        part = "confirmation" if role == "development" else role
        answers = {
            "parent": f["final_ids"],
            "locked": rank(f, v["delta"], w),
            "delta_075": rank(f, v["delta"], 0.075),
            "frozen_075": rank(f, v["frozen"], 0.075),
            "adapted_075": rank(f, v["adapted"], 0.075),
        }
        report[part] = {k: measures(use, f, y, r) for k, r in answers.items()}
        np.savez_compressed(
            out / f"{part}_ranks.npz",
            rows=f["rows"][use],
            **{k: r[use] for k, r in answers.items()},
        )
        write(out / "metrics.json", report)
        print(part, report[part]["locked"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    p.add_argument(
        "--heads", type=Path, default=Path("/dev/shm/deezer_nonparam_gc/heads")
    )
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
