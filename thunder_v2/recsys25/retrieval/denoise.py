"""Session-conditioned filtering of collaborative/audio features for Deezer retrieval."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.ensemble import HistGradientBoostingClassifier


CATALOG = 8_249_131
MIX = np.array([702, 682, 710, 722, 3500, 684]) / 7000
DISCOUNT = 1 / np.log2(np.arange(2, 52))
IDEAL = np.r_[0, DISCOUNT.cumsum()]
ARMS = ("static", "conditional")


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def gallery(root):
    inputs = [
        np.load(root / "proc" / (k + ".npy"), mmap_mode="r")
        for k in ("collab_i8", "collab_scale", "audio_pca128", "audio_has")
    ]
    x = torch.zeros((CATALOG + 1, 256), device="cuda", dtype=torch.float16)
    for start in range(0, CATALOG, 65536):
        sl = slice(start, min(start + 65536, CATALOG))
        c, present, a, audible = [
            torch.as_tensor(t[sl].copy(), device="cuda") for t in inputs
        ]
        # Unit normalization cancels the track's positive quantization scale.
        c = F.normalize(c.float(), dim=-1) * (present > 0)[:, None]
        a = F.normalize(torch.nan_to_num(a.float()), dim=-1) * audible.bool()[:, None]
        x[sl] = torch.cat([c, a], dim=-1).half()
    return x


class Pool(nn.Module):
    def __init__(self, conditional):
        super().__init__()
        self.conditional = conditional
        self.gate = nn.Sequential(nn.Linear(512, 48), nn.GELU(), nn.Linear(48, 256))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        self.query = nn.Linear(256, 256, bias=False)
        with torch.no_grad():
            self.query.weight.copy_(torch.eye(256))
            self.query.weight[128:, 128:] *= 0.35

    def forward(self, embedding):
        x = embedding.float()
        count = (
            (x.abs().sum(dim=-1, keepdim=True) > 0)
            .sum(dim=1, keepdim=True)
            .clamp_min(1)
        )
        context = x.sum(dim=1, keepdim=True) / count
        if not self.conditional:
            context = torch.zeros_like(context)
        gates = 2 * torch.sigmoid(
            self.gate(8 * torch.cat([x, context.expand_as(x)], dim=-1))
        )
        pooled = (x * gates).sum(dim=1) / count[:, 0]
        return F.normalize(self.query(pooled), dim=-1)


def masks(donors, ptr, tracks, rng):
    observed = np.full((len(donors), 25), CATALOG, np.int32)
    target = np.empty(len(donors), np.int32)
    for i, r in enumerate(donors):
        seq = tracks[ptr[r] : ptr[r + 1]]
        seq = seq[(seq >= 0) & (seq < CATALOG)]
        k = int(rng.choice([1, 5, 10, 10, 10, 25]))
        k = min(k, len(seq) - 1)
        loc = (
            np.sort(rng.choice(len(seq), k, replace=False)) if k == 25 else np.arange(k)
        )
        seed = seq[loc]
        hidden = np.setdiff1d(seq, seed)
        if not len(hidden):
            seq = np.unique(seq)
            k = min(k, len(seq) - 1)
            seed, hidden = seq[:k], seq[k:]
        observed[i, : len(seed)] = seed
        target[i] = rng.choice(hidden)
    return observed, target


def train(args, x, h):
    ptr, tracks = [
        np.load(args.root / "proc" / (f + ".npy"), mmap_mode="r")
        for f in ("train_indptr", "train_indices")
    ]
    eligible = np.diff(ptr) >= 4
    eligible[h["pl"]] = False
    rng = np.random.default_rng(31127)
    choices = rng.permutation(np.flatnonzero(eligible))
    donors = []
    for i in choices:
        seq = tracks[ptr[i] : ptr[i + 1]]
        if np.unique(seq[seq < CATALOG]).size >= 2:
            donors.append(i)
        if len(donors) == 32768:
            break
    donors = np.array(donors)
    assert len(np.intersect1d(donors, h["pl"])) == 0
    models, optim = {}, {}
    for key in ARMS:
        torch.manual_seed(901)
        models[key] = Pool(key == "conditional").cuda()
        optim[key] = torch.optim.AdamW(
            models[key].parameters(), lr=0.001, weight_decay=0.005
        )
    history = {k: [] for k in ARMS}
    rng = np.random.default_rng(75417)
    for epoch in range(4):
        seed, pos = masks(rng.permutation(donors), ptr, tracks, rng)
        seeds = torch.as_tensor(seed, device="cuda").long()
        positives = torch.as_tensor(pos, device="cuda").long()
        losses = {k: [] for k in ARMS}
        for j in range(0, len(seed), 256):
            s = seeds[j : j + 256]
            p = positives[j : j + 256]
            features, candidates = x[s], x[p].float()
            duplicate = (p[:, None] == p[None, :]).fill_diagonal_(False)
            for name, model in models.items():
                logits = 16.0 * (model(features) @ candidates.T)
                loss = F.cross_entropy(
                    logits.masked_fill(duplicate, -1e5),
                    torch.arange(len(s), device="cuda"),
                )
                optim[name].zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim[name].step()
                losses[name].append(loss.detach())
        for name in ARMS:
            history[name].append(float(torch.stack(losses[name]).mean()))
        print("epoch", epoch + 1, history, flush=True)
    np.save(args.out / "fit_donors.npy", donors)
    torch.save({k: v.state_dict() for k, v in models.items()}, args.out / "models.pt")
    return models, history


def official_parents(path, lo=None, hi=None):
    with np.load(path) as f:
        rows = f["rows"]
        mask = np.ones(len(rows), bool) if lo is None else (rows >= lo) & (rows < hi)
        return rows[mask], f["final_ids"][mask]


@torch.inference_mode()
def retrieve(x, queries, seed, take=120):
    offers = np.full((len(queries), take), -1, np.int32)
    valid = np.flatnonzero(np.any(seed != CATALOG, axis=1))
    for j in range(0, len(valid), 256):
        rows = valid[j : j + 256]
        q = queries[rows]
        vals = torch.full((len(q), take), -torch.inf, device="cuda")
        ids = torch.full((len(q), take), -1, dtype=torch.long, device="cuda")
        sr = torch.as_tensor(seed[rows], device="cuda")
        for st in range(0, CATALOG, 131072):
            en = min(st + 131072, CATALOG)
            # Enumerate every catalog track; refine chunk winners with FP32.
            sim = q.half() @ x[st:en].T
            rr, cc = torch.where((sr >= st) & (sr < en))
            sim[rr, sr[rr, cc].long() - st] = -torch.inf
            top = sim.topk(take + 32, dim=1).indices + st
            exact = (q[:, None, :] * x[top].float()).sum(dim=-1)
            joined = torch.cat([vals, exact], dim=1)
            ix = torch.cat([ids, top], dim=1)
            vals, rank = joined.topk(take, dim=1)
            ids = ix.gather(1, rank)
        offers[rows] = ids.cpu().numpy()
    return offers


def make_tables(args, h, x, models, rows, parent):
    seed = np.full((len(rows), 25), CATALOG, np.int32)
    truth = []
    for j, i in enumerate(rows):
        seen = h["seed_idx"][h["seed_ptr"][i] : h["seed_ptr"][i + 1]]
        seen = seen[(seen >= 0) & (seen < CATALOG)]
        seed[j, : len(seen)] = seen
        truth.append(h["hid_idx"][h["hid_ptr"][i] : h["hid_ptr"][i + 1]])
    cache = args.root / "nn/out_v2"
    native_q, native_e, bias = [
        np.load(cache / (k + ".npy"), mmap_mode="r")
        for k in ("q_holdout", "item_emb", "item_bias")
    ]
    tables = {}
    for name, model in models.items():
        model.eval()
        with torch.inference_mode():
            chunks = []
            for start in range(0, len(rows), 256):
                batch = torch.as_tensor(seed[start : start + 256], device="cuda").long()
                chunks.append(model(x[batch]))
            q = torch.cat(chunks)
            offered = retrieve(x, q, seed)
        # Score 12 outsiders and 10 incumbent tracks. Labels are derived separately.
        ids = np.full((len(rows), 22), -1, np.int32)
        source_rank = np.full((len(rows), 22), 121, np.float32)
        ids[:, 12:] = parent[:, 40:]
        for i, candidates in enumerate(offered):
            valid = candidates >= 0
            outside = valid & ~np.isin(candidates, parent[i])
            ix = np.flatnonzero(outside)[:12]
            ids[i, : len(ix)] = candidates[ix]
            source_rank[i, : len(ix)] = ix + 1
            membership = {int(v): j + 1 for j, v in enumerate(candidates) if v >= 0}
            source_rank[i, 12:] = [membership.get(int(v), 121) for v in ids[i, 12:]]
        features = np.zeros((len(rows), 22, 11), np.float32)
        features[:, :, 0] = np.tile(np.r_[np.ones(12), np.zeros(10)], (len(rows), 1))
        features[:, :, 1] = np.r_[np.zeros(12), np.arange(41, 51)][None, :]
        features[:, :, 2] = 1 / np.sqrt(source_rank)
        features[:, :, 3] = h["scenario"][rows, None]
        features[:, :, 4] = np.sum(seed != CATALOG, axis=1)[:, None]
        for j in range(0, len(rows), 256):
            sl = slice(j, j + 256)
            part = ids[sl].clip(min=0)
            embed = x[torch.as_tensor(part, device="cuda").long()].float()
            split = q[sl, None, :] * embed
            features[sl, :, 5] = split[:, :, :128].sum(-1).cpu().numpy()
            features[sl, :, 6] = split[:, :, 128:].sum(-1).cpu().numpy()
            features[sl, :, 7] = features[sl, :, 5] + features[sl, :, 6]
            features[sl, :, 8] = (
                np.einsum(
                    "bd,bkd->bk",
                    native_q[rows[sl]].astype(np.float32),
                    native_e[part].astype(np.float32),
                )
                + bias[part]
            )
            for raw, relative in ((7, 9), (8, 10)):
                vals = features[sl, :, raw]
                features[sl, :, relative] = vals - vals[:, 12:].mean(
                    axis=1, keepdims=True
                )
        tables[name] = (offered, ids, features)
        print("full-catalog search finished", name, flush=True)
    return truth, tables


def score(pred, parent, truth, scene):
    vals = np.empty((len(pred), 2))
    gained = lost = slots = changes = 0
    for i, (a, b, t) in enumerate(zip(pred, parent, truth, strict=True)):
        hit = np.isin(a, t)
        vals[i] = [hit @ DISCOUNT / IDEAL[min(50, len(t))], hit.sum() / len(t)]
        new = np.setdiff1d(a, b)
        old = np.setdiff1d(b, a)
        gained += np.isin(new, t).sum()
        lost += np.isin(old, t).sum()
        slots += len(new)
        changes += bool(len(new))
    means = np.stack([vals[scene == s].mean(axis=0) for s in range(6)])
    d, r = MIX @ means
    return dict(
        harmonic=2 * d * r / (d + r),
        ndcg=d,
        recall=r,
        plain_recall=vals[:, 1].mean(),
        gained=int(gained),
        displaced=int(lost),
        slots=int(slots),
        changed=int(changes),
    )


def eval_arm(rows, parent, h, truth, tables, out):
    fit = (rows >= 60000) & (rows < 62000)
    sel = (rows >= 62000) & (rows < 63500)
    splits = dict(
        selection=sel,
        confirmation=(rows >= 63500) & (rows < 65000),
        fixed=rows < 10000,
        reserve=(rows >= 65000) & (rows < 70000),
    )
    scene = h["scenario"][rows]
    mats = []
    labels = []
    for name in ARMS:
        _, ids, f = tables[name]
        for i in np.flatnonzero(fit):
            valid = ids[i] >= 0
            if ids[i, 0] < 0:
                continue
            mats.append(f[i, valid])
            labels.append(np.isin(ids[i, valid], truth[i]))
    model = HistGradientBoostingClassifier(
        max_iter=75,
        max_leaf_nodes=15,
        learning_rate=0.07,
        l2_regularization=5.0,
        early_stopping=False,
        random_state=711,
    )
    model.fit(np.concatenate(mats), np.concatenate(labels))
    import pickle

    with (out / "admission.pkl").open("wb") as f:
        pickle.dump(model, f)

    def predict(arm, margin):
        _, ids, _ = tables[arm]
        result = parent.copy()
        if margin is None:
            return result
        probs = prob[arm]
        external = probs[:, :12].copy()
        external[ids[:, :12] < 0] = -1
        take = external.argmax(axis=1)
        evict = probs[:, 12:].argmin(axis=1)
        i = np.arange(len(rows))
        ok = external[i, take] > probs[i, 12 + evict] + margin
        j = i[ok]
        result[j, 40 + evict[j]] = ids[j, take[j]]
        return result

    prob = {
        arm: model.predict_proba(tables[arm][2].reshape(-1, 11))[:, 1].reshape(-1, 22)
        for arm in ARMS
    }

    def assess(which, ranks):
        ix = np.flatnonzero(which)
        return score(ranks[ix], parent[ix], [truth[i] for i in ix], scene[ix])

    thresholds = (None, 0.0, 0.025, 0.05, 0.10, 0.20)
    grid = {str(k): assess(sel, predict("conditional", k)) for k in thresholds}
    best = max(
        thresholds, key=lambda k: (grid[str(k)]["harmonic"], k is None, float(k or 0))
    )
    write(out / "lock.json", dict(chosen=best, grid=grid))
    candidate = predict("conditional", best)
    ranks = dict(
        parent=parent,
        locked=candidate,
        conditional_fixed=predict("conditional", 0.05),
        static_fixed=predict("static", 0.05),
        static_matched=predict("static", best),
    )
    report = dict(locked_margin=best, grid=grid)
    for role, mask in splits.items():
        ix = np.flatnonzero(mask)
        report[role] = {k: assess(mask, v) for k, v in ranks.items()}
        offered_metrics = {}
        for name in ARMS:
            offered = tables[name][0]
            seed_rows = [i for i in ix if offered[i, 0] >= 0]
            outside_hits = total = 0
            macro = []
            new_vs_other = 0
            other = tables["static" if name == "conditional" else "conditional"][0]
            for i in seed_rows:
                hit = np.intersect1d(offered[i], truth[i])
                outside_hits += np.sum(~np.isin(hit, parent[i]))
                total += len(hit)
                macro.append(len(hit) / len(truth[i]))
                new_vs_other += np.sum(~np.isin(hit, other[i]))
            offered_metrics[name] = dict(
                seed_playlists=len(seed_rows),
                recall120=float(np.mean(macro)),
                total_hits=int(total),
                hits_outside_r16_top50=int(outside_hits),
                hits_absent_from_other_source=int(new_vs_other),
            )
        report[role]["sources"] = offered_metrics
        np.savez_compressed(
            out / (role + "_ranks.npz"),
            rows=rows[ix],
            **{k: v[ix] for k, v in ranks.items()},
            static_offers=tables["static"][0][ix],
            conditional_offers=tables["conditional"][0][ix],
        )
        write(out / "metrics.json", report)
        print(role, report[role]["locked"], offered_metrics, flush=True)


def run(args):
    t = monotonic()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=False)
    with np.load(args.root / "proc/holdout.npz") as f:
        h = dict(f)
    x = gallery(args.root)
    print("gallery ready", flush=True)
    models, loss = train(args, x, h)
    split = [
        official_parents(args.heads / ("development_head.npz"), 60000, 65000),
        official_parents(args.heads / "fixed_head.npz"),
        official_parents(args.heads / "reserve_head.npz"),
    ]
    rows = np.concatenate([p[0] for p in split])
    parent = np.vstack([p[1] for p in split])
    assert len(np.unique(rows)) == len(rows) == 20000
    truth, tables = make_tables(args, h, x, models, rows, parent)
    eval_arm(rows, parent, h, truth, tables, args.out)
    write(
        args.out / "recipe.json",
        dict(
            paper="https://doi.org/10.1145/3705328.3748061",
            adaptation="interest-guided seed modality filtering; no diffusion or full original architecture",
            training_donors=32768,
            excluded_original_aliases=len(h["pl"]),
            epochs=4,
            loss=loss,
            catalog=CATALOG,
            source_width=120,
            query_dimension=256,
            seconds=monotonic() - t,
            control="same initialization, examples, optimizer and gate; pooled playlist context zeroed",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    p.add_argument(
        "--heads", type=Path, default=Path("/dev/shm/deezer_native_cutoff_pairs/r16")
    )
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
