"""Distill a residual set ranker over the union of R16 and full-catalog specialist retrieval."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from specialist import CATALOG, DEPTH, Specialist, gallery, score, write

WIDTH = 3 * DEPTH
GRID = (0.0, 0.05, 0.15, 0.35, 0.65, 1.0)
ARMS = ("item", "context")


def masks(r, h):
    seed = np.full((len(r), 25), -1, dtype=np.int32)
    for j, i in enumerate(r):
        row = h["seed_idx"][h["seed_ptr"][i] : h["seed_ptr"][i + 1]]
        seed[j, : len(row)] = row
    return seed


class Source:
    def __init__(self, args):
        checkpoint = args.source
        self.specialist = Specialist().cuda()
        self.specialist.prior_weight = nn.Parameter(torch.tensor(0.3, device="cuda"))
        self.specialist.load_state_dict(
            torch.load(checkpoint / "models.pt", map_location="cpu", weights_only=True)[
                "ordinary"
            ]
        )
        self.specialist.eval()
        self.prior = torch.as_tensor(
            np.load(checkpoint / "prior.npy").astype(np.float32), device="cuda"
        )
        base = args.root / "nn/out_v2"
        self.native = torch.as_tensor(
            np.load(base / "item_emb.npy", mmap_mode="c")[:CATALOG], device="cuda"
        )
        self.bias = torch.as_tensor(
            np.load(base / "item_bias.npy", mmap_mode="c")[:CATALOG], device="cuda"
        ).float()
        self.content = gallery(args.root)
        self.query = np.load(base / "q_holdout.npy", mmap_mode="r")
        self.artist = np.load(args.root / "proc/track_artist.npy", mmap_mode="r")
        self.album = np.load(args.root / "proc/track_album.npy", mmap_mode="r")
        self.pop = np.load(args.root / "proc/track_poprank.npy", mmap_mode="r")

    @torch.inference_mode()
    def offers(self, q, seed, sc):
        dest = [np.full((len(q), DEPTH), -1, np.int32) for _ in range(2)]
        active = np.flatnonzero((sc > 0) & ((seed >= 0) & (seed < CATALOG)).any(1))
        for j in range(0, len(active), 192):
            ix = active[j : j + 192]
            seeds = torch.as_tensor(seed[ix], device="cuda").long()
            query = torch.as_tensor(q[ix], device="cuda").half()
            scene = torch.as_tensor(sc[ix], device="cuda").long()
            spec = self.specialist(query, self.content, seeds, scene).half()
            records = [
                (
                    torch.full((len(ix), DEPTH), -torch.inf, device="cuda"),
                    torch.full((len(ix), DEPTH), -1, dtype=torch.int32, device="cuda"),
                )
                for _ in range(2)
            ]
            for start in range(0, CATALOG, 65536):
                end = min(CATALOG, start + 65536)
                native = torch.addmm(
                    self.bias[None, start:end].half(), query, self.native[start:end].T
                ).float()
                specialist = (
                    3 * (spec @ self.content[start:end].T).float()
                    + self.specialist.prior_weight.clamp(0, 2)
                    * self.prior[None, start:end]
                )
                ii, jj = torch.where((seeds >= start) & (seeds < end))
                for arm, mat in enumerate((native, specialist)):
                    mat[ii, seeds[ii, jj] - start] = -torch.inf
                    v, t = mat.topk(DEPTH, sorted=False)
                    oldv, oldt = records[arm]
                    nv, k = torch.cat((oldv, v), 1).topk(DEPTH)
                    nt = torch.cat((oldt, (t + start).int()), 1).gather(1, k)
                    records[arm] = nv, nt
            for arm, (_, ids) in enumerate(records):
                dest[arm][ix] = ids.cpu().numpy()
        return dest

    @torch.inference_mode()
    def data(self, p, offers, h):
        rows = p["rows"]
        seeds = masks(rows, h)
        sc = h["scenario"][rows]
        ids = np.full((len(rows), WIDTH), -1, np.int32)
        role = np.zeros((len(rows), WIDTH, 7), np.float32)
        rel = np.zeros_like(ids, dtype=bool)
        for i, row in enumerate(rows):
            r16 = p["broad_ids"][i]
            extra = [x[i][x[i] >= 0] for x in offers]
            cand = np.unique(np.concatenate((r16, *extra)))
            if cand[0] < 0 or cand[-1] >= CATALOG or np.isin(cand, seeds[i]).any():
                raise ValueError("Union contains an invalid prediction")
            ids[i, : len(cand)] = cand
            truth = h["hid_idx"][h["hid_ptr"][row] : h["hid_ptr"][row + 1]]
            rel[i, : len(cand)] = np.isin(cand, truth)
            dst = role[i, : len(cand)]
            for j, head in enumerate((r16, *extra)):
                ix = np.searchsorted(cand, head)
                dst[:, 2 * j] = np.log(181)
                dst[ix, 2 * j] = np.log(np.arange(1, len(ix) + 1) + 1)
                dst[ix, 2 * j + 1] = 1.0
            val = p["broad_scores"][i]
            span = max(abs(val[9] - val[99]), 1e-5)
            dst[:, 6] = min(-0.6, (val[-1] - val[49]) / span - 0.02)
            dst[np.searchsorted(cand, r16), 6] = np.clip((val - val[49]) / span, -4, 4)
        xlist = []
        for j in range(0, len(rows), 96):
            sl = slice(j, j + 96)
            track = ids[sl].clip(min=0)
            previous = seeds[sl]
            t = torch.as_tensor(track, device="cuda").long()
            q = torch.as_tensor(self.query[rows[sl]], device="cuda").half()
            s = torch.as_tensor(previous, device="cuda").long()
            scene = torch.as_tensor(sc[sl], device="cuda").long()
            vector = self.specialist(q, self.content, s, scene)
            emb = self.content[t].float()
            nraw = (self.native[t].float() * q.float()[:, None, :]).sum(2) + self.bias[
                t
            ]
            part = (3 * vector[:, None, :] * emb).reshape(len(q), WIDTH, 2, 128).sum(3)
            bias = self.specialist.prior_weight.clamp(0, 2) * self.prior[t]
            sraw = part.sum(2) + bias
            known = (s >= 0) & (s < CATALOG)
            contextual = self.content[torch.where(known, s, CATALOG)].float()
            sim = emb @ contextual.transpose(1, 2)
            maximum = sim.masked_fill(~known[:, None, :], -4).max(2).values
            avg = sim.sum(2) / known.sum(1).clamp_min(1)[:, None]
            num = np.maximum(1, (ids[sl] >= 0).sum(1, keepdims=True))
            native, special = nraw.cpu().numpy(), sraw.cpu().numpy()

            def zscore(v):
                ok = ids[sl] >= 0
                center = (v * ok).sum(1, keepdims=True) / num
                spread = np.sqrt(
                    ((v - center) ** 2 * ok).sum(1, keepdims=True) / num
                ).clip(0.05)
                return ((v - center) / spread).clip(-8, 8)

            arrays = [
                role[sl],
                (native / 8)[:, :, None],
                (special / 8)[:, :, None],
                zscore(native)[:, :, None],
                zscore(special)[:, :, None],
                part.cpu().numpy() / 8,
                bias.cpu().numpy()[:, :, None] / 4,
                maximum.cpu().numpy()[:, :, None],
                avg.cpu().numpy()[:, :, None],
                np.log1p(self.pop[track].clip(min=0))[:, :, None] / 12,
            ]
            for group in (self.artist, self.album):
                value = group[track]
                present = ((previous >= 0) & (previous < CATALOG))[:, None, :]
                seed_group = group[np.clip(previous, 0, CATALOG - 1)]
                matches = (
                    (value[:, :, None] == seed_group[:, None, :])
                    & present
                    & (value[:, :, None] >= 0)
                )
                arrays.append(np.log1p(matches.sum(2))[:, :, None])
            arrays.append(
                np.broadcast_to(np.eye(6)[sc[sl], None, :], (len(q), WIDTH, 6))
            )
            xlist.append(np.concatenate(arrays, axis=2).astype(np.float16))
        return dict(
            ids=ids,
            x=np.concatenate(xlist),
            label=rel,
            active=(offers[0][:, 0] >= 0),
            parent=p["final_ids"],
            rows=rows,
            scene=sc,
        )


class Ranker(nn.Module):
    def __init__(self, dim, context):
        super().__init__()
        self.context = context
        self.embed = nn.Sequential(
            nn.Linear(dim, 48), nn.LayerNorm(48), nn.GELU(), nn.Linear(48, 32)
        )
        self.interests = nn.Linear(32, 4, bias=False)
        self.out = nn.Sequential(nn.Linear(64, 48), nn.GELU(), nn.Linear(48, 1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, valid):
        hidden = self.embed(x)
        if self.context:
            weights = (
                self.interests(hidden)
                .transpose(1, 2)
                .masked_fill(~valid[:, None, :], -1e4)
                .softmax(2)
            )
            reps = weights @ hidden
            mixing = (hidden @ reps.transpose(1, 2) / 32**0.5).softmax(-1)
            ctx = mixing @ reps
        else:
            ctx = hidden
        residual = self.out(torch.cat((hidden, ctx), 2)).squeeze(2)
        return residual


def train(data, out):
    models = {}
    active = np.flatnonzero(data["active"])
    mask = data["ids"] >= 0
    x = torch.as_tensor(data["x"].astype(np.float32), device="cuda")
    valid = torch.as_tensor(mask, device="cuda")
    target = torch.as_tensor(data["label"], device="cuda")
    for arm in ARMS:
        torch.manual_seed(3468)
        model = Ranker(x.shape[-1], arm == "context").cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        optim_log = []
        for epoch in range(6):
            order = np.random.default_rng(8920 + epoch).permutation(active)
            losses = []
            for index in np.array_split(order, max(1, len(order) // 96)):
                ix = torch.as_tensor(index, device="cuda")
                f, ok, gt = x[ix], valid[ix], target[ix]
                prior = -f[:, :, 0]
                delta = model(f, ok)
                logits = (prior + delta).masked_fill(~ok, -1e4)
                logp = logits.log_softmax(1)
                # Normalize within each playlist. Distill the complete R16 ranking as a stabilizer.
                count = gt.sum(1)
                supervised = -(logp * gt).sum(1) / count.clamp_min(1)
                supervised = supervised[count > 0].mean()
                teacher = (1.5 * prior).masked_fill(~ok, -1e4).softmax(1)
                distilled = -(teacher * logp).sum(1).mean()
                loss = (
                    supervised
                    + 0.18 * distilled
                    + 0.005 * (delta.square() * ok).sum() / ok.sum()
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(float(loss.detach()))
            optim_log.append(float(np.mean(losses)))
        print("Fit", arm, len(active), optim_log, flush=True)
        torch.save(model.state_dict(), out / (arm + ".pt"))
        models[arm] = model.eval()
    return models


@torch.inference_mode()
def inference(data, models):
    ans = {k: [] for k in ARMS}
    for j in range(0, len(data["rows"]), 160):
        sl = slice(j, j + 160)
        f = torch.as_tensor(data["x"][sl], device="cuda").float()
        valid = torch.as_tensor(data["ids"][sl] >= 0, device="cuda")
        for arm in ARMS:
            ans[arm].append(models[arm](f, valid).cpu().numpy())
    return {k: np.concatenate(v) for k, v in ans.items()}


def render(data, z, w):
    rank = data["parent"].copy()
    if w == 0:
        return rank
    for i in np.flatnonzero(data["active"]):
        ids = data["ids"][i]
        ok = ids >= 0
        val = -data["x"][i, ok, 0].astype(np.float32) + w * z[i, ok]
        rank[i] = ids[ok][np.lexsort((ids[ok], -val))[:50]]
    return rank


def evaluate(data, models, h, out, name, lock):
    truth = [h["hid_idx"][h["hid_ptr"][r] : h["hid_ptr"][r + 1]] for r in data["rows"]]
    base = data["parent"]
    pred = inference(data, models)

    def metric(rank):
        return score(rank, base, truth, data["scene"])

    if lock is None:
        selection = {
            arm: [metric(render(data, z, w)) for w in GRID] for arm, z in pred.items()
        }
        lock = {
            k: int(np.argmax([s["harmonic"] for s in grid]))
            for k, grid in selection.items()
        }
        write(out / "lock.json", dict(grid=GRID, selection=selection, chosen=lock))
    rankings = {"parent": base}
    for arm, z in pred.items():
        rankings[arm + "_locked"] = render(data, z, GRID[lock[arm]])
        rankings[arm + "_active"] = render(data, z, 0.35)
    rankings["item_matched"] = render(data, pred["item"], GRID[lock["context"]])
    results = {}
    for k, v in rankings.items():
        m = metric(v)
        new = correct = 0
        for i in np.flatnonzero(data["active"]):
            membership = data["x"][i, :, 1] > 0
            outside = v[i][~np.isin(v[i], data["ids"][i, membership])]
            new += len(outside)
            correct += np.isin(outside, truth[i]).sum()
        m.update(outside_r16_120=int(new), correct_outside_r16_120=int(correct))
        results[k] = m
    np.savez_compressed(out / (name + "_ranks.npz"), rows=data["rows"], **rankings)
    return lock, results


def main(args):
    args.out.mkdir(exist_ok=True, parents=True)
    with np.load(args.root / "proc/holdout.npz") as z:
        h = dict(z)
    with np.load(args.fit) as z:
        pool = {k: z[k] for k in ("rows", "broad_ids", "broad_scores", "final_ids")}
    donors = np.load(args.source / "donors.npy")
    if np.intersect1d(donors, h["pl"]).size:
        raise ValueError("Specialist donor leakage")
    data = {}
    for s, mask in (
        (
            "fit",
            ((pool["rows"] >= 60000) & (pool["rows"] < 62000))
            | ((pool["rows"] >= 73000) & (pool["rows"] < 76000)),
        ),
        ("replication", (pool["rows"] >= 76000) & (pool["rows"] < 80000)),
    ):
        data[s] = {k: v[mask] for k, v in pool.items()}
    for part in ("selection", "confirmation", "fixed", "reserve"):
        name = "development" if part in ("selection", "confirmation") else part
        with np.load(args.heads / (name + ".npz")) as z:
            r = z["rows"]
            mask = (
                r < 63500
                if part == "selection"
                else r >= 63500 if part == "confirmation" else np.ones(len(r), bool)
            )
            data[part] = {
                k: z[k][mask]
                for k in ("rows", "broad_ids", "broad_scores", "final_ids")
            }
    rosters = np.concatenate([p["rows"] for p in data.values()])
    if len(np.unique(rosters)) != len(rosters):
        raise ValueError("Rosters overlap")
    store = Source(args)
    output = {}
    lock = None
    for name in ("fit", "selection", "confirmation", "fixed", "reserve", "replication"):
        p = data[name]
        if not np.array_equal(p["final_ids"], p["broad_ids"][:, :50]):
            raise ValueError("R16 replay")
        r = p["rows"]
        if name in ("fit", "replication"):
            offers = store.offers(store.query[r], masks(r, h), h["scenario"][r])
        else:
            with np.load(args.source / (name + "_offers.npz")) as z:
                np.testing.assert_array_equal(z["rows"], r)
                offers = [z[k] for k in ("native", "ordinary_solo")]
        box = store.data(p, offers, h)
        if name == "fit":
            models = train(box, args.out)
            continue
        lock, output[name] = evaluate(box, models, h, args.out, name, lock)
        write(args.out / "metrics.json", output)
        print(
            name,
            output[name]["context_locked"],
            output[name]["item_locked"],
            flush=True,
        )


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--root", type=Path, default=Path.home() / "dz")
    q.add_argument(
        "--fit",
        type=Path,
        default=Path("/dev/shm/deezer_recent_round/cf/cascade_train.npz"),
    )
    q.add_argument(
        "--heads", type=Path, default=Path("/dev/shm/deezer_nonparam_gc/heads")
    )
    q.add_argument(
        "--source",
        type=Path,
        default=Path("/dev/shm/deezer_recent_round/complement/standalone_run"),
    )
    q.add_argument("--out", type=Path, required=True)
    main(q.parse_args())
