"""Train a multimodal specialist, controlling the redundancy of its logits with a frozen teacher."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

source = Path("/dev/shm/deezer_recsys25/retrieval")
if not source.is_dir():
    source = Path(__file__).resolve().parents[2] / "recsys25/retrieval"
sys.path.insert(0, str(source))
from denoise import CATALOG, gallery, score, write

ARMS = ("ordinary", "decorrelated")
WEIGHTS = (0.0, 0.15, 0.45, 0.80, 1.25)
DEPTH = 120


class Specialist(nn.Module):
    def __init__(self):
        super().__init__()
        self.role = nn.Embedding(6, 16)
        self.query = nn.Sequential(
            nn.Linear(512 + 3 * 256 + 16, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 256),
        )

    def forward(self, native, content, seeds, scene):
        valid = (seeds >= 0) & (seeds < CATALOG)
        emb = content[torch.where(valid, seeds, CATALOG).long()].float()
        count = valid.sum(1, keepdim=True).clamp_min(1)
        mean = emb.sum(1) / count
        pos = torch.arange(1, seeds.shape[1] + 1, device=seeds.device)[None, :]
        # The order in the random-25 case is immaterial.
        weight = torch.where(scene[:, None] == 5, torch.ones_like(pos), pos) * valid
        recent = (emb * weight[:, :, None]).sum(1) / weight.sum(
            1, keepdim=True
        ).clamp_min(1)
        sd = (emb.square().sum(1) / count - mean.square()).clamp_min(1e-8).sqrt()
        features = torch.cat(
            (
                F.layer_norm(native.float(), (512,)),
                mean * 8,
                recent * 8,
                sd * 8,
                self.role(scene.long()),
            ),
            dim=1,
        )
        return F.normalize(self.query(features), dim=1) * 5.0


def prep(args, hidden_aliases):
    samples = []
    paths = [args.views / f"view{i}.npz" for i in range(2)]
    donor_ids = None
    for path in paths:
        with np.load(path) as z:
            rows = z["donors"]
            if np.intersect1d(rows, hidden_aliases).size or len(np.unique(rows)) != len(
                rows
            ):
                raise ValueError("Donor playlist leakage or repetition")
            if donor_ids is not None and not np.array_equal(donor_ids, rows):
                raise ValueError("The two views must share the exact donor roster")
            donor_ids = rows
            sel = np.random.default_rng(957799).permutation(len(rows))[
                : min(len(rows), args.donors)
            ]
            samples.append(
                {
                    k: torch.as_tensor(z[k][sel], device="cuda")
                    for k in ("query", "seed", "scene", "candidates")
                }
            )
    np.save(args.out / "donors.npy", donor_ids[sel])
    return samples


def train(args, views, items, bias, content):
    models = {}
    opts = {}
    history = {}
    for arm in ARMS:
        torch.manual_seed(2909)
        models[arm] = Specialist().cuda()
        opts[arm] = torch.optim.AdamW(
            models[arm].parameters(), lr=0.001, weight_decay=0.01
        )
        history[arm] = []
    for epoch in range(4):
        sample = views[epoch % 2]
        keep = torch.where(sample["scene"] > 0)[0]
        rng = torch.Generator(device="cuda").manual_seed(5530 + epoch)
        order = keep[torch.randperm(len(keep), generator=rng, device="cuda")]
        loss_log = {k: [] for k in ARMS}
        for ix in order.split(256):
            q, seed, sc, pool = [
                sample[k][ix] for k in ("query", "seed", "scene", "candidates")
            ]
            pid = pool.clamp_min(0).long()
            teacher = (items[pid] @ q.to(items.dtype)[:, :, None]).squeeze(
                2
            ).float() + bias[pid]
            positive = pool[:, :12] >= 0
            # Measure shared score direction only among the same sampled negatives.
            t = teacher[:, 12:]
            t = F.normalize(t - t.mean(1, keepdim=True), dim=1)
            for arm in ARMS:
                vector = models[arm](q, content, seed, sc)
                addition = torch.bmm(content[pid].float(), vector[:, :, None]).squeeze(
                    2
                )
                joint = ((teacher + addition) / 1.4).masked_fill(pool < 0, -1e4)
                loss = (
                    -(joint.log_softmax(1)[:, :12] * positive).sum(1)
                    / positive.sum(1).clamp_min(1)
                ).mean()
                s = addition[:, 12:]
                s = F.normalize(s - s.mean(1, keepdim=True), dim=1)
                corr = (s * t).sum(1)
                penal = corr.relu().square().mean()
                obj = loss + (0.65 * penal if arm == "decorrelated" else 0)
                opt = opts[arm]
                opt.zero_grad(set_to_none=True)
                obj.backward()
                torch.nn.utils.clip_grad_norm_(models[arm].parameters(), 1.0)
                opt.step()
                loss_log[arm].append(torch.stack((loss.detach(), corr.mean().detach())))
        for arm in ARMS:
            history[arm].append(torch.stack(loss_log[arm]).mean(0).cpu().tolist())
        print("Epoch", epoch + 1, {arm: history[arm][-1] for arm in ARMS}, flush=True)
    torch.save({k: v.state_dict() for k, v in models.items()}, args.out / "models.pt")
    write(args.out / "training.json", history)
    return models


@torch.inference_mode()
def retrieve(args, q, seeds, scene, native, bias, content, models, prior):
    names = ("native", "ordinary", "decorrelated", "ordinary_solo", "decorrelated_solo")
    results = {name: np.full((len(seeds), DEPTH), -1, dtype=np.int32) for name in names}
    active = np.flatnonzero((scene > 0) & ((seeds >= 0) & (seeds < CATALOG)).any(1))
    for lo in range(0, len(active), 192):
        ix = active[lo : lo + 192]
        query = torch.as_tensor(q[ix], device="cuda").to(native.dtype)
        seed = torch.as_tensor(seeds[ix], device="cuda").long()
        cases = torch.as_tensor(scene[ix], device="cuda").long()
        vectors = [models[arm](query, content, seed, cases).half() for arm in ARMS]
        mixture = 0.35 if prior is not None else 1.0
        records = {
            k: (
                torch.full((len(ix), DEPTH), -torch.inf, device="cuda"),
                torch.full((len(ix), DEPTH), -1, device="cuda", dtype=torch.int32),
            )
            for k in names
        }
        for start in range(0, CATALOG, 65536):
            end = min(start + 65536, CATALOG)
            teacher = torch.addmm(
                bias[start:end].to(native.dtype)[None, :], query, native[start:end].T
            ).float()
            vectorscore = [(v @ content[start:end].T).float() for v in vectors]
            if prior is not None:
                vectorscore = [
                    3.0 * v + models[arm].prior_weight.clamp(0, 2) * prior[start:end]
                    for arm, v in zip(ARMS, vectorscore, strict=True)
                ]
            rr, cc = torch.where((seed >= start) & (seed < end))
            for name, values in zip(
                names,
                (
                    teacher,
                    teacher + mixture * vectorscore[0],
                    teacher + mixture * vectorscore[1],
                    *vectorscore,
                ),
                strict=True,
            ):
                values[rr, seed[rr, cc] - start] = -torch.inf
                v, i = values.topk(DEPTH, dim=1, sorted=False)
                old_v, old_i = records[name]
                joined, idx = torch.cat((old_v, v), dim=1).topk(DEPTH, dim=1)
                ids = torch.cat((old_i, (i + start).int()), dim=1).gather(1, idx)
                records[name] = (joined, ids)
        for k, (_, ids) in records.items():
            results[k][ix] = ids.cpu().numpy()
        if lo % 2112 == 0:
            print(
                "Exhaustive gallery queries", lo + len(ix), "/", len(active), flush=True
            )
    for ids in results.values():
        chosen = ids[active]
        if (
            np.any((chosen[:, :, None] == seeds[active, None, :]).any(2))
            or (np.diff(np.sort(chosen, axis=1), axis=1) == 0).any()
        ):
            raise ValueError("Invalid recommendation from full-catalog retrieval")
    return results


def top50(parent, broad, native, extra, weight):
    result = parent.copy()
    if weight == 0:
        return result
    rr = 1 / (20.0 + np.arange(1, DEPTH + 1))
    for i in np.flatnonzero(extra[:, 0] >= 0):
        ids = np.unique(np.r_[broad[i], native[i], extra[i]])
        b, n, e = [np.searchsorted(ids, g[i]) for g in (broad, native, extra)]
        # The censored rank prior is identical for missing items in every source.
        prior = np.full(len(ids), 1 / 171.0)
        prior[b] = rr
        residual = np.zeros(len(ids))
        residual[e] += rr - 1 / 171.0
        residual[n] -= rr - 1 / 171.0
        order = np.lexsort((ids, -(prior + weight * residual)))
        result[i] = ids[order[:50]]
    return result


def evaluate_panel(out, role, p, rows, truth, scene, res, locked):
    base = p["final_ids"][rows]
    alltop = p["broad_ids"][rows]
    relevant = [truth[i] for i in rows]
    sc = scene[rows]
    arrays = {k: v[rows] for k, v in res.items()}
    active = np.flatnonzero(arrays["native"][:, 0] >= 0)
    candidate = {}
    for arm, offers in arrays.items():
        hits = []
        unique = []
        index = []
        for j in active:
            mask = np.isin(offers[j], relevant[j])
            hits.append(int(mask.sum()))
            unique.append(int((mask & ~np.isin(offers[j], arrays["native"][j])).sum()))
            index.append(int((mask & ~np.isin(offers[j], alltop[j])).sum()))
        length = np.asarray([len(relevant[j]) for j in active])
        candidate[arm] = dict(
            recall120=float(np.mean(hits / length)),
            correct=int(sum(hits)),
            correct_outside_native=int(sum(unique)),
            correct_outside_r16=int(sum(index)),
        )

    def render(arm, w):
        return top50(base, alltop, arrays["native"], arrays[arm], w)

    if locked is None:
        selection = {
            arm: [score(render(arm, w), base, relevant, sc) for w in WEIGHTS]
            for arm in ARMS
        }
        locked = {
            arm: int(np.argmax([d["harmonic"] for d in v]))
            for arm, v in selection.items()
        }
        write(out / "lock.json", dict(grid=WEIGHTS, chosen=locked, selection=selection))
    rankings = {"parent": base}
    for arm in ARMS:
        rankings[arm + "_locked"] = render(arm, WEIGHTS[locked[arm]])
        rankings[arm + "_active"] = render(arm, 0.45)
    rankings["ordinary_matched"] = render("ordinary", WEIGHTS[locked["decorrelated"]])
    metrics = {k: score(v, base, relevant, sc) for k, v in rankings.items()}
    np.savez_compressed(out / (role + "_ranks.npz"), rows=p["rows"][rows], **rankings)
    np.savez_compressed(out / (role + "_offers.npz"), rows=p["rows"][rows], **arrays)
    return locked, dict(score=metrics, candidates=candidate)


def main(args):
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.root / "proc/holdout.npz") as z:
        aliases, hid, hp, seed, sp, sc = [
            z[k]
            for k in ("pl", "hid_idx", "hid_ptr", "seed_idx", "seed_ptr", "scenario")
        ]
    views = prep(args, aliases)
    path = args.root / "nn/out_v2"
    native = torch.as_tensor(
        np.load(path / "item_emb.npy", mmap_mode="c")[:CATALOG], device="cuda"
    )
    bias = torch.as_tensor(
        np.load(path / "item_bias.npy", mmap_mode="c")[:CATALOG], device="cuda"
    ).half()
    content = gallery(args.root)
    prior = None
    if args.standalone:
        from standalone import train_global

        models, prior = train_global(
            args, views, native, bias, content, Specialist, CATALOG, ARMS, write
        )
    else:
        models = train(args, views, native, bias, content)
    for m in models.values():
        m.eval()
    query = np.load(path / "q_holdout.npy", mmap_mode="r")
    report = {}
    locked = None
    for name in ("development", "fixed", "reserve"):
        with np.load(args.heads / (name + ".npz")) as z:
            p = {k: z[k] for k in ("rows", "broad_ids", "final_ids")}
        r = p["rows"]
        if not np.array_equal(p["broad_ids"][:, :50], p["final_ids"]):
            raise ValueError("Frozen shortlist does not replay")
        visible = np.full((len(r), 25), -1, dtype=np.int32)
        truth = [hid[hp[i] : hp[i + 1]] for i in r]
        for j, i in enumerate(r):
            s = seed[sp[i] : sp[i + 1]]
            visible[j, : len(s)] = s
        offers = retrieve(
            args, query[r], visible, sc[r], native, bias, content, models, prior
        )
        parts = (
            {
                "selection": np.flatnonzero(r < 63500),
                "confirmation": np.flatnonzero(r >= 63500),
            }
            if name == "development"
            else {name: np.arange(len(r))}
        )
        for role, rows in parts.items():
            locked, report[role] = evaluate_panel(
                args.out, role, p, rows, truth, sc[r], offers, locked
            )
            print(role, report[role], flush=True)
            write(args.out / "metrics.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standalone", action="store_true")
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument(
        "--heads", type=Path, default=Path("/dev/shm/deezer_nonparam_gc/heads")
    )
    parser.add_argument("--views", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--donors", type=int, default=65536)
    main(parser.parse_args())
