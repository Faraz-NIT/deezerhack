"""Change attention-branch gain during inference in the frozen B+C playlist encoders."""

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch


ARMS = ("native", "attention", "feedforward")
GRID = (0.0, 0.025, 0.075, 0.15)
MIX = np.array([702, 682, 710, 722, 3500, 684]) / 7000
DISCOUNT = 1 / np.log2(np.arange(2, 52))
IDCG = np.r_[0, np.cumsum(DISCOUNT)]


def write(path, result):
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def encode(arch, model, ids, titles, has_title, arm, random_flag=None):
    calls = []
    handles = []
    def gain(_module, _args, out):
        calls.append(1)
        return out * 1.5
    if arm != "native":
        branch = "dropout1" if arm == "attention" else "dropout2"
        handles = [getattr(layer, branch).register_forward_hook(gain) for layer in model.tr.layers]
    try:
        qs = []
        with torch.inference_mode(), arch.AC():
            for start in range(0, len(ids), 384):
                sl = slice(start, start + 384)
                visible = torch.as_tensor(ids[sl], device="cuda")
                mask = visible >= 0
                random_scenario = mask.sum(1) == 25 if random_flag is None else torch.as_tensor(random_flag[sl], device="cuda")
                q = model.encode(visible.clamp_min(0), mask,
                                 torch.as_tensor(titles[sl], device="cuda"),
                                 torch.as_tensor(has_title[sl], device="cuda"),
                                 random_scenario)
                qs.append(q.float().cpu().numpy())
        if handles and len(calls) != len(qs) * len(handles):
            raise ValueError("Residual intervention bypassed by Transformer fast path")
        return np.concatenate(qs)
    finally:
        for handle in handles:
            handle.remove()


def queries(root, hold, rows, augmentation=False):
    folder = root / "nn/out_v2"
    sys.path.insert(0, str(folder))
    import nnlib as arch
    torch.backends.mha.set_fastpath_enabled(False)
    title = pq.read_table(root / "proc/train_meta.parquet", columns=["title"])["title"]
    seed = np.full((len(rows), 25), -1, np.int64)
    names = []
    for i, r in enumerate(rows):
        visible = hold["seed_idx"][hold["seed_ptr"][r]:hold["seed_ptr"][r+1]]
        seed[i, :len(visible)] = visible
        names.append(title[int(hold["pl"][r])].as_py() if hold["scenario"][r] in (0, 1, 4, 5) else None)
    text, has = arch.title_matrix(names)
    arms = ("native", "mask_ensemble", "single_mask") if augmentation else ARMS
    result = {k: [] for k in arms}
    for idx in range(2):
        checkpoint = arch.load_ckpt(str(folder / f"model_{idx}.pt"))
        cfg = checkpoint["args"]
        features = arch.prep(idmin=cfg["idmin"], entmin=cfg.get("entmin", 3), train=False)
        net = arch.Model(features, cfg["d"], cfg["layers"], cfg["heads"], cfg["dropout"]).cuda().eval()
        net.load_state_dict(checkpoint["model"])
        del checkpoint
        if augmentation:
            # Four complementary masks cover every position once while retaining its original position.
            # Keep the known random-25 scenario flag fixed even when individual interactions are masked.
            native = encode(arch, net, seed, text, has, "native")
            result["native"].append(native)
            ensemble = native.copy()
            active = (seed >= 0).sum(1) >= 5
            phases = (np.arange(seed.shape[1])[None, :] + rows[:, None]) % 4
            for phase in range(4):
                partial = seed.copy()
                partial[(phases == phase) & active[:, None]] = -1
                v = encode(arch, net, partial, text, has, "native", hold["scenario"][rows] == 5)
                ensemble += v
                if phase == 0:
                    result["single_mask"].append((native + v) / 2)
            result["mask_ensemble"].append(ensemble / 5)
        else:
            for arm in arms:
                q = encode(arch, net, seed, text, has, arm)
                result[arm].append(q)
        del net, features
        gc.collect()
        torch.cuda.empty_cache()
    result = {k: np.concatenate(members, axis=1) for k, members in result.items()}
    reference = np.load(folder / "q_holdout.npy", mmap_mode="r")[rows].astype(np.float32)
    error = np.linalg.norm(reference-result["native"],axis=1)/np.linalg.norm(reference,axis=1).clip(.01)
    print("Replay relative error max", float(error.max()), flush=True)
    if error.max() > .02:
        raise ValueError("Native checkpoint did not reproduce the stored encoder")
    return result, float(error.max())


def rank(ids, base, delta, weight):
    if weight == 0:
        return ids[:, :50].copy()
    scale = (base[:, 0] - base[:, 49]).clip(min=1e-6)
    value = base + weight * scale[:, None] * delta
    return np.take_along_axis(ids, np.argsort(-value, kind="stable", axis=1)[:, :50], axis=1)


def metrics(ranks, truth, scene, parent):
    per = []
    gained = lost = slots = 0
    for r, gold, old in zip(ranks, truth, parent, strict=True):
        hit = np.isin(r, gold)
        new = ~np.isin(r, old)
        lost_mask = ~np.isin(old, r)
        gained += (new & hit).sum()
        lost += (lost_mask & np.isin(old, gold)).sum()
        slots += new.sum()
        per.append([hit @ DISCOUNT / IDCG[min(len(gold), 50)], hit.sum()/len(gold)])
    values = np.asarray(per)
    d, r = MIX @ np.array([values[scene == k].mean(0) for k in range(6)])
    return dict(harmonic=2*d*r/(d+r), ndcg=d, recall=r, gained=int(gained),
                displaced=int(lost), replaced=int(slots))


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.root / "proc/holdout.npz") as h:
        hold = dict(h)
    bank = {}
    for part in ("development", "fixed", "reserve"):
        with np.load(args.heads / (part + ".npz")) as z:
            bank[part] = {k:z[k] for k in ("rows","broad_ids","broad_scores","final_ids")}
    rows = np.concatenate([v["rows"] for v in bank.values()])
    if len(rows) != len(np.unique(rows)):
        raise ValueError("Reporting panels overlap")
    q, error = queries(args.root, hold, rows, args.augmentation)
    treatment, control = ("mask_ensemble", "single_mask") if args.augmentation else ARMS[1:]
    embed = np.load(args.root/"nn/out_v2/item_emb.npy", mmap_mode="r")
    report = dict(grid=GRID, native_max_relative_error=error, treatment=treatment, control=control,
                  scope="5, 10 or 25 visible tracks" if args.augmentation else "first 5 or 10 visible tracks")
    if args.augmentation:
        np.savez(args.out/"queries.npz",rows=rows,**q)
    else:
        report["gain"] = 1.5
    cursor = 0
    for part, p in bank.items():
        rows = p["rows"]
        scene = hold["scenario"][rows]
        ids,base,parent = (p[k] for k in ("broad_ids","broad_scores","final_ids"))
        if not np.array_equal(ids[:,:50],parent) or np.any(ids < 0):
            raise ValueError("Invalid native R16 head")
        eligible = np.isin(scene, [2,3,4,5] if args.augmentation else [2,3,4])
        truth = [hold["hid_idx"][hold["hid_ptr"][i]:hold["hid_ptr"][i+1]] for i in rows]
        delta = {k:np.zeros(ids.shape,np.float32) for k in (treatment, control)}
        for st in range(0,len(ids),96):
            sl = slice(st,min(st+96,len(ids)))
            inds = np.arange(sl.start,sl.stop) + cursor
            e = embed[ids[sl]].astype(np.float32)
            native = q["native"][inds]
            for arm in delta:
                alt = q[arm][inds]
                alt = alt * (np.linalg.norm(native,axis=1)/np.linalg.norm(alt,axis=1).clip(1e-6))[:,None]
                raw = np.einsum("bij,bj->bi",e,alt-native)
                lo,hi = np.quantile(raw,[.1,.9],axis=1)
                delta[arm][sl] = np.clip((raw-raw.mean(1,keepdims=True))/(hi-lo).clip(1e-6)[:,None],-2,2)
        for v in delta.values():
            v[~eligible] = 0
        def evaluate(r, mask):
            return metrics(r[mask], [truth[i] for i in np.flatnonzero(mask)],scene[mask],parent[mask])
        if part == "development":
            sel = rows < 63500
            weights = {}
            for arm,values in delta.items():
                scores = {w:evaluate(rank(ids,base,values,w),sel)["harmonic"] for w in GRID}
                weights[arm] = max(GRID,key=lambda w:(scores[w],-w))
                report[arm+"_selection"] = scores
            write(args.out/"lock.json", dict(weights=weights, **report))
            report["weights"] = weights
        mask = rows >= 63500 if part=="development" else np.ones(len(rows),bool)
        label = "confirmation" if part == "development" else part
        ranks = dict(parent=parent, locked=rank(ids,base,delta[treatment],weights[treatment]),
                     control=rank(ids,base,delta[control],weights[control]),
                     matched=rank(ids,base,delta[control],weights[treatment]),
                     active=rank(ids,base,delta[treatment],.025))
        report[label] = {k:evaluate(v,mask) for k,v in ranks.items()}
        np.savez_compressed(args.out/(label+"_ranks.npz"),rows=rows[mask],**{k:v[mask] for k,v in ranks.items()})
        write(args.out/"metrics.json",report)
        print(label,report[label]["locked"],flush=True)
        cursor += len(rows)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.home()/"dz")
    parser.add_argument("--heads",type=Path,default=Path("/dev/shm/deezer_nonparam_gc/heads"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--augmentation",action="store_true")
    run(parser.parse_args())
