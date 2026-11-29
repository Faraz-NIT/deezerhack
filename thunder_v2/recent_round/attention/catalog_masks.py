"""Compare original and masked native queries against every metadata track."""

import argparse
from pathlib import Path

import numpy as np
import torch

from attention_gain import MIX, metrics, write


CATALOG = 8_249_131
WIDTH = 120
ARMS = ("native", "single_mask", "mask_ensemble")
WEIGHTS = (0.0, 0.25, 0.5, 1.0)


@torch.inference_mode()
def search(query, seen, gallery, bias):
    rankings = []
    for start in range(0, len(query), 96):
        sl = slice(start, start + 96)
        q = torch.as_tensor(query[sl], device="cuda").half()
        seed = torch.as_tensor(seen[sl], device="cuda")
        rr = torch.arange(len(q), device="cuda")[:,None].expand_as(seed)
        ids = torch.zeros((len(q),WIDTH),device="cuda",dtype=torch.long)
        top = torch.full(ids.shape,-torch.inf,device="cuda")
        for lo in range(0,len(bias),131072):
            hi = min(lo+131072,len(bias))
            approx = q @ gallery[lo:hi].T + bias[lo:hi]
            within = (seed>=lo)&(seed<hi)
            approx[rr[within],seed[within]-lo] = -torch.inf
            picks = approx.topk(WIDTH+40, dim=1, sorted=False).indices + lo
            rescored = (gallery[picks].float()*q.float()[:,None]).sum(-1) + bias[picks].float()
            top,perm = torch.cat((top,rescored),dim=1).topk(WIDTH,dim=1)
            ids = torch.cat((ids,picks),dim=1).gather(1,perm)
        rankings.append(ids.cpu().numpy().astype(np.int32))
    return np.vstack(rankings)


def blend(native, proposed, weight):
    if weight == 0:
        return native[:, :50].copy()
    result = []
    curve = 1/(20+np.arange(1,WIDTH+1))
    for orig, other in zip(native,proposed,strict=True):
        pool,inv = np.unique(np.r_[orig,other],return_inverse=True)
        score = np.bincount(inv,weights=np.r_[curve,curve*weight])
        result.append(pool[np.lexsort((pool,-score))[:50]])
    return np.asarray(result)


def run(args):
    args.out.mkdir(parents=True,exist_ok=True)
    with np.load(args.queries) as z:
        qs = dict(z)
    with np.load(args.root/'proc/holdout.npz') as z:
        h = dict(z)
    lookup = {r:i for i,r in enumerate(qs["rows"])}
    gallery = torch.as_tensor(np.load(args.root/'nn/out_v2/item_emb.npy',mmap_mode='c')[:CATALOG],device="cuda").half()
    bias = torch.as_tensor(np.load(args.root/'nn/out_v2/item_bias.npy',mmap_mode='c')[:CATALOG],device="cuda").half().reshape(-1)
    report = {}
    for index, name in enumerate(("selection","confirmation","fixed","reserve")):
        part = "development" if name in ("selection","confirmation") else name
        with np.load(args.heads/(part+".npz")) as z:
            rows = z["rows"]
            scene = h["scenario"][rows]
            ok = np.ones(len(rows),bool)
            if name == "selection":
                ok = rows<63500
            if name == "confirmation":
                ok = rows>=63500
            # Locked random subset with every scenario present for the standard metric.
            rng = np.random.default_rng(698442+index)
            chosen = np.sort(np.concatenate([rng.choice(np.flatnonzero(ok & (scene==s)),
                min(int(round(800*MIX[s])),int(np.sum(ok & (scene==s)))), replace=False) for s in range(6)]))
            ids = z["broad_ids"][chosen]
            assert np.array_equal(ids[:,:50],z["final_ids"][chosen])
        rows,scene = rows[chosen],scene[chosen]
        truth = [h["hid_idx"][h["hid_ptr"][r]:h["hid_ptr"][r+1]] for r in rows]
        seen = np.full((len(rows),25),-1,np.int32)
        for i,r in enumerate(rows):
            seed = h["seed_idx"][h["seed_ptr"][r]:h["seed_ptr"][r+1]]
            seen[i,:len(seed)] = seed
        features = [lookup[r] for r in rows]
        node = {"catalog":{}}
        retrieved = {}
        active = np.flatnonzero(scene>=2)
        for arm in ARMS:
            offers = ids.copy()
            offers[active] = search(qs[arm][features][active],seen[active],gallery,bias)
            retrieved[arm] = offers
            assert not np.any((offers[:,:,None]==seen[:,None,:]).any(2))
            hits = np.array([np.isin(offers[i],truth[i]).sum() for i in active])
            outside = np.array([np.isin(np.setdiff1d(offers[i],ids[i]),truth[i]).sum() for i in active])
            node["catalog"][arm] = dict(hits=int(hits.sum()),correct_outside_r16_120=int(outside.sum()),
                mean_seeded_recall120=float(np.mean(hits/[len(truth[i]) for i in active])))
        if name=="selection":
            selected = {}
            for arm,offers in retrieved.items():
                grid = {w:metrics(blend(ids,offers,w),truth,scene,ids[:,:50])["harmonic"] for w in WEIGHTS}
                selected[arm] = max(WEIGHTS,key=lambda w:(grid[w],-w))
                node[arm+"_grid"]=grid
            write(args.out/"lock.json",dict(selected=selected,selection_rows=rows.tolist()))
        ranks = {"parent":ids[:,:50]}
        for arm,offers in retrieved.items():
            ranks[arm] = blend(ids,offers,selected[arm])
        node["top50"]={k:metrics(pred,truth,scene,ids[:,:50]) for k,pred in ranks.items()}
        report[name]=node
        np.savez_compressed(args.out/(name+".npz"),rows=rows,**ranks,**{k+"_120":v for k,v in retrieved.items()})
        write(args.out/"metrics.json",report)
        print(name,selected,node["catalog"],flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--heads",type=Path,default=Path("/dev/shm/deezer_nonparam_gc/heads"))
    p.add_argument("--queries",type=Path,default=Path("augmentation/queries.npz"))
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
