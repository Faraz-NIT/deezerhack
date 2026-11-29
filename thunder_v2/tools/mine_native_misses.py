"""Identify exact native top-500 misses in two independent warm-start training masks."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from retrain_residual_towers import SEED,SIZE,POS,cpu_load,cuda,save_json,sha


class NativeCatalog:
    def __init__(self,root):
        src=cpu_load(root/"nn/out_v2/item_emb.npy")
        self.item=torch.empty((SIZE,512),device="cuda",dtype=torch.float16)
        for begin in range(0,SIZE,65536):
            s=slice(begin,min(begin+65536,SIZE))
            self.item[s]=cuda(src[s],torch.float16)
        self.bias=cuda(cpu_load(root/"nn/out_v2/item_bias.npy")[:SIZE],torch.float16)

    @torch.inference_mode()
    def search(self,query,seed,depth=500):
        result=np.empty((len(query),depth),np.int32)
        for begin in range(0,len(query),256):
            sl=slice(begin,min(len(query),begin+256))
            q=cuda(query[sl],torch.float16);visible=seed[sl]
            best=torch.full((len(q),depth),-torch.inf,device="cuda")
            places=torch.full_like(best,-1,dtype=torch.long)
            for lo in range(0,SIZE,131072):
                hi=min(lo+131072,SIZE)
                native=(q@self.item[lo:hi].T+self.bias[lo:hi]).float()
                a,b=np.nonzero((visible>=lo)&(visible<hi))
                native[cuda(a).long(),cuda(visible[a,b]-lo).long()]=-torch.inf
                val,ix=native.topk(depth,dim=1)
                best,r=torch.cat((best,val),1).topk(depth,dim=1)
                places=torch.gather(torch.cat((places,ix+lo),1),1,r)
            result[sl]=places.int().cpu().numpy()
        return result


def run(args):
    start=monotonic()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    views=[]
    for v in range(2):
        with np.load(args.packs/f"view{v}.npz") as z:
            views.append({k:z[k] for k in ("donors","seed","query","candidates")})
    donors=views[0]["donors"]
    assert np.array_equal(donors,views[1]["donors"])
    with np.load(args.root/"proc/holdout.npz") as z:
        assert not np.intersect1d(z["pl"],donors).size
    initial_fit=np.random.default_rng(SEED).permutation(len(donors))[4000:]
    both=np.logical_and.reduce([((v["seed"]>=0)&(v["seed"]<SIZE)).any(1) for v in views])
    groups=np.sort(np.random.default_rng(1986317).choice(initial_fit[both[initial_fit]],8192,replace=False))
    catalog=NativeCatalog(args.root)
    info={"donors":8192,"views":2,"depth":500,"size":SIZE,"masks":[]}
    result={"indices":groups,"donors":donors[groups]}
    for k,view in enumerate(views):
        native=catalog.search(view["query"][groups],view["seed"][groups])
        pos=view["candidates"][groups,:POS]
        hit=np.stack([np.isin(ids,row) for ids,row in zip(pos,native,strict=True)])
        miss=(pos>=0)&~hit
        result[f"miss{k}"]=miss
        info["masks"].append({"view":k,"positive":int((pos>=0).sum()),"native_misses":int(miss.sum()),
                              "with_hits_and_misses":int((miss.any(1)&hit.any(1)).sum())})
        print("Mined",info["masks"][-1],round(monotonic()-start,1),flush=True)
    np.savez_compressed(args.out/"donors.npz",**result)
    info["sha256"]=sha(args.out/"donors.npz");save_json(args.out/"mining.json",info)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--packs",type=Path,default=Path("/dev/shm/dz-fresh-r12-views-retry"))
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
