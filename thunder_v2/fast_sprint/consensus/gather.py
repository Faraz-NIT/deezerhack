"""Gather the same deployable sources on the untouched report rosters and the official test."""

from pathlib import Path
import argparse
import numpy as np


def main(args):
    root=args.root
    args.out.mkdir(parents=True,exist_ok=True)
    for split,lo,hi in (("selection",62000,63500),("confirmation",63500,65000),("fixed",0,10000),("reserve",65000,70000),("replication",77000,80000),("official",0,7000)):
        side="test" if split=="official" else "holdout"
        if side=="test":
            ptr=np.load(root/"proc/test_indptr.npy"); seed=np.load(root/"proc/test_indices.npy")
        else:
            with np.load(root/"proc/holdout.npz") as z: ptr,seed=z["seed_ptr"],z["seed_idx"]
        rows=np.arange(lo,hi)
        def arr(path): return np.load(root/path,mmap_mode="r")
        cand=arr(f"feat/v3_{side}_cand.npy")
        score=arr(f"xenc/v3_{side}_xenc3.npy")
        mm=arr(f"nn/out_mm/{side}_ix.npy")
        native=arr(f"nn/out_v2/{side}_ix.npy")
        tail=arr(f"nn/out_mm/tail_{side}_ix.npy")
        out={k:np.full((len(rows),80),-1,np.int32) for k in ("xenc","native","mm","tail")}
        for j,r in enumerate(rows):
            known=set(seed[ptr[r]:ptr[r+1]].tolist())
            raw=score[r,:,0].astype(np.float32)
            top=cand[r,np.argsort(-np.where(np.isfinite(raw),raw,-np.inf),kind="stable")]
            for name,tracks in (("xenc",top),("native",native[r]),("mm",mm[r]),("tail",tail[r])):
                seen=known.copy(); count=0
                for track in tracks:
                    t=int(track)
                    if 0<=t<8249131 and t not in seen:
                        seen.add(t);out[name][j,count]=t;count+=1
                        if count==80: break
        np.savez_compressed(args.out/(split+"_sources.npz"),rows=rows,**out)
        print(split,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--out",type=Path,required=True)
    main(p.parse_args())
