"""Exhaustive matched catalog retrieval for native and four learned taste models."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from time import monotonic

import numpy as np
import torch

from evaluate_retrained_towers import parent,seed_matrix
from directional_sequence_control import read_panel
from mine_native_misses import NativeCatalog
from paired_taste_late_retrieval import Taste,catalog_matrices,profiles,HEADS,DIM
from retrain_residual_towers import Gallery,SIZE,cpu_load,cuda


ARMS=("focused","ordinary","shuffled_misses","warm")
DEPTH=500


@torch.inference_mode()
def retrieve(net,table,gallery,seed,logfreq):
    n=len(seed);ids=np.full((n,DEPTH),-1,np.int32);values=np.zeros((n,DEPTH),np.float16)
    use=np.flatnonzero(((seed>=0)&(seed<SIZE)).any(1))
    for begin in range(0,len(use),128):
        ix=use[begin:begin+128]
        obs=seed[ix];v,w,active=profiles(net,gallery,obs)
        dv=v.reshape(-1,DIM).half()
        best=torch.full((len(ix),DEPTH),-torch.inf,device="cuda")
        pos=torch.full_like(best,-1,dtype=torch.long)
        for lo in range(0,SIZE,131072):
            hi=min(lo+131072,SIZE)
            sim=(dv@table[lo:hi].T).view(len(ix),HEADS,-1).float()
            score=14*(.7*sim.masked_fill(~active[:,:,None],-100.).amax(1)+.3*(sim*w[:,:,None]).sum(1))
            score+=net.bias.clamp(0.,.7)*logfreq[lo:hi]
            a,b=np.nonzero((obs>=lo)&(obs<hi))
            score[cuda(a).long(),cuda(obs[a,b]-lo).long()]=-torch.inf
            top,where=score.topk(DEPTH,dim=1)
            best,order=torch.cat((best,top),1).topk(DEPTH,dim=1)
            pos=torch.gather(torch.cat((pos,where+lo),1),1,order)
        ids[ix],values[ix]=pos.int().cpu().numpy(),best.half().cpu().numpy()
    return ids,values


@torch.inference_mode()
def run(args):
    args.out.mkdir(parents=True,exist_ok=True)
    start=monotonic();torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(19*1024**3/torch.cuda.get_device_properties(0).total_memory)
    gallery=Gallery(SimpleNamespace(root=args.root,out=args.projection))
    native=NativeCatalog.__new__(NativeCatalog);native.item=gallery.items;native.bias=gallery.bias
    with np.load(args.root/"feat/item_stats.npz") as z: logfreq=cuda(z["cnt"][:SIZE]).log1p()
    models={}
    for k in ARMS:
        net=Taste("late")
        path=args.warm if k=="warm" else args.weights/(k+".pt")
        net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["state"])
        models[k]=net.cuda().eval()
    tables=catalog_matrices(models,gallery)
    windows=(("development","development_60000_65000"),("fresh",None),("fixed","validation"),("reserve","reserve_65000_70000"))
    if args.test:windows=(("test","test"),)
    for key,name in windows:
        out=args.out/(key+".npz")
        if out.is_file():continue
        if key=="fresh":
            with np.load(args.fresh/"fresh.npz") as z:
                rows,query,seed=z["rows"],z["query"],z["seed"]
        else:
            f=read_panel(parent(args,name))
            rows=f["rows"];seed=seed_matrix(f)
            query=cpu_load(args.root/"nn/out_v2"/("q_test.npy" if key=="test" else "q_holdout.npy"))[rows]
        ids=native.search(query,seed)
        data={"rows":rows,"native":ids}
        for arm in ARMS:
            ix,value=retrieve(models[arm],tables[arm],gallery,seed,logfreq)
            missing=ix[:,0]<0
            ix[missing]=ids[missing]
            data[arm]=ix;data[arm+"_scores"]=value
        tmp=out.with_name(out.stem+".part.npz")
        np.savez(tmp,**data);tmp.replace(out)
        print(key,len(rows),"seconds",round(monotonic()-start,1),"peak GiB",round(torch.cuda.max_memory_reserved()/1024**3,2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--fresh",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--warm",type=Path,default=Path("/dev/shm/dz-paired-taste-r16/results/late.pt"))
    p.add_argument("--projection",type=Path,default=Path.home()/"dz/experiment_parallel/research_next/arch_towers/fit")
    p.add_argument("--parent",type=Path,default=Path("/dev/shm/deezer_native_sl001_round13_heads"))
    p.add_argument("--reserve",type=Path,default=Path("/dev/shm/deezer_native_aligned_reserve_r13/reserve_65000_70000.npz"))
    p.add_argument("--test",action="store_true")
    run(p.parse_args())
