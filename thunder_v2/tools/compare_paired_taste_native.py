"""Replay native catalog retrieval on the same seeded rows used for paired tastes."""

import argparse
from pathlib import Path

import numpy as np
import torch

from directional_sequence_control import read_panel
from evaluate_retrained_towers import parent, seed_matrix
from item_effect_rerank import truth
from paired_taste_late_retrieval import DEPTH, METHODS, catalog_metrics
from retrain_residual_towers import SIZE, cpu_load, cuda, save_json, sha


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    args.out.mkdir(parents=True,exist_ok=False)
    q=cpu_load(args.root/"nn/out_v2/q_holdout.npy")
    source=cpu_load(args.root/"nn/out_v2/item_emb.npy")
    items=torch.empty((SIZE,512),device="cuda",dtype=torch.float16)
    for start in range(0,SIZE,65536):
        s=slice(start,min(start+65536,SIZE))
        items[s]=cuda(source[s],torch.float16)
    bias=cuda(cpu_load(args.root/"nn/out_v2/item_bias.npy")[:SIZE],torch.float16)
    names={0:"validation",62000:"development_60000_65000",63500:"development_60000_65000",65000:"reserve_65000_70000"}
    result={}
    for start,end in ((62000,63500),(63500,65000),(0,10000),(65000,70000)):
        panel=read_panel(parent(args,names[start]))
        seeds=seed_matrix(panel)
        rows=panel["rows"]
        selected=[]
        for sc in range(1,6):
            eligible=np.flatnonzero((rows>=start)&(rows<end)&(panel["scenario"]==sc))
            selected.extend(np.random.default_rng(44019+sc+start).choice(eligible,min(128,len(eligible)),replace=False))
        sel=np.sort(selected)
        native=np.empty((len(sel),DEPTH),np.int32)
        for begin in range(0,len(sel),192):
            ix=sel[begin:begin+192]
            qry=cuda(q[rows[ix]],torch.float16)
            best=torch.full((len(ix),DEPTH),-torch.inf,device="cuda")
            pos=torch.full_like(best,-1,dtype=torch.long)
            for low in range(0,SIZE,131072):
                high=min(low+131072,SIZE)
                logits=(qry@items[low:high].T+bias[low:high]).float()
                a,b=np.nonzero((seeds[ix]>=low)&(seeds[ix]<high))
                logits[cuda(a).long(),cuda(seeds[ix][a,b]-low).long()]=-torch.inf
                value,index=logits.topk(DEPTH,dim=1)
                best,which=torch.cat((best,value),1).topk(DEPTH,dim=1)
                pos=torch.gather(torch.cat((pos,index+low),1),1,which)
            native[begin:begin+len(ix)]=pos.int().cpu().numpy()
        dest=args.out/f"native_{start}_{end}.npz"
        np.savez_compressed(dest,rows=rows[sel],native=native)
        stats=catalog_metrics(panel,sel,{"native":native})["native"]
        report={"native_exhaustive":stats,"sha256":sha(dest)}
        result[str(start)]=report
        save_json(args.out/"native_metrics.json",result)
        print(start,stats,flush=True)


def overlap(args):
    names={0:"validation",62000:"development_60000_65000",63500:"development_60000_65000",65000:"reserve_65000_70000"}
    result={}
    for a,b in ((62000,63500),(63500,65000),(0,10000),(65000,70000)):
        f=read_panel(parent(args,names[a]))
        with np.load(args.out/f"native_{a}_{b}.npz") as x,np.load(args.source/f"catalog_{a}_{b}.npz") as y:
            if not np.array_equal(x["rows"],y["rows"]):raise ValueError("Catalog query row mismatch")
            selected=np.searchsorted(f["rows"],x["rows"])
            native=x["native"]
            result[str(a)]={}
            for k in METHODS:
                tracks=y[k]
                extra,omitted,truth_total,over=0,0,0,0
                for i,old,new in zip(selected,native,tracks,strict=True):
                    target=truth(f,i)
                    before=np.isin(target,old)
                    after=np.isin(target,new)
                    extra+=np.count_nonzero(after&~before)
                    omitted+=np.count_nonzero(before&~after)
                    truth_total+=len(target)
                    over+=np.isin(new,old).sum()
                result[str(a)][k]={"new_hidden_tracks":int(extra),"omitted_native_hidden_tracks":int(omitted),
                                    "hidden_tracks":int(truth_total),"mean_candidate_overlap":float(over/(len(tracks)*DEPTH))}
    save_json(args.out/"native_complementarity.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--parent",type=Path,default=Path("/dev/shm/deezer_native_sl001_round13_heads"))
    p.add_argument("--reserve",type=Path,default=Path("/dev/shm/deezer_native_aligned_reserve_r13/reserve_65000_70000.npz"))
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--overlap",action="store_true")
    args=p.parse_args()
    overlap(args) if args.overlap else run(args)
