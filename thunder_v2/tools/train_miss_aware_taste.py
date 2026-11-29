"""Fine-tune the saved learned taste retriever with exact native retrieval miss labels."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from paired_taste_late_retrieval import Taste,visible
from retrain_residual_towers import Gallery,SIZE,POS,cuda,save_json,sha


METHODS=("focused","ordinary","shuffled_misses")


def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    start=monotonic();torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(17*1024**3/torch.cuda.get_device_properties(0).total_memory)
    gallery=Gallery(SimpleNamespace(root=args.root,out=args.projection))
    del gallery.items,gallery.bias
    torch.cuda.empty_cache()
    with np.load(args.root/"feat/item_stats.npz") as z: counts=cuda(z["cnt"][:SIZE])
    cum=counts.long().cumsum(0);total=int(cum[-1]);logfreq=counts.log1p()
    with np.load(args.masks/"donors.npz") as z:
        ix=z["indices"];donors=z["donors"];miss=[cuda(z[f"miss{i}"]) for i in range(2)]
    views=[]
    for i in range(2):
        with np.load(args.packs/f"view{i}.npz") as z:
            assert np.array_equal(z["donors"][ix],donors)
            views.append((cuda(z["seed"][ix]),cuda(z["candidates"][ix])))
    with np.load(args.root/"proc/holdout.npz") as z: assert np.intersect1d(z["pl"],donors).size==0
    reports={"warm_checkpoint_sha256":sha(args.warm),"miss_labels_sha256":sha(args.masks/"donors.npz"),
             "donors":len(donors),"views":2,"epochs":5,"batch":192,"lr":.0005,"miss_weight":5,
             "objective":"Matched hard-negative and importance-corrected sampled-catalog losses; 5x positive weight for native top500 misses, ordinary 1x, negative control shuffles misses only within query-positive slots.",
             "models":{}}
    for method in METHODS:
        model=Taste("late")
        model.load_state_dict(torch.load(args.warm,map_location="cpu",weights_only=True)["state"])
        model=model.cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.02)
        history=[]
        for epoch in range(5):
            gen=torch.Generator(device="cuda").manual_seed(923713+epoch)
            control=torch.Generator(device="cuda").manual_seed(88773+epoch)
            order=torch.randperm(2*len(donors),device="cuda",generator=gen)
            total_loss=torch.zeros((),device="cuda")
            for keys in order.split(192):
                group=(keys%len(donors)).long();vflag=keys>=len(donors)
                seed=torch.where(vflag[:,None],views[1][0][group],views[0][0][group])
                pool=torch.where(vflag[:,None],views[1][1][group],views[0][1][group])
                targets=torch.where(vflag[:,None],miss[1][group],miss[0][group])
                positive=pool[:,:POS]>=0
                if method=="ordinary":
                    targets=torch.zeros_like(targets)
                elif method=="shuffled_misses":
                    positions=(~positive).float()+.9*torch.rand(positive.shape,device="cuda",generator=control)
                    dest=(~positive).long().argsort(dim=1,stable=True)
                    src=positions.argsort(1)
                    targets=torch.zeros_like(targets).scatter(1,dest,torch.gather(targets,1,src))
                random=torch.cat((torch.randint(SIZE,(len(group),32),device="cuda",generator=gen),
                                  torch.searchsorted(cum,torch.randint(total,(len(group),32),device="cuda",generator=gen),right=True)),1)
                logq=(64*(.5/SIZE+.5*counts[random]/total)).log()
                ids=torch.cat((pool.clamp_min(0).long(),random),dim=1)
                feats,known=visible(gallery,seed)
                scores=model.logits(model.profiles(feats,known),model.items(gallery.feat[ids]),logfreq[ids])
                hard=scores[:,:pool.shape[1]].masked_fill(pool<0,-300.)
                lhard=-hard.log_softmax(1)[:,:POS]
                collide=(random[:,:,None]==pool[:,None,:POS]).any(-1)
                logz=(scores[:,pool.shape[1]:]-logq).masked_fill(collide,-torch.inf).logsumexp(1,keepdim=True)
                lglobal=F.softplus(logz-hard[:,:POS])
                wt=positive*(1.+4.*targets)
                # Per-query renormalization keeps gradients from long playlists from dominating.
                loss=(wt*(.40*lhard+.60*lglobal)).sum(1).div(wt.sum(1).clamp_min(1.)).mean()
                opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                total_loss+=loss.detach()*len(keys)
            history.append(float(total_loss/(2*len(donors))))
        path=args.out/(method+".pt")
        torch.save({"mode":"late","state":{k:v.cpu() for k,v in model.state_dict().items()}},path)
        reports["models"][method]={"training_loss":history,"sha256":sha(path)}
        save_json(args.out/"training.json",reports)
        print(method,history[-1],round(monotonic()-start,1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--projection",type=Path,default=Path.home()/"dz/experiment_parallel/research_next/arch_towers/fit")
    p.add_argument("--warm",type=Path,default=Path("/dev/shm/dz-paired-taste-r16/results/late.pt"))
    p.add_argument("--packs",type=Path,default=Path("/dev/shm/dz-fresh-r12-views-retry"))
    p.add_argument("--masks",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
