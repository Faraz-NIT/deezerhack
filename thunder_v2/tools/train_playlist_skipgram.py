"""Fit item embeddings on held-out-safe Deezer playlist co-occurrences."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ARMS = ("playlist", "forward_window", "shuffled")


def corpus(root, basis):
    with np.load(basis) as z:
        vocab=z["track_ids"].astype(np.int32)
    if len(np.unique(vocab))!=len(vocab) or np.any((vocab<0)|(vocab>=8249131)):
        raise ValueError("Invalid shared graph vocabulary")
    proc=root/"proc"
    idx=np.load(proc/"train_indices.npy",mmap_mode="r")
    ptr=np.load(proc/"train_indptr.npy",mmap_mode="r")
    mapping=np.full(len(np.load(proc/"track_artist.npy",mmap_mode="r")),-1,dtype=np.int32)
    mapping[vocab]=np.arange(len(vocab))
    keep=np.ones(len(ptr)-1,dtype=bool)
    with np.load(proc/"holdout.npz") as z:
        keep[z["pl"]]=False
    local=mapping[idx]
    seen=(local>=0)&np.repeat(keep,np.diff(ptr))
    c=np.r_[np.int32(0),np.cumsum(seen,dtype=np.int32)]
    lengths=c[ptr[1:]]-c[ptr[:-1]]
    vec=local[seen]
    if len(vec)>=np.iinfo(np.int32).max or keep.sum()!=890000:
        raise ValueError("Unexpected interaction corpus")
    ends=lengths.cumsum(dtype=np.int32)
    starts=ends-lengths
    # Each retained anchor has at least one later in-vocabulary item.
    room=np.maximum(lengths-1,0)
    end=room.cumsum(dtype=np.int32)
    return vocab,vec,starts,ends,end,int(keep.sum())


class SkipGram(nn.Module):
    def __init__(self, n, dim):
        super().__init__()
        self.input=nn.Embedding(n,dim,sparse=True)
        self.output=nn.Embedding(n,dim,sparse=True)
        nn.init.normal_(self.input.weight,std=.05)
        nn.init.normal_(self.output.weight,std=.05)

    def forward(self, a, b, neg, perm):
        anchor=self.input(a)
        pos=(anchor*self.output(b)).sum(1)
        # Shared chunks of independent noise avoid materializing a large [B,K,D] tensor.
        x=anchor[perm].reshape(len(neg),-1,anchor.shape[1])
        nuisance=x@self.output(neg).transpose(1,2)
        valid = a != b
        positive = (F.softplus(-pos) * valid).sum() / valid.sum().clamp_min(1)
        return positive + nuisance.shape[2]*F.softplus(nuisance).mean()


def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    if torch.cuda.mem_get_info()[0]<12*1024**3:
        raise RuntimeError("Insufficient GPU memory")
    vocab,vec,starts,ends,end,donors=corpus(args.root,args.basis)
    frequency=np.bincount(vec,minlength=len(vocab)).astype(np.float64)
    weight=frequency**.75
    cdf=torch.as_tensor(np.cumsum(weight/weight.sum()),dtype=torch.float64,device="cuda")
    cdf[-1]=1.
    data=torch.as_tensor(vec,device="cuda")
    start,endpos,enddraw=[torch.as_tensor(x,device="cuda") for x in (starts,ends,end)]
    prior_draw=torch.cat((torch.zeros(1,dtype=torch.int32,device="cuda"),enddraw[:-1]))
    n=args.batch; groups=max(1,n//64)
    if n%groups:
        raise ValueError("Batch must divide into noise groups")
    meta=dict(donors=donors,training_interactions=len(vec),vocabulary=len(vocab),dimension=args.dim,
              target_pairs=args.pairs,batch=n,noise_per_positive=args.noise,arms={})
    for arm in ARMS:
        torch.manual_seed(58217)
        model=SkipGram(len(vocab),args.dim).cuda()
        opt=torch.optim.SparseAdam(model.parameters(),lr=.018,betas=(.9,.995))
        start_time=monotonic()
        loss_hist=[]; total=torch.zeros((),device="cuda"); count=0
        steps=(args.pairs+n-1)//n
        for step in range(steps):
            draw=torch.randint(int(end[-1]),(n,),device="cuda",dtype=torch.int32)
            row=torch.searchsorted(enddraw,draw,right=True)
            at=start[row]+draw-prior_draw[row]
            cap=endpos[row]
            a=data[at.long()].long()
            # Generate both samples in every arm so successive draws remain matched.
            u=torch.rand(n,device="cuda")
            uniform=start[row]+(u*(cap-start[row]-1)).long()
            uniform+=uniform>=at
            near=at+1+(torch.rand(n,device="cuda")*torch.minimum(cap-at-1,torch.tensor(12,device="cuda"))).long()
            pos=data[(near if arm=="forward_window" else uniform).long()].long()
            swap=torch.randperm(n,device="cuda")
            if arm=="shuffled":
                pos=pos[swap]
            neg=torch.searchsorted(cdf,torch.rand((groups,args.noise),device="cuda",dtype=torch.float64))
            perm=torch.randperm(n,device="cuda")
            opt.zero_grad(set_to_none=True)
            loss=model(a,pos,neg,perm)
            loss.backward()
            opt.step()
            total+=loss.detach();count+=1
            if (step+1)%250==0 or step+1==steps:
                loss_hist.append(float(total/count))
                print(arm,step+1,steps,round(loss_hist[-1],5),round(monotonic()-start_time,1),flush=True)
                total.zero_(); count=0
        if not np.isfinite(loss_hist).all():
            raise FloatingPointError("Nonfinite skip-gram loss")
        np.savez(args.out/(arm+".npz"),vocab=vocab,input=model.input.weight.detach().half().cpu().numpy(),
                 output=model.output.weight.detach().half().cpu().numpy(),frequency=frequency.astype(np.int32))
        meta["arms"][arm]=dict(loss_history=loss_hist,elapsed_seconds=monotonic()-start_time)
        (args.out/"training.json").write_text(json.dumps(meta,indent=2))
        del model,opt,loss
        torch.cuda.empty_cache()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--basis",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--pairs",type=int,default=16_000_000)
    p.add_argument("--dim",type=int,default=96)
    p.add_argument("--batch",type=int,default=8192)
    p.add_argument("--noise",type=int,default=12)
    run(p.parse_args())
