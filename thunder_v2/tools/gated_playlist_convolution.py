"""Isolate incremental sequence order with a compact, causal GLU over frozen track factors."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from adapt_neural_retrieval import retrieve
from evaluate_privileged_rank_distillation import panel_at
from fresh_mask_transformer import DIMENSION, Gallery, PANELS, POSITIVES, SEED, WIDTH, replay_inputs
from privileged_rank_distillation import guarded_device, row_digest
from tail_ceiling import load


PAPER = "https://ssanner.github.io/papers/recsys18_challenge.pdf"
ACTIVE = (2,3,4)
ARMS = ("causal_glu", "permuted_glu", "mean_last")
METHODS = ("native", *ARMS)
PREFIX = 10


def permute_prefix(seed, variant):
    rng=np.random.default_rng(SEED+1600+variant)
    order=np.argsort(np.where(seed>=0,rng.random(seed.shape),2.),axis=1,kind="stable")
    return np.take_along_axis(seed,order,axis=1)


class GluBlock(nn.Module):
    def __init__(self,width,kernel,dilation):
        super().__init__()
        self.pad=dilation*(kernel-1)
        self.norm=nn.LayerNorm(width)
        self.conv=nn.Conv1d(width,2*width,kernel,dilation=dilation)

    def forward(self,previous,visible):
        z=self.norm(previous).transpose(1,2)
        value=F.glu(self.conv(F.pad(z,(self.pad,0))),dim=1).transpose(1,2)
        return (previous+F.dropout(value,.10,training=self.training))*visible[:,:,None]


class PlaylistConv(nn.Module):
    def __init__(self,pooled=False):
        super().__init__()
        width=160
        self.pooled=pooled
        self.input=nn.Linear(DIMENSION,width)
        self.layers=nn.ModuleList(GluBlock(width,1 if pooled else 3,rate) for rate in (1,2))
        self.native=nn.Linear(DIMENSION,width,bias=False)
        self.scene=nn.Embedding(6,width)
        self.output=nn.Sequential(nn.LayerNorm(3*width),nn.Linear(3*width,256),nn.SiLU(),nn.Linear(256,DIMENSION))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self,query,songs,visible,scene):
        state=self.input(F.normalize(songs.float(),dim=2)*12)*visible[:,:,None]
        for layer in self.layers:
            state=layer(state,visible)
        count=visible.sum(1,keepdim=True).clamp_min(1)
        mean=state.sum(1)/count
        if self.pooled:
            at=torch.arange(state.shape[1],device=state.device)[None].masked_fill(~visible,0).amax(1)
            other=state[torch.arange(len(state),device=state.device),at]
        else:
            peak=state.masked_fill(~visible[:,:,None],-torch.inf).topk(3,dim=1).values
            other=peak.masked_fill(~peak.isfinite(),0.).sum(1)/count.clamp_max(3)
        cond=self.native(F.layer_norm(query.float(),(DIMENSION,)))+self.scene(scene)
        r=self.output(torch.cat((mean,other,cond),1)).float().tanh()
        return r*(.35*query.float().norm(dim=1,keepdim=True)/DIMENSION**.5)


def delta(model,gallery,q,seeds,scene):
    visible=(seeds>=0)&(seeds<gallery.size)
    factors=gallery.items[torch.where(visible,seeds,0)]
    with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
        return model(q,factors,visible,scene)*visible.any(1,keepdim=True)


def pack_views(args,gallery):
    info=json.loads((args.scratch/"preparation.json").read_text(encoding="utf-8"))
    views=[]
    for i in range(2):
        with np.load(args.scratch/f"view{i}.npz",allow_pickle=False) as a:
            if row_digest(a["donors"])!=info["donor_ids_sha256"] or int(info["metadata_rows"])!=gallery.size:
                raise ValueError("Pre-mined legal raw donor views do not align with the frozen catalog.")
            scenes=a["scene"]
            keep=np.isin(scenes,ACTIVE)
            seed=a["seed"][keep,:PREFIX].copy()
            scene=scenes[keep].astype(np.int64)
            q=a["query"][keep]
            pool=a["candidates"][keep]
        shuffle=permute_prefix(seed,i)
        if not np.array_equal(np.sort(seed,axis=1),np.sort(shuffle,axis=1)):
            raise ValueError("Permutation changed the observed track set.")
        views.append(tuple(torch.as_tensor(x,device=gallery.device) for x in (q,seed,shuffle,scene,pool)))
    return info,views


def training(args,gallery):
    args.output.mkdir(parents=True,exist_ok=False)
    info,views=pack_views(args,gallery)
    began=monotonic()
    info.update({"paper":PAPER,"active_scenarios":ACTIVE,"metrics":{},"order_control":"Only the sequence branch is permuted. Both arms retain the same order-aware native B+C query."})
    for arm in ARMS:
        torch.manual_seed(SEED)
        model=PlaylistConv(pooled=arm=="mean_last").to(gallery.device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.025)
        epochs=[]
        for epoch,(native,seeds,shuffle,scene,pool) in enumerate(views):
            order=torch.randperm(len(native),device=gallery.device,generator=torch.Generator(device=gallery.device).manual_seed(SEED+epoch))
            observed=shuffle if arm=="permuted_glu" else seeds
            avg=torch.zeros((),device=gallery.device)
            steps=0
            for selected in order.split(args.batch):
                q=native[selected].float()
                ids=pool[selected]
                tracks=ids.clamp_min(0)
                r=delta(model,gallery,q,observed[selected],scene[selected])
                raw=(gallery.items[tracks]@(q+r).half()[:,:,None]).squeeze(2).float()+gallery.bias[tracks]
                log_p=(raw/1.4).masked_fill(ids<0,-1e4).log_softmax(1)
                positive=ids[:,:POSITIVES]>=0
                relative=r.norm(dim=1)/q.norm(dim=1).clamp_min(.1)
                loss=-(log_p[:,:POSITIVES]*positive).sum(1).div(positive.sum(1)).mean()+.15*relative.square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step()
                avg+=loss.detach()
                steps+=1
            value=float(avg/steps)
            if not np.isfinite(value):
                raise ValueError(f"Nonfinite matched GLU training objective in {arm}.")
            epochs.append({"steps":steps,"examples":len(native),"objective":value})
            print(f"{arm} epoch {epoch+1}: {value:.6f} | {len(native):,} views | {monotonic()-began:.1f}s",flush=True)
        info["metrics"][arm]=epochs
        torch.save({"state":{k:v.cpu() for k,v in model.state_dict().items()},"arm":arm},args.output/f"{arm}.pt")
    info["seconds_fit"]=monotonic()-began
    (args.output/"training.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")


@torch.inference_mode()
def render_panel(args,gallery,models,rows,scene,seeds,native,variant,path):
    active=np.flatnonzero(np.isin(scene,ACTIVE))
    q=torch.as_tensor(native,device=gallery.device)
    exact=retrieve(q,gallery.items,gallery.bias,seeds,WIDTH,args.search_batch)
    result={"rows":rows,"eligible_catalog":np.array(gallery.size),"native_ids":exact[0],"native_scores":exact[1]}
    ordered=seeds[active,:PREFIX].copy()
    permuted=permute_prefix(ordered,variant)
    mode=torch.as_tensor(scene[active],device=gallery.device,dtype=torch.long)
    for name in ARMS:
        bank=torch.as_tensor(permuted if name=="permuted_glu" else ordered,device=gallery.device)
        residual=[]
        for lo in range(0,len(active),args.batch):
            cut=slice(lo,lo+args.batch)
            slate=q[active[cut]]
            residual.append(slate+.5*delta(models[name],gallery,slate,bank[cut],mode[cut]))
        ids,scores=retrieve(torch.cat(residual),gallery.items,gallery.bias,seeds[active],WIDTH,args.search_batch)
        if (ids.min()<0 or ids.max()>=gallery.size or not np.isfinite(scores).all()
                or np.any((ids[:,:,None]==seeds[active,None,:]).any(2))):
            raise ValueError("Convolution proposed an invalid or already observed official track.")
        for field,new,prior in zip(("ids","scores"),(ids,scores),exact,strict=True):
            result[f"{name}_{field}"]=prior.copy()
            result[f"{name}_{field}"][active]=new
    np.savez_compressed(path,**result)
    print(f"Rendered {len(active):,} active prefix queries in {path.name}",flush=True)


def render(args,gallery):
    models={}
    for arm in ARMS:
        checkpoint=torch.load(args.output/f"{arm}.pt",map_location="cpu",weights_only=True)
        if checkpoint["arm"]!=arm:
            raise ValueError("Unexpected GLU training control in checkpoint.")
        model=PlaylistConv(pooled=arm=="mean_last").to(gallery.device)
        model.load_state_dict(checkpoint["state"])
        models[arm]=model.eval()
    args.proposals.mkdir(parents=True,exist_ok=True)
    if args.test_heads:
        rows=np.arange(7000)
        panel=panel_at(args.test_heads,rows)
        seeds,_=replay_inputs(args.root,rows,test=True)
        native=load(args.root,"nn/out_v2/q_test.npy")
        render_panel(args,gallery,models,rows,panel["scenario"],seeds,native,103,args.proposals/"test.npz")
    else:
        native=load(args.root,"nn/out_v2/q_holdout.npy")
        with load(args.root,"proc/holdout.npz") as a:
            scenes=a["scenario"]
        for i,(name,rows) in enumerate(PANELS.items()):
            seeds,_=replay_inputs(args.root,rows)
            render_panel(args,gallery,models,rows,scenes[rows],seeds,native[rows],100+i,args.proposals/f"{name}.npz")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--stage",choices=("train","render"),required=True)
    p.add_argument("--scratch",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--proposals",type=Path)
    p.add_argument("--test-heads",type=Path)
    p.add_argument("--batch",type=int,default=384)
    p.add_argument("--search-batch",type=int,default=256)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--min-free-gib",type=float,default=55.)
    args=p.parse_args()
    if min(args.batch,args.search_batch)<1 or (args.stage=="train" and args.scratch is None) or (args.stage=="render" and args.proposals is None):
        p.error("Required matched-view or proposal directory missing, or invalid batch size.")
    gallery=Gallery(args.root,guarded_device(args.threads,args.min_free_gib))
    (training if args.stage=="train" else render)(args,gallery)


if __name__=="__main__":
    main()
