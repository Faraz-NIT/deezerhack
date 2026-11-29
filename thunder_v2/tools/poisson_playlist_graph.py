"""Fit nonnegative Poisson playlist factors using all implicit catalog rates."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import torch

from entity_collaboration_ranker import FIT, VAL, Catalog, Panel
from spectral_playlist_graph import CATALOG, interactions


SOURCES=("poisson_rate","poisson_lift","permuted_lift","popularity","spectral")
PANELS={"development_60000_65000":FIT,"validation":VAL,"reserve_65000_70000":np.arange(65_000,70_000),
        "development_70000_80000":np.arange(70_000,80_000),"test":np.arange(7_000)}
TOP=256
POSTERIOR_ITERS=20
PRIOR_MASS=.35
PRIOR_RATE=.10


def initialize(csr,degree,rank,device):
    rng=torch.Generator(device=device).manual_seed(63041)
    playlist=torch.as_tensor(np.diff(csr.indptr),device=device,dtype=torch.float32)
    tracks=torch.as_tensor(np.square(degree),device=device)
    def draw(n):
        u=torch.rand((n,rank),device=device,generator=rng,dtype=torch.float32)
        return (-u.clamp_min(1e-6).log()).square()+.005
    users=draw(len(playlist))
    users=users/users.sum(axis=1,keepdim=True)*playlist[:,None]
    items=draw(len(tracks))*tracks[:,None]
    items/=items.sum(axis=0,keepdim=True)
    return users,items


def accumulate(users,items,row,col,batch,update_users,want_log=False):
    source,target=(items,users) if update_users else (users,items)
    src,dest=(col,row) if update_users else (row,col)
    numerator=torch.zeros_like(target)
    logs=torch.zeros((),dtype=torch.float64,device=users.device)
    for start in range(0,len(row),batch):
        region=slice(start,start+batch)
        a=source[src[region]]
        b=target[dest[region]]
        intensity=(a*b).sum(dim=1).clamp_min(1e-12)
        if want_log:
            logs+=intensity.log().sum(dtype=torch.float64)
        numerator.index_add_(0,dest[region],a/intensity[:,None])
    return numerator,logs


@torch.inference_mode()
def fit(csr,degree,rank,epochs,batch,device):
    start=monotonic()
    users,items=initialize(csr,degree,rank,device)
    repeats=torch.as_tensor(np.diff(csr.indptr),device=device,dtype=torch.int64)
    row=torch.repeat_interleave(torch.arange(csr.shape[0],device=device),repeats,output_size=csr.nnz)
    col=torch.as_tensor(csr.indices,device=device,dtype=torch.int64)
    trace=[]
    for epoch in range(epochs):
        expected=float(users.sum(dim=0,dtype=torch.float64)@items.sum(dim=0,dtype=torch.float64))
        num,observed=accumulate(users,items,row,col,batch,update_users=True,want_log=True)
        negative=(expected-float(observed))/len(row)
        trace.append({"epoch":epoch,"negative_log_likelihood_per_observed_edge":negative,"all_pairs_rate":expected})
        users.mul_(num/items.sum(dim=0).clamp_min(1e-12))
        del num
        num,_=accumulate(users,items,row,col,batch,update_users=False)
        items.mul_(num/users.sum(dim=0).clamp_min(1e-12))
        del num
        item_mass=items.sum(dim=0).clamp_min(1e-12)
        items.div_(item_mass)
        users.mul_(item_mass)
        print(f"Poisson epoch {epoch+1}/{epochs}, starting loss/edge {negative:.6f}, {monotonic()-start:.1f}s",flush=True)
    expected=float(users.sum(dim=0,dtype=torch.float64)@items.sum(dim=0,dtype=torch.float64))
    _,observed=accumulate(users,items,row,col,batch,update_users=True,want_log=True)
    trace.append({"epoch":epochs,"negative_log_likelihood_per_observed_edge":(expected-float(observed))/len(row),
                  "all_pairs_rate":expected})
    criterion=np.array([item["negative_log_likelihood_per_observed_edge"] for item in trace])
    if (not np.isfinite(criterion).all() or np.any(np.diff(criterion)>1e-5) or criterion[-1]>=criterion[0]
            or (items<0).any() or not torch.isfinite(items).all()):
        raise ValueError("The exact whole-catalog Poisson objective did not improve monotonically.")
    baseline=users.sum(dim=0)
    prior=baseline/baseline.sum()
    return items,prior,trace


def random_controls(items,degree):
    groups=np.floor(6*np.log2(degree)).astype(np.int32)
    rng=np.random.default_rng(63067)
    perm=np.arange(len(degree),dtype=np.int32)
    for level in np.unique(groups):
        same=np.flatnonzero(groups==level)
        perm[same]=rng.permutation(same)
    if not np.array_equal(groups,groups[perm]) or np.unique(perm).size!=len(degree):
        raise ValueError("The shuffled factor control changed graph support or degree bins.")
    alt=items[torch.as_tensor(perm,device=items.device,dtype=torch.int64)]
    return alt/alt.sum(dim=1,keepdim=True).clamp_min(1e-12)*items.sum(dim=1,keepdim=True),perm


def padded(seeds,mapping,device):
    known=[np.unique(mapping[s][mapping[s]>=0]) for s in seeds]
    widths=[len(x) for x in known]
    result=np.full((len(seeds),max(widths,default=0)), -1,dtype=np.int64)
    for i,group in enumerate(known):
        result[i,:len(group)]=group
    return torch.as_tensor(result,device=device),np.asarray(widths,dtype=np.int32)


@torch.inference_mode()
def posterior(latent,prior,positions):
    known=positions>=0
    visible=latent[positions.clamp_min(0)]*known[:,:,None]
    counts=known.sum(dim=1,keepdim=True)
    states=prior[None,:]*counts.clamp_min(1)
    numerator_prior=PRIOR_MASS*prior
    total=latent.sum(dim=0)+PRIOR_RATE
    for _ in range(POSTERIOR_ITERS):
        rate=(visible*states[:,None,:]).sum(dim=2).clamp_min(1e-12)
        ratio=(visible/rate[:,:,None]).sum(dim=1)
        states=(states*ratio+numerator_prior)/total
    states=states*(counts>0)
    return states@latent.T


@torch.inference_mode()
def render(panel,items,shuffled,prior,spectral,vocabulary,mapping,sqrt_degree,batch):
    device=items.device
    d=torch.as_tensor(sqrt_degree,device=device)
    frequency=d.square()
    frequency=frequency/frequency.sum()
    temper=torch.sqrt(frequency).clamp_min(1e-8)
    shape=(len(SOURCES),len(panel.frozen),TOP)
    out=np.full(shape,-1,dtype=np.int32)
    scores=np.zeros(shape,dtype=np.float32)
    estimate=np.zeros((len(SOURCES),*panel.frozen.shape),dtype=np.float32)
    observed=np.zeros(len(panel.frozen),dtype=np.int32)
    log=np.zeros((3,len(panel.frozen),2),dtype=np.float64)
    for lo in range(0,len(panel.frozen),batch):
        hi=min(lo+batch,len(panel.frozen))
        seeds,lengths=padded(panel.seeds[lo:hi],mapping,device)
        observed[lo:hi]=lengths
        good=seeds>=0
        solid=torch.as_tensor(lengths>0,device=device)
        rate=posterior(items,prior,seeds)
        perm=posterior(shuffled,prior,seeds)
        q=(spectral[seeds.clamp_min(0)]/d[seeds.clamp_min(0),None]*good[:,:,None]).sum(dim=1)
        graph=(q@spectral.T)*d
        pop=solid[:,None]*frequency[None,:]
        if hasattr(panel,"hidden"):
            true,count=padded(panel.hidden[lo:hi],mapping,device)
            valid=(true>=0)&solid[:,None]
            for j,material in enumerate((rate,perm,pop)):
                probability=material/material.sum(dim=1,keepdim=True).clamp_min(1e-12)
                actual=probability.gather(1,true.clamp_min(0)).clamp_min(1e-12)
                log[j,lo:hi,0]=(-(actual.log()*valid).sum(dim=1)).cpu().numpy()
                log[j,lo:hi,1]=np.where(lengths>0,count,0)
        current=panel.frozen[lo:hi]
        map_to=mapping[current.clip(min=0)]
        columns=torch.as_tensor(map_to.clip(min=0),device=device,dtype=torch.int64)
        allowed=(map_to>=0)&(current>=0)
        options=(rate,rate/temper,perm/temper,pop,graph)
        day=torch.arange(hi-lo,device=device)[:,None].expand_as(seeds)
        for i,material in enumerate(options):
            values=material.gather(1,columns).cpu().numpy()
            estimate[i,lo:hi]=np.where(allowed,values,0.)
            material[day[good],seeds[good]]=-torch.inf
            weights,idx=torch.topk(material,TOP,dim=1)
            values=weights.cpu().numpy()
            keep=np.isfinite(values)&(values>0)
            out[i,lo:hi]=np.where(keep,vocabulary[idx.cpu().numpy()],-1)
            scores[i,lo:hi]=np.where(keep,values,0.)
    return out,scores,estimate,observed,log


def run(args):
    start=monotonic()
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    device=torch.device("cuda")
    memory=8 if args.weights else 55
    if torch.cuda.mem_get_info(device)[0]<memory*1024**3:
        raise RuntimeError(f"The shared A100 needs at least {memory} GiB free before Poisson graph processing.")
    torch.cuda.reset_peak_memory_stats(device)
    catalog=Catalog(args.root)
    if len(catalog.keep)-int(catalog.keep.sum())!=110_000:
        raise ValueError("The original held-out donor aliases were not all excluded.")
    limit=pq.ParquetFile(args.root/"proc/track_text.parquet").metadata.num_rows
    csr,vocabulary,mapping,degree,audit=interactions(catalog,limit,CATALOG)
    with np.load(args.spectral,allow_pickle=False) as frozen:
        if not np.array_equal(vocabulary,frozen["track_ids"]) or not np.array_equal(degree,frozen["sqrt_degree"]):
            raise ValueError("Expected graph normalization and track vocabulary identical to the trained spectral control.")
        graph=torch.as_tensor(frozen["basis"],device=device)
    args.output.mkdir(parents=True,exist_ok=True)
    if args.weights:
        with np.load(args.weights,allow_pickle=False) as archive:
            if not np.array_equal(archive["track_ids"],vocabulary) or not np.array_equal(archive["sqrt_degree"],degree):
                raise ValueError("Pretrained Poisson factors use another admitted vocabulary.")
            item,prior=torch.as_tensor(archive["items"],device=device),torch.as_tensor(archive["prior"],device=device)
            trace=json.loads(str(archive["trace_json"]))
    else:
        print(f"Training on {csr.nnz:,} binary projected memberships; {audit}",flush=True)
        item,prior,trace=fit(csr,degree,args.rank,args.epochs,args.edge_batch,device)
        np.savez(args.output/"poisson_factors.npz",items=item.cpu().numpy(),prior=prior.cpu().numpy(),track_ids=vocabulary,
                 sqrt_degree=degree,trace_json=np.asarray(json.dumps(trace)))
        print(f"Poisson weights frozen after {monotonic()-start:.1f}s",flush=True)
    del csr
    alternate,perm=random_controls(item,degree)
    report={"graph":audit,"holdout_aliases_excluded":110000,"training_trace":trace,"rank":int(item.shape[1]),
            "posterior_iterations":POSTERIOR_ITERS,"gamma_shape_pseudocount":PRIOR_MASS,"gamma_rate":PRIOR_RATE,
            "permuted_factor_tracks":int(np.count_nonzero(perm!=np.arange(len(perm)))),"gpu_peak_bytes":torch.cuda.max_memory_allocated(device)}
    for stem in args.panels:
        name=f"{stem}.npz"
        source=args.reserve if stem=="reserve_65000_70000" and args.reserve else args.heads/name
        panel=Panel(source,PANELS[stem],labelled=stem!="test")
        if np.any(panel.frozen>=limit):
            raise ValueError("The native parent contains an ineligible recording.")
        ids,scores,features,support,loss=render(panel,item,alternate,prior,graph,vocabulary,mapping,degree,args.batch)
        if not np.isfinite(features).all() or np.any(ids>=limit):
            raise ValueError("One or more model sources emitted invalid catalog candidates or residual scores.")
        expected=args.output/name
        stage=expected.with_suffix(".part.npz")
        np.savez_compressed(stage,rows=panel.raw["rows"],heads=panel.frozen,ids=ids,log_prob=loss,votes=scores,projection=features,support=support,
                            sources=np.asarray(SOURCES))
        stage.replace(expected)
        print(f"Rendered {name} in {monotonic()-start:.1f}s",flush=True)
    report.update({"seconds":monotonic()-start,"gpu_peak_bytes":torch.cuda.max_memory_allocated(device)})
    if report["gpu_peak_bytes"]>12*1024**3:
        raise ValueError("The Poisson run exceeded its 12 GiB allocation ceiling.")
    (args.output/"recipe.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.home()/"dz")
    for name in ("heads","reserve","spectral","output","weights"):
        parser.add_argument("--"+name,type=Path,required=name in ("heads","spectral","output"))
    parser.add_argument("--panels",choices=tuple(PANELS),nargs="+",default=("development_60000_65000","validation","reserve_65000_70000"))
    parser.add_argument("--rank",type=int,choices=(48,64,96),default=64)
    parser.add_argument("--epochs",type=int,choices=(6,10,12,16),default=12)
    parser.add_argument("--edge-batch",type=int,default=262144)
    parser.add_argument("--batch",type=int,default=64)
    parser.add_argument("--threads",type=int,choices=(1,2),default=2)
    run(parser.parse_args())


if __name__=="__main__":
    main()
