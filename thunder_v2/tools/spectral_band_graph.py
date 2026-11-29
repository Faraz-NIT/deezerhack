"""Extend a frozen graph basis and learn continuation weights across spectral bands."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
import torch

from entity_collaboration_ranker import DEV, FIT, VAL, Catalog, Panel
from spectral_playlist_graph import CATALOG, RANK, TOP, interactions, sparse_csr, spectral_basis


SOURCES = ("pinned_192", "extended_384", "new_band", "wide_192", "learned_bands")
BANDS = ((0,64),(64,192),(192,384))
WIDE = 524_288


def complement(candidate, locked):
    for _ in range(2):
        candidate = candidate-locked@(locked.T@candidate)
    return torch.linalg.qr(candidate,mode="reduced")[0]


@torch.inference_mode()
def extend(matrix, transpose, locked, rank, power=4):
    gen = torch.Generator(device=locked.device).manual_seed(9251)
    q = torch.randn(locked.shape[0],min(locked.shape[0]-locked.shape[1],rank+24),dtype=torch.float32,
                    device=locked.device,generator=gen)
    q = complement(q,locked)
    for _ in range(power):
        q = complement(torch.sparse.mm(transpose,torch.sparse.mm(matrix,q)),locked)
    projected = torch.sparse.mm(matrix,q)
    value,vector = torch.linalg.eigh(projected.T@projected)
    added = (q@vector[:,-rank:]).flip(1).contiguous()
    overlap = float((locked.T@added).abs().max())
    if not np.isfinite(overlap) or overlap>1e-3 or not torch.isfinite(added).all():
        raise ValueError("The additional spectral directions are not orthogonal to the archived parent basis.")
    return added,value[-rank:].flip(0).clamp_min(0).sqrt(),overlap


class Projector:
    def __init__(self,vocabulary,mapping,sqrt_degree,basis):
        self.vocabulary,self.mapping,self.basis = vocabulary,mapping,basis
        self.degree = torch.as_tensor(sqrt_degree,device=basis.device)

    def prepare(self,seeds):
        placed=[np.unique(self.mapping[x][self.mapping[x]>=0]) for x in seeds]
        seed_ids=torch.as_tensor(np.concatenate(placed),device=self.basis.device,dtype=torch.int64)
        rows=torch.as_tensor(np.repeat(np.arange(len(placed)),[len(x) for x in placed]),device=self.basis.device)
        q=torch.zeros((len(placed),self.basis.shape[1]),device=self.basis.device,dtype=torch.float32)
        if len(seed_ids):
            q.index_add_(0,rows,self.basis[seed_ids]/self.degree[seed_ids,None])
        return q,rows,seed_ids,np.asarray([len(x) for x in placed],dtype=np.int32)

    def head(self,query,raw):
        loc=self.mapping[raw.clip(min=0)]
        gate=(raw>=0)&(loc>=0)
        ids=torch.as_tensor(loc.clip(min=0),device=query.device,dtype=torch.int64)
        result=[]
        for lo,hi in BANDS:
            score=(query[:,None,lo:hi]*self.basis[ids,lo:hi]).sum(dim=2)*self.degree[ids]
            current=score.cpu().numpy()
            current[~gate]=0.
            result.append(current)
        return np.stack(result)

    def full_bands(self,query):
        return [(query[:,lo:hi]@self.basis[:,lo:hi].T)*self.degree for lo,hi in BANDS]

    def full(self,query):
        return (query@self.basis.T)*self.degree


def fit_weights(panel,material):
    rng=np.random.default_rng(22881)
    pairs=[]
    weights=[]
    for i,truth in enumerate(panel.hidden):
        ids,score=panel.head(i)
        mask=np.isin(ids,truth)
        pos=np.flatnonzero(mask)
        neg=np.flatnonzero(~mask)
        if not len(pos) or not len(neg):
            continue
        span=max(float(score[0]-score[49]),1e-8)
        normalized=material[:,i,:len(ids)]
        normalized=normalized/np.maximum(np.abs(normalized).max(axis=1,keepdims=True),1e-8)
        predictors=np.column_stack(((score-score[0])/span,normalized.T))
        p=rng.choice(pos,min(len(pos),16),replace=False)
        near=neg[neg<65]
        random=rng.choice(neg,min(len(neg),8),replace=False)
        cutoff=rng.choice(near,min(len(near),8),replace=False) if len(near) else np.empty(0,dtype=np.int64)
        n=np.unique(np.r_[random,cutoff])
        diff=(predictors[p,None]-predictors[n][None,:]).reshape(-1,4)
        pairs.append(diff)
        weights.append(np.full(len(diff),1./len(diff)))
    positives,weight=np.concatenate(pairs),np.concatenate(weights)
    frame=np.concatenate((positives,-positives))
    truth=np.r_[np.ones(len(positives)),np.zeros(len(positives))]
    model=LogisticRegression(C=10.,fit_intercept=False,max_iter=150).fit(frame,truth,sample_weight=np.tile(weight,2))
    coeff=model.coef_[0,1:]
    return (coeff/max(float(np.abs(coeff).sum()),1e-9)).astype(np.float32),{"matched_pairs":len(positives),
                 "used_queries":len(pairs),"parent_coefficient":float(model.coef_[0,0]),"raw_band_coefficients":coeff.tolist()}


def render(narrow,wide,panel,beta,batch):
    size=len(panel.frozen)
    fields=np.zeros((len(SOURCES),*panel.frozen.shape),dtype=np.float32)
    ids=np.full((len(SOURCES),size,TOP),-1,dtype=np.int32)
    values=np.zeros(ids.shape,dtype=np.float32)
    shared_ids=np.full((size,TOP),-1,dtype=np.int32)
    counts=np.zeros((size,2),dtype=np.int32)
    inside=np.isin(wide.vocabulary,narrow.vocabulary)
    common=torch.as_tensor(inside,device=wide.basis.device)
    for start in range(0,size,batch):
        stop=min(start+batch,size)
        shown=panel.seeds[start:stop]
        head=panel.frozen[start:stop]
        query,rows,seeds,counts[start:stop,0]=narrow.prepare(shown)
        other,more_rows,more_seeds,counts[start:stop,1]=wide.prepare(shown)
        bands=narrow.full_bands(query)
        graph=narrow.head(query,head)
        extent=np.max(np.abs(graph),axis=2)
        multiplier=beta[:,None]/np.where(extent>1e-8,extent,1.)
        weights=torch.as_tensor(multiplier,device=query.device)
        pinned=bands[0]+bands[1]
        ordinary=pinned+bands[2]
        learned=sum(weights[i,:,None]*b for i,b in enumerate(bands))
        applied=(pinned,ordinary,bands[2],wide.full(other),learned)
        for arm,score in enumerate(applied):
            projector=wide if arm==3 else narrow
            mapped=projector.mapping[head.clip(min=0)]
            tensor=torch.as_tensor(mapped.clip(min=0),device=query.device,dtype=torch.int64)
            fields[arm,start:stop]=score.gather(1,tensor).cpu().numpy()
            fields[arm,start:stop][(head<0)|(mapped<0)]=0
            if arm==3:
                score[more_rows,more_seeds]=-torch.inf
            else:
                score[rows,seeds]=-torch.inf
            mass,ix=torch.topk(score,TOP,dim=1)
            mass=mass.cpu().numpy()
            ids[arm,start:stop]=np.where(np.isfinite(mass)&(mass>0),projector.vocabulary[ix.cpu().numpy()],-1)
            values[arm,start:stop]=np.where(np.isfinite(mass)&(mass>0),mass,0.)
            if arm==3:
                permitted=score.masked_fill(~common,-torch.inf)
                on_mass,on_ix=torch.topk(permitted,TOP,dim=1)
                shared_ids[start:stop]=np.where(on_mass.cpu().numpy()>0,projector.vocabulary[on_ix.cpu().numpy()],-1)
    return ids,values,fields,counts,shared_ids


def run(args):
    start=monotonic()
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    device=torch.device("cuda")
    if torch.cuda.mem_get_info(device)[0]<55*1024**3:
        raise RuntimeError("Shared spectral training requires 55 GiB free on the A100.")
    catalog=Catalog(args.root)
    limit=pq.ParquetFile(args.root/"proc/track_text.parquet").metadata.num_rows
    csr,vocab,mapping,degree,narrow_info=interactions(catalog,limit,CATALOG)
    with np.load(args.basis,allow_pickle=False) as parent:
        if not np.array_equal(vocab,parent["track_ids"]) or not np.array_equal(degree,parent["sqrt_degree"]):
            raise ValueError("The exact parent basis belongs to a different degree-normalized vocabulary.")
        pinned=torch.as_tensor(parent["basis"],device=device)
        pinned_values=parent["singular"]
    a,at=sparse_csr(csr,device),sparse_csr(csr.T.tocsr(),device)
    complement_basis,added_values,overlap=extend(a,at,pinned,RANK)
    narrow=Projector(vocab,mapping,degree,torch.cat((pinned,complement_basis),dim=1))
    del csr,a,at,pinned,complement_basis
    print(f"Extended the signed frozen narrow projector in {monotonic()-start:.1f}s, overlap={overlap:.2g}",flush=True)
    csr,vocab,mapping,degree,wide_info=interactions(catalog,limit,WIDE)
    a,at=sparse_csr(csr,device),sparse_csr(csr.T.tocsr(),device)
    v,sigma=spectral_basis(a,at,RANK,4)
    wide=Projector(vocab,mapping,degree,v)
    del csr,a,at,v
    print(f"Fitted same-rank expanded vocabulary in {monotonic()-start:.1f}s",flush=True)
    fitter=Panel(args.heads/"development_60000_65000.npz",FIT)
    fitted=[]
    for lo in range(0,len(FIT),args.batch):
        hi=min(lo+args.batch,len(FIT))
        query,*_=narrow.prepare(fitter.seeds[lo:hi])
        fitted.append(narrow.head(query,fitter.frozen[lo:hi]))
    beta,audit=fit_weights(fitter,np.concatenate(fitted,axis=1))
    args.output.mkdir(parents=True,exist_ok=True)
    report={"train_only_narrow":narrow_info,"train_only_wide":wide_info,"band_weights":beta.tolist(),"weights_fit":audit,
            "fit_rows":[60_000,65_000],"locked_max_overlap":overlap,"spectral_bands":BANDS,
            "pinned_singular":pinned_values.tolist(),"extension_singular":added_values.cpu().tolist(),"wide_singular":sigma.cpu().tolist()}
    (args.output/"recipe.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    if args.save_basis:
        np.savez(args.output/"extended.npz",vocabulary=narrow.vocabulary,basis=narrow.basis.cpu().numpy(),degree=narrow.degree.cpu().numpy())
        np.savez(args.output/"wide.npz",vocabulary=wide.vocabulary,basis=wide.basis.cpu().numpy(),degree=wide.degree.cpu().numpy())
    for name,rows in (("development_70000_80000",DEV),("validation",VAL)):
        panel=Panel(args.heads/f"{name}.npz",rows)
        # Freeze the result catalog before either control or learned rank gathers inputs.
        if np.any(panel.frozen>=limit):
            raise ValueError("The spectral continuation parent contains an item outside metadata.")
        candidates,scores,projection,support,shared_control=render(narrow,wide,panel,beta,args.batch)
        if np.any(candidates>=limit) or not np.isfinite(projection).all():
            raise ValueError("The nested spectral output is invalid for the frozen catalog.")
        pending=args.output/f"{name}.part.npz"
        np.savez_compressed(pending,rows=rows,heads=panel.frozen,ids=candidates,votes=scores,projection=projection,support=support,
                            source_names=np.asarray(SOURCES),wide_restricted_262k=shared_control)
        pending.replace(args.output/f"{name}.npz")
        print(f"Rendered {name} for all matched filters in {monotonic()-start:.1f}s",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.home()/"dz")
    parser.add_argument("--heads",type=Path,required=True)
    parser.add_argument("--basis",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--threads",type=int,choices=(1,2),default=2)
    parser.add_argument("--batch",type=int,choices=(48,64,96),default=64)
    parser.add_argument("--save-basis",action="store_true")
    run(parser.parse_args())


if __name__=="__main__":
    main()
