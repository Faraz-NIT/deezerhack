"""Factor playlist incidence after deduplicating canonical songs within every donor."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
import torch

from entity_collaboration_ranker import DEV, VAL, Catalog, Panel
from spectral_playlist_graph import CATALOG, RANK, TOP, sparse_csr, spectral_basis
from tail_ceiling import load


SOURCES=("exact_id","canonical_uniform","canonical_frequency","placebo_frequency","family_frequency_only",
         "exact_id_common","canonical_uniform_common")
RETRIEVAL=(0,1,2,3)


def permute_groups(keys,artists,counts,limit):
    selected=np.flatnonzero(artists[:limit]>=0)
    artist=artists[selected]
    bins=np.floor(4*np.log2(np.maximum(counts[selected],1))).astype(np.int16)
    noise=np.random.default_rng(76184).random(len(selected),dtype=np.float32)
    ordinary=np.lexsort((selected,bins,artist))
    scrambled=np.lexsort((noise,bins,artist))
    out=keys.copy()
    out[selected[ordinary]]=keys[selected[scrambled]]
    if not np.array_equal(artist[ordinary],artist[scrambled]) or not np.array_equal(bins[ordinary],bins[scrambled]):
        raise ValueError("The placebo group assignment must preserve artist and popularity strata.")
    return out,int(np.count_nonzero(out!=keys))


def incidence(catalog,key,limit,width):
    allowed=np.flatnonzero(catalog.keep)
    lengths=np.diff(catalog.play_ptr)
    links=np.repeat(catalog.keep.astype(bool),lengths)
    ids=key[catalog.play_idx[links]]
    n=int(key.max())+1
    matrix=sparse.csr_matrix((np.ones(len(ids),dtype=np.float32),ids,np.r_[0,lengths[allowed].cumsum()]),
                             shape=(len(allowed),n))
    raw=matrix.nnz
    matrix.sum_duplicates()
    binary=matrix.nnz
    matrix.data.fill(1.)
    group_degree=np.bincount(matrix.indices,minlength=n)
    legal=np.bincount(key[:limit],minlength=n)>0
    options=np.flatnonzero(legal&(group_degree>0))
    vocabulary=options[np.lexsort((options,-group_degree[options]))[:width]].astype(np.int32)
    if len(vocabulary)!=width:
        raise ValueError("Too few train-supported eligible groups for a matched factorization.")
    matrix=matrix[:,vocabulary].tocsr()
    matrix.sort_indices()
    degree=np.bincount(matrix.indices,minlength=width).astype(np.float32)
    sqrt=np.sqrt(degree)
    row_degree=np.diff(matrix.indptr)
    matrix.data/=sqrt[matrix.indices]
    matrix.data*=np.repeat(1/np.sqrt(np.maximum(row_degree,1).astype(np.float32)),row_degree)
    location=np.full(n,-1,dtype=np.int32)
    location[vocabulary]=np.arange(width,dtype=np.int32)
    audit={"allowed_donors":len(allowed),"all_keys":n,"raw_edges":raw,"deduplicated_edges":binary,
           "retained_edges":int(matrix.nnz),"retained_nonempty_donors":int(np.count_nonzero(row_degree)),
           "width":len(vocabulary),"min_boundary_degree":int(np.min(degree)),"recordings_supported":int((location[key[:limit]]>=0).sum())}
    return matrix,vocabulary,location[key],sqrt,audit


class RecordingProjector:
    def __init__(self,slots,basis,degree,counts,limit):
        self.slots=slots
        self.basis=basis
        self.device=basis.device
        self.degree=torch.as_tensor(degree,device=self.device)
        self.catalog=np.flatnonzero(slots[:limit]>=0).astype(np.int32)
        groups=slots[self.catalog]
        self.family_sizes=np.bincount(groups,minlength=len(basis))
        masses=np.asarray(counts[self.catalog],dtype=np.float64)+2.
        totals=np.bincount(groups,weights=masses,minlength=len(basis))
        self.frequency=torch.as_tensor((masses/totals[groups]).astype(np.float32),device=self.device)
        self.uniform=torch.as_tensor((1/self.family_sizes[groups]).astype(np.float32),device=self.device)
        self.group_positions=torch.as_tensor(groups,device=self.device,dtype=torch.int64)
        self.represented=np.full(len(slots),-1,dtype=np.int32)
        self.represented[self.catalog]=np.arange(len(self.catalog),dtype=np.int32)

    def scores(self,visible):
        derived=[np.unique(self.slots[labels][self.slots[labels]>=0]) for labels in visible]
        count=np.array([len(x) for x in derived])
        loc=torch.as_tensor(np.concatenate(derived),device=self.device,dtype=torch.int64)
        query=torch.zeros((len(visible),self.basis.shape[1]),dtype=torch.float32,device=self.device)
        rows=torch.as_tensor(np.repeat(np.arange(len(visible)),count),device=self.device)
        if len(loc):
            query.index_add_(0,rows,self.basis[loc]/self.degree[loc,None])
        latent=(query@self.basis.T)*self.degree
        return latent[:,self.group_positions],count

    def at_head(self,temp,head):
        loc=self.represented[head.clip(min=0)]
        result=temp.gather(1,torch.as_tensor(loc.clip(min=0),dtype=torch.int64,device=self.device)).cpu().numpy()
        result[(head<0)|(loc<0)]=0.
        return result

    def top(self,temp,seeds,width):
        seeds=[np.unique(self.represented[q][self.represented[q]>=0]) for q in seeds]
        loc=torch.as_tensor(np.concatenate(seeds),device=self.device,dtype=torch.int64)
        rows=torch.as_tensor(np.repeat(np.arange(len(seeds)),[len(s) for s in seeds]),device=self.device)
        temp[rows,loc]=-torch.inf
        mass,index=torch.topk(temp,width,dim=1)
        score=mass.cpu().numpy()
        valid=np.isfinite(score)&(score>0)
        return np.where(valid,self.catalog[index.cpu().numpy()],-1),np.where(valid,score,0.)


def make(args,graph,catalog,limit,key):
    csr,vocab,slots,degree,audit=incidence(catalog,key,limit,CATALOG)
    left,right=sparse_csr(csr,graph),sparse_csr(csr.T.tocsr(),graph)
    v,singular=spectral_basis(left,right,RANK,4)
    if not torch.isfinite(v).all() or not torch.isfinite(singular).all():
        raise ValueError("Invalid canonical song factors.")
    return RecordingProjector(slots,v,degree,catalog.track_count,limit),vocab,singular.cpu().numpy(),audit


@torch.inference_mode()
def render(exact,actual,placebo,panel,batch):
    n=len(panel.frozen)
    projected=np.zeros((len(SOURCES),*panel.frozen.shape),dtype=np.float32)
    tracks=np.full((len(RETRIEVAL),n,TOP),-1,dtype=np.int32)
    votes=np.zeros(tracks.shape,dtype=np.float32)
    support=np.zeros((n,4),dtype=np.int32)
    for begin in range(0,n,batch):
        end=min(begin+batch,n)
        visible=panel.seeds[begin:end]
        frozen=panel.frozen[begin:end]
        common=[v[(exact.slots[v]>=0)&(actual.slots[v]>=0)] for v in visible]
        by_track,kin=exact.scores(visible)
        grouped,groups=actual.scores(visible)
        shuffled,art=placebo.scores(visible)
        same_id,strict=exact.scores(common)
        same_group,_=actual.scores(common)
        fit=torch.as_tensor(groups>0,device=actual.device)[:,None]
        raw=(by_track,grouped*actual.uniform,grouped*actual.frequency,shuffled*placebo.frequency)
        source=(exact,actual,actual,placebo)
        for arm,(graph,material) in enumerate(zip(source,raw,strict=True)):
            projected[arm,begin:end]=graph.at_head(material,frozen)
            tracks[arm,begin:end],votes[arm,begin:end]=graph.top(material,visible,TOP)
        prior=(actual.frequency-actual.uniform)[None,:]*fit
        projected[4,begin:end]=actual.at_head(prior,frozen)
        intersect=(exact.slots[frozen.clip(min=0)]>=0)&(actual.slots[frozen.clip(min=0)]>=0)&(frozen>=0)
        projected[5,begin:end]=exact.at_head(same_id,frozen)*intersect
        projected[6,begin:end]=actual.at_head(same_group*actual.uniform,frozen)*intersect
        support[begin:end]=np.column_stack((kin,groups,art,strict))
    return tracks,votes,projected,support


def run(args):
    started=monotonic()
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    device=torch.device("cuda")
    if torch.cuda.mem_get_info(device)[0]<55*1024**3:
        raise RuntimeError("Wait for 55 GiB free to run both matched normalized donor graphs.")
    catalog=Catalog(args.root)
    limit=pq.ParquetFile(args.root/"proc/track_text.parquet").metadata.num_rows
    keys=np.ascontiguousarray(load(args.root,"feat/track_song2.npy"),dtype=np.int32)
    if len(keys)!=len(catalog.track_count) or np.any(keys<0):
        raise ValueError("The frozen canonical recording lookup is inconsistent.")
    with np.load(args.pinned,allow_pickle=False) as f:
        idx=f["track_ids"]
        degree=f["sqrt_degree"]
        latent=f["basis"]
    if latent.shape!=(CATALOG,RANK) or np.any((idx<0)|(idx>=limit)):
        raise ValueError("The exact-ID matched control must be the frozen 262k by 192 spectral basis.")
    slots=np.full(len(keys),-1,dtype=np.int32)
    slots[idx]=np.arange(len(idx),dtype=np.int32)
    exact=RecordingProjector(slots,torch.as_tensor(latent,device=device),degree,catalog.track_count,limit)
    fake_keys,moved=permute_groups(keys,catalog.entity[0],catalog.track_count,limit)
    actual,vocabulary,sigma,audit=make(args,device,catalog,limit,keys)
    print(f"Built real canonical factorization in {monotonic()-started:.1f}s: {audit}",flush=True)
    fake,fake_vocabulary,fake_sigma,fake_audit=make(args,device,catalog,limit,fake_keys)
    print(f"Built artist/degree controlled grouping in {monotonic()-started:.1f}s: {fake_audit}",flush=True)
    args.output.mkdir(parents=True,exist_ok=True)
    detail={"real":audit,"placebo":fake_audit,"changed_placebo_assignments":moved,"real_singular":sigma.tolist(),
            "placebo_singular":fake_sigma.tolist(),"basis_rank":RANK,"track_limit":limit,
            "frequency_pseudocount":2.,"donor_exclusion":int(len(catalog.keep)-catalog.keep.sum())}
    (args.output/"recipe.json").write_text(json.dumps(detail,indent=2)+"\n",encoding="utf-8")
    if args.save_basis:
        for name,graph,groups,assignments in (("canonical",actual,vocabulary,keys),("placebo",fake,fake_vocabulary,fake_keys)):
            np.savez(args.output/f"{name}.npz",basis=graph.basis.cpu().numpy(),keys=groups,
                     group_by_recording=assignments,degree=graph.degree.cpu().numpy())
    for name,rows in (("development_70000_80000",DEV),("validation",VAL)):
        panel=Panel(args.heads/f"{name}.npz",rows)
        if np.any(panel.frozen>=limit):
            raise ValueError("The equal-library parent must already enforce metadata eligibility.")
        ids,votes,heads,support=render(exact,actual,fake,panel,args.batch)
        if not np.isfinite(heads).all() or np.any(ids>=limit):
            raise ValueError("Canonical projection emitted an invalid head value or track.")
        pending=args.output/f"{name}.part.npz"
        np.savez_compressed(pending,rows=rows,heads=panel.frozen,ids=ids,votes=votes,projection=heads,support=support,
                            source_names=np.asarray(SOURCES))
        pending.replace(args.output/f"{name}.npz")
        print(f"Rendered {name} in {monotonic()-started:.1f}s",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.home()/"dz")
    parser.add_argument("--heads",type=Path,required=True)
    parser.add_argument("--pinned",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--threads",type=int,choices=(1,2),default=2)
    parser.add_argument("--batch",type=int,choices=(32,48,64),default=48)
    parser.add_argument("--save-basis",action="store_true")
    run(parser.parse_args())


if __name__=="__main__":
    main()
