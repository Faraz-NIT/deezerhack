"""Build degree-normalized GF-CF proposals from the original training interactions."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
import torch

from entity_collaboration_ranker import DEV, FIT, VAL, Catalog, Panel


SOURCES = ("exact_diffusion", "spectral_projector", "gf_cf")
ALPHA = .3
RANK = 192
CATALOG = 262_144
TOP = 256
PANELS = {"development_60000_65000":FIT,"development_70000_80000":DEV,"validation":VAL,
          "reserve_65000_70000":np.arange(65_000,70_000),"test":np.arange(7_000)}


def interactions(catalog, metadata_count, width):
    n = len(catalog.track_count)
    # All item statistics in feat/item_stats.npz are built with the same full holdout mask.
    observed = np.flatnonzero(catalog.track_count[:metadata_count] > 0)
    take = observed[np.lexsort((observed,-catalog.track_count[observed]))[:width]].astype(np.int32)
    if len(take) != width:
        raise ValueError("Not enough eligible train-supported tracks for the matched spectral vocabulary.")
    mapping = np.full(n,-1,dtype=np.int32)
    mapping[take] = np.arange(width,dtype=np.int32)
    rows = np.flatnonzero(catalog.keep)
    cols = mapping[catalog.play_idx]
    keep = (cols>=0) & np.repeat(catalog.keep.astype(bool),np.diff(catalog.play_ptr))
    step = np.empty(len(keep)+1,dtype=np.int32)
    step[0] = 0
    np.cumsum(keep,dtype=np.int32,out=step[1:])
    lens = step[catalog.play_ptr[rows+1]]-step[catalog.play_ptr[rows]]
    csr = sparse.csr_matrix((np.ones(int(step[-1]),dtype=np.float32),cols[keep],np.r_[0,lens.cumsum()]),
                            shape=(len(rows),len(take)))
    del cols,keep,step
    csr.sum_duplicates()
    csr.sort_indices()
    csr.data.fill(1.)
    user_degree = np.diff(csr.indptr)
    item_degree = np.bincount(csr.indices,minlength=len(take)).astype(np.float32)
    if np.any(item_degree<=0) or np.any(catalog.keep[rows]!=1):
        raise ValueError("A held-out donor or unsupported track entered the graph vocabulary.")
    sqrt_degree = np.sqrt(item_degree)
    csr.data /= sqrt_degree[csr.indices]
    users = 1/np.sqrt(np.maximum(user_degree,1).astype(np.float32))
    csr.data *= np.repeat(users,user_degree)
    return csr,take,mapping,sqrt_degree,{"train_playlists":len(rows),"nonempty_projected_train_playlists":int((user_degree>0).sum()),
                                        "binary_edges":int(csr.nnz),"vocabulary":len(take),
                                        "min_track_degree":int(item_degree.min()),"max_track_degree":int(item_degree.max())}


def sparse_csr(matrix, device):
    return torch.sparse_csr_tensor(torch.as_tensor(matrix.indptr,device=device),torch.as_tensor(matrix.indices,device=device),
                                   torch.as_tensor(matrix.data,device=device),size=matrix.shape,device=device)


@torch.inference_mode()
def spectral_basis(matrix, transpose, rank, power):
    n = matrix.shape[1]
    device = matrix.device
    gen = torch.Generator(device=device).manual_seed(9248)
    Q = torch.randn(n,min(n,rank+24),dtype=torch.float32,device=device,generator=gen)
    for _ in range(power):
        AQ = torch.sparse.mm(matrix,Q)
        next = torch.sparse.mm(transpose,AQ)
        del AQ,Q
        Q = torch.linalg.qr(next,mode="reduced")[0]
        del next
    projected = torch.sparse.mm(matrix,Q)
    gram = projected.T@projected
    eigenvalues,eigenvectors = torch.linalg.eigh(gram)
    basis = (Q@eigenvectors[:,-rank:]).flip(1).contiguous()
    return basis,eigenvalues[-rank:].flip(0).clamp_min(0).sqrt()


def query_support(seeds, mapping):
    return [np.unique(mapping[q][mapping[q]>=0]) for q in seeds]


@torch.inference_mode()
def render(matrix, transpose, basis, sqrt_degree, vocabulary, mapping, seeds, panel_ids, batch):
    chosen = query_support(seeds,mapping)
    device = basis.device
    degree = torch.as_tensor(sqrt_degree,device=device)
    candidates = np.full((len(SOURCES),len(seeds),TOP),-1,dtype=np.int32)
    votes = np.zeros(candidates.shape,dtype=np.float32)
    on_head = np.zeros((len(SOURCES),*panel_ids.shape),dtype=np.float32)
    for lo in range(0,len(seeds),batch):
        hi = min(lo+batch,len(seeds))
        ids = torch.as_tensor(np.concatenate(chosen[lo:hi]),device=device)
        rows = torch.as_tensor(np.repeat(np.arange(hi-lo),[len(q) for q in chosen[lo:hi]]),device=device)
        if not len(ids):
            continue
        queries = torch.zeros((len(vocabulary),hi-lo),dtype=torch.float32,device=device)
        queries[ids,rows] = 1.
        diff = torch.sparse.mm(transpose,torch.sparse.mm(matrix,queries)).T.contiguous()
        low = ((queries.T/degree)@basis)@basis.T*degree
        mixed = diff + ALPHA*low
        slots = mapping[panel_ids[lo:hi].clip(min=0)]
        on_vocab = (panel_ids[lo:hi]>=0)&(slots>=0)
        active_slots = torch.as_tensor(slots.clip(min=0),device=device,dtype=torch.int64)
        selected = torch.as_tensor(np.array([len(q)>0 for q in chosen[lo:hi]]),device=device)
        for arm,value in enumerate((diff,low,mixed)):
            on_head[arm,lo:hi] = value.gather(1,active_slots).cpu().numpy()
            on_head[arm,lo:hi][~on_vocab] = 0.
            value[rows,ids] = -torch.inf
            values,terms = torch.topk(value,TOP,dim=1)
            legitimate = ((values>0)&torch.isfinite(values)&selected[:,None]).cpu().numpy()
            candidates[arm,lo:hi] = np.where(legitimate,vocabulary[terms.cpu().numpy()],-1)
            votes[arm,lo:hi] = np.where(legitimate,values.cpu().numpy(),0.)
        if lo and lo%2048==0:
            print(f"Rendered {lo:,}/{len(seeds):,} query folds",flush=True)
    support = np.asarray([len(x) for x in chosen],dtype=np.int32)
    return candidates,votes,on_head,support


def run(args):
    start = monotonic()
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    if device.type=="cuda" and torch.cuda.mem_get_info(device)[0]<55*1024**3:
        raise RuntimeError("Wait for at least 55 GiB free before compiling the shared sparse graph.")
    catalog = Catalog(args.root)
    limit = pq.ParquetFile(args.root/"proc/track_text.parquet").metadata.num_rows
    csr,vocab,mapping,degree,audit = interactions(catalog,limit,args.vocabulary)
    print(f"Built sparse degree-normalized masked graph {audit} in {monotonic()-start:.1f}s",flush=True)
    A = sparse_csr(csr,device)
    At = sparse_csr(csr.T.tocsr(),device)
    if args.basis is None:
        basis,singular = spectral_basis(A,At,args.rank,args.power)
    else:
        with np.load(args.basis,allow_pickle=False) as saved:
            if (not np.array_equal(saved["track_ids"],vocab) or not np.array_equal(saved["sqrt_degree"],degree)
                    or saved["basis"].shape!=(len(vocab),args.rank)):
                raise ValueError("The fitted spectral basis belongs to a different masked graph vocabulary or rank.")
            basis = torch.as_tensor(saved["basis"],device=device)
            singular = torch.as_tensor(saved["singular"],device=device)
    if basis.shape!=(len(vocab),args.rank) or not torch.isfinite(basis).all() or not torch.isfinite(singular).all():
        raise ValueError("Sparse spectral basis or Ritz values are invalid.")
    values = singular.cpu().numpy()
    print(f"Prepared top {args.rank} factors in {monotonic()-start:.1f}s, leading singular values {values[:5].tolist()}",flush=True)
    args.output.mkdir(parents=True,exist_ok=True)
    if args.save_basis:
        np.savez(args.output/"basis.npz",track_ids=vocab,basis=basis.cpu().numpy(),sqrt_degree=degree,singular=values)
    for stem in args.panels:
        name,rows = f"{stem}.npz",PANELS[stem]
        panel = Panel(args.heads/name,rows,labelled=stem!="test")
        if np.any(panel.frozen>=limit):
            raise ValueError("The evaluation parent must already enforce original metadata eligibility.")
        ids,votes,head,support = render(A,At,basis,degree,vocab,mapping,panel.seeds,panel.frozen,args.batch)
        pending = args.output/Path(name).with_suffix(".part.npz")
        np.savez_compressed(pending,rows=rows,heads=panel.frozen,ids=ids,votes=votes,projection=head,support=support,
                            singular=values,source_names=np.asarray(SOURCES),vocabulary=vocab,alpha=ALPHA,
                            audit=np.asarray(list(audit.values())),audit_names=np.asarray(list(audit)))
        pending.replace(args.output/name)
        print(f"Rendered {name} in {monotonic()-start:.1f}s",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.home()/"dz")
    parser.add_argument("--heads",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--threads",type=int,choices=(1,2),default=2)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    parser.add_argument("--vocabulary",type=int,default=CATALOG)
    parser.add_argument("--rank",type=int,default=RANK)
    parser.add_argument("--power",type=int,choices=(3,4,5),default=4)
    parser.add_argument("--batch",type=int,choices=(32,64,128),default=64)
    parser.add_argument("--save-basis",action="store_true")
    parser.add_argument("--basis",type=Path)
    parser.add_argument("--panels",nargs="+",choices=tuple(PANELS),default=("development_70000_80000","validation"))
    args = parser.parse_args()
    if args.vocabulary<TOP or not 1<=args.rank<args.vocabulary:
        parser.error("The rank and shortlist budget must fit the shared graph vocabulary.")
    run(args)


if __name__=="__main__":
    main()
