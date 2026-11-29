"""Fit matched full-audio and PCA maps to collaborative factors on the EC2 catalog."""

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq


SOURCES = ["https://proceedings.neurips.cc/paper/2013/hash/b3ba8f1bee1238a2f37603d90b58898d-Abstract.html",
           "https://proceedings.mlr.press/v28/andrew13.html"]
VIEWS = ("raw", "pca", "shuffled")
SEED = 20275
DIM = 64
CANONICAL = 48
BLOCK = 4096


def mapped(root, name):
    return np.load(root / "proc" / f"{name}.npy", mmap_mode="r", allow_pickle=False)


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-8)


def catalog_hash(file, size):
    sha = hashlib.sha256()
    count = 0
    for batch in pq.ParquetFile(file).iter_batches(batch_size=65536, columns=["song_id"]):
        available = min(len(batch), size - count)
        if available <= 0:
            break
        ids = batch.column(0).slice(0, available).to_pylist()
        sha.update(("\n".join(ids) + "\n").encode())
        count += available
    if count != size:
        raise ValueError("Cannot verify the row order for every official metadata track.")
    return sha.hexdigest()


def train_counts(root, size):
    with np.load(root / "proc/holdout.npz", allow_pickle=False) as data:
        withheld = data["pl"]
    ptr, idx = (mapped(root, f"train_{name}") for name in ("indptr", "indices"))
    if len(np.unique(withheld)) != 110000 or ptr[0] or ptr[-1] != len(idx):
        raise ValueError("Original playlist CSR or excluded masks are inconsistent.")
    counts = np.zeros(size, dtype=np.int32)
    for lo in range(0, len(idx), 1_000_000):
        values = idx[lo:lo + 1_000_000]
        np.add.at(counts, values[values < size], 1)
    for row in withheld:
        values = idx[ptr[row]:ptr[row+1]]
        np.add.at(counts, values[values < size], -1)
    if counts.min() < 0:
        raise ValueError("Withheld subtraction produced invalid train incidence counts.")
    return counts


class Inputs:
    def __init__(self, root):
        self.size = pq.ParquetFile(root / "proc/track_text.parquet").metadata.num_rows
        self.audio = mapped(root, "audio_i8")
        self.pca = mapped(root, "audio_pca128")
        self.collab = mapped(root, "collab_i8")
        self.ascale = mapped(root, "audio_scale")
        self.cscale = mapped(root, "collab_scale")
        n = len(self.ascale)
        if (self.audio.shape != (n,1024) or self.pca.shape != (n,128) or self.collab.shape != (n,128)
                or self.cscale.shape != self.ascale.shape or n < self.size):
            raise ValueError("The source audio and collaborative arrays do not share the official track order.")

    def x(self, ids, raw):
        if raw:
            return unit(self.audio[ids].astype(np.float32) * self.ascale[ids,None])
        return unit(self.pca[ids].astype(np.float32))

    def y(self, ids):
        return unit(self.collab[ids].astype(np.float32) * self.cscale[ids,None])


def moments(source, ids, targets, shifted, raw):
    width = 1024 if raw else 128
    sum_x = np.zeros(width, dtype=np.float64)
    gram = np.zeros((width,width), dtype=np.float64)
    cross = np.zeros((width,DIM), dtype=np.float64)
    null = np.zeros_like(cross) if shifted is not None else None
    for lo in range(0, len(ids), BLOCK):
        at = slice(lo,lo+BLOCK)
        x = source.x(ids[at],raw)
        sum_x += x.sum(0,dtype=np.float64)
        gram += x.T @ x
        cross += x.T @ targets[at]
        if null is not None:
            null += x.T @ shifted[at]
    mean = sum_x/len(ids)
    cov = gram/len(ids)-np.outer(mean,mean)
    scale = np.diag(cov).clip(min=1e-9)**.5
    cov /= scale[:,None]*scale[None,:]
    covariance = (cross/len(ids) - np.outer(mean, targets.mean(0))) / scale[:,None]
    shuffle = (null/len(ids) - np.outer(mean, shifted.mean(0))) / scale[:,None] if null is not None else None
    return mean,scale,cov,covariance,shuffle


def across(covariance, relationship, variance):
    factor = np.linalg.cholesky(covariance+.035*np.eye(len(covariance)))
    right = (variance+.02*variance.mean()).clip(min=1e-8)**.5
    cca = np.linalg.solve(factor,relationship) / right
    left,singular,directions = np.linalg.svd(cca,full_matrices=False)
    latent = (left[:,:CANONICAL]*singular[:CANONICAL]) @ (directions[:CANONICAL]*right)
    coeff = np.linalg.solve(factor.T,latent)
    if not np.isfinite(coeff).all():
        raise ValueError("The regularized cross-modal projection became nonfinite.")
    return coeff.astype(np.float32),singular[:CANONICAL].tolist()


def predict(source, ids, parts, arm):
    x = source.x(ids, arm != "pca")
    return ((x-parts[f"{arm}_mean"])/parts[f"{arm}_scale"])@parts[f"{arm}_coef"]


def check_probe(source, ids, pieces):
    actual = source.y(ids)
    target = (actual-pieces["collab_mean"])@pieces["collab_basis"]
    truth = unit(target)
    report = {}
    for arm in VIEWS:
        y = np.concatenate([predict(source,ids[lo:lo+BLOCK],pieces,arm) for lo in range(0,len(ids),BLOCK)])
        guess = unit(y)
        spot = np.empty(len(ids), dtype=np.int32)
        for lo in range(0,len(ids),128):
            hi = min(lo+128,len(ids))
            similarity = guess[lo:hi]@truth.T
            correct = similarity[np.arange(hi-lo),np.arange(lo,hi)]
            higher = similarity>correct[:,None]
            tie = (similarity==correct[:,None])&(np.arange(len(ids))[None]<np.arange(lo,hi)[:,None])
            spot[lo:hi] = 1+(higher|tie).sum(1)
        true_cos = (unit(y@pieces["collab_basis"].T + pieces["collab_mean"])*actual).sum(1)
        report[arm] = {"centered_collab_cosine":float((guess*truth).sum(1).mean()),
                       "reconstructed_full_cosine":float(true_cos.mean()),"median_song_rank":float(np.median(spot)),
                       **{f"same_song_recall_at_{k}":float((spot<=k).mean()) for k in (1,10,50)}}
    return report


def fit(args, source):
    began = monotonic()
    counts = train_counts(args.root,source.size)
    available = np.flatnonzero((counts>0)&(source.ascale[:source.size]>0)&(source.cscale[:source.size]>0))
    if len(available)<args.fit+args.probe:
        raise ValueError("Not enough train-supported tracks with both audio and collaborative embeddings.")
    generator = np.random.default_rng(SEED)
    sampled = generator.choice(available,args.fit+args.probe,replace=False)
    fit_ids, probe = np.sort(sampled[args.probe:]), np.sort(sampled[:args.probe])
    if np.intersect1d(fit_ids,probe).size:
        raise ValueError("Mapper and reconstruction probe must have disjoint songs.")
    y=source.y(fit_ids)
    mean=y.mean(0)
    y-=mean
    spectrum,basis=np.linalg.eigh((y.T@y/len(y)).astype(np.float64))
    basis=basis[:,-DIM:][:,::-1].astype(np.float32)
    targets=y@basis
    strata=np.floor(np.log2(counts[fit_ids])).astype(np.int32)
    permutation=np.arange(len(targets))
    for group in np.unique(strata):
        subset=np.flatnonzero(strata==group)
        permutation[subset]=generator.permutation(subset)
    shuffled=targets[permutation]
    pieces={"collab_mean":mean,"collab_basis":basis}
    canon={}
    for arm in ("raw","pca"):
        m,s,cov,relation,null=moments(source,fit_ids,targets,shuffled if arm=="raw" else None,arm=="raw")
        variance=spectrum[-DIM:][::-1]
        with_null=((arm,relation),("shuffled",null)) if null is not None else ((arm,relation),)
        for name,mapping in with_null:
            coefficient,canon[name]=across(cov,mapping,variance)
            pieces.update({name+"_mean":m.astype(np.float32),name+"_scale":s.astype(np.float32),name+"_coef":coefficient})
        print(f"Fitted {arm} using {len(fit_ids):,} train-supported songs | {monotonic()-began:.1f}s",flush=True)
    metrics={"papers":SOURCES,"method":"linear regularized CCA regression in a common train-only collaborative subspace",
             "train_songs":len(fit_ids),"probe_songs":len(probe),"available_both":len(available),"excluded_playlist_rows":110000,
             "target_dims":DIM,"canonical_rank":CANONICAL,"canonical_correlations":canon,
             "shuffled_prior":"true target random permutation within log2 train-count strata",
             "reconstruction":check_probe(source,probe,pieces),"seconds":monotonic()-began}
    np.savez_compressed(args.output/"mapper.npz",fit_ids=fit_ids.astype(np.int32),probe_ids=probe.astype(np.int32),**pieces)
    (args.output/"probe.json").write_text(json.dumps(metrics,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(metrics["reconstruction"]),flush=True)
    return pieces


def run(args):
    source=Inputs(args.root)
    with np.load(args.scope,allow_pickle=False) as scope:
        wanted,expected,limit=scope["ids"],scope["catalog_hash"].item(),int(scope["cap"])
    if limit!=source.size or wanted.min()<0 or wanted.max()>=limit or np.any(np.diff(wanted)<=0):
        raise ValueError("Requested compact export does not match the official catalog and is not sorted unique.")
    actual_digest=catalog_hash(args.root/"proc/track_ids.parquet",limit)
    if actual_digest!=expected:
        raise ValueError("EC2 metadata track order differs from the up-to-date Thunder shortlist scope.")
    if args.verify_only:
        print(f"Verified {len(wanted):,} shortlist/seed IDs on the same catalog SHA-256 {actual_digest}",flush=True)
        return
    if args.reuse:
        with np.load(args.output/"mapper.npz",allow_pickle=False) as saved:
            pieces={key:saved[key] for key in saved.files if key not in ("fit_ids","probe_ids")}
    else:
        args.output.mkdir(parents=True,exist_ok=False)
        pieces=fit(args,source)
    if args.fit_only:
        return
    keep=source.ascale[wanted]>0
    if args.cold_only:
        keep &= source.cscale[wanted]<=0
    chosen=wanted[keep]
    compact={name:np.empty((len(chosen),DIM),dtype=np.int8) for name in VIEWS}
    for lo in range(0,len(chosen),BLOCK):
        index=slice(lo,lo+BLOCK)
        raw = source.x(chosen[index], True)
        pca = source.x(chosen[index], False)
        for arm in VIEWS:
            values = pca if arm == "pca" else raw
            x = unit(((values-pieces[f"{arm}_mean"])/pieces[f"{arm}_scale"])@pieces[f"{arm}_coef"])
            compact[arm][index]=np.rint(127*x).astype(np.int8)
    name = "scope_cold_audio" if args.cold_only else "scope_projected_audio"
    np.savez_compressed(args.output/f"{name}.npz",ids=chosen,cap=limit,catalog_hash=actual_digest,
                        collab_mean=pieces["collab_mean"],collab_basis=pieces["collab_basis"],**compact)
    summary={"scope_tracks":len(wanted),"projected_tracks":len(chosen),"missing_collaboration":int((source.cscale[chosen]<=0).sum()),
             "catalog_hash":actual_digest,"dimensions":DIM}
    summary["cold_only_export"]=args.cold_only
    (args.output/f"{name}_coverage.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--scope",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--fit",type=int,default=140_000)
    p.add_argument("--probe",type=int,default=6_000)
    p.add_argument("--cold-only",action="store_true")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--verify-only",action="store_true")
    mode.add_argument("--fit-only",action="store_true")
    mode.add_argument("--reuse",action="store_true")
    args=p.parse_args()
    if args.fit < 1000 or args.probe < 100:
        p.error("Insufficient matched training or held-out reconstruction sample.")
    run(args)


if __name__=="__main__":
    main()
