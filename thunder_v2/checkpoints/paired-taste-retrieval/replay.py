"""Rebuild the released late-interaction ranks from native R13 parent panels."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import torch

from release_core import Taste, catalog_matrices, dense_signals, rerank
from release_csv import read_song_ids, write_csv
from retrain_residual_towers import Gallery, SIZE, cuda


def run(args):
    folder=Path(__file__).resolve().parent
    torch.set_num_threads(2)
    gallery=Gallery(SimpleNamespace(root=args.root,out=folder))
    del gallery.items,gallery.bias
    torch.cuda.empty_cache()
    net=Taste("late")
    net.load_state_dict(torch.load(folder/"late.pt",map_location="cpu",weights_only=True)["state"])
    models={"late":net.cuda().eval()}
    matrices=catalog_matrices(models,gallery)
    with np.load(args.root/"feat/item_stats.npz") as cache:
        logfreq=cuda(cache["cnt"][:SIZE]).log1p()
    for path,expected in zip(args.panel,args.expected,strict=True):
        with np.load(path) as z:
            f={k:z[k] for k in z.files}
        delta=dense_signals(f,gallery,models,matrices,logfreq)["late"]
        out=rerank(f,delta,.005)
        with np.load(expected) as z:
            if not np.array_equal(f["rows"],z["rows"]) or not np.array_equal(out,z["top50"]):
                raise ValueError(f"Rank verification failed for {path}")
        print(f"{path.name}: verified all {out.size:,} track indices",flush=True)
        if args.csv and len(out)==7000:
            ids,index=np.unique(out,return_inverse=True)
            songs=read_song_ids(pq.ParquetFile(args.root/"proc/track_ids.parquet"),ids)
            checksum=write_csv(args.csv,f["playlist_ids"].tolist(),songs,index.reshape(out.shape),())
            print(f"CSV SHA-256 {checksum}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--panel",type=Path,nargs="+",required=True)
    p.add_argument("--expected",type=Path,nargs="+",required=True)
    p.add_argument("--csv",type=Path)
    run(p.parse_args())
