"""Paired stratified uncertainty and optional gated contest CSV."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ensemble import MIX, RANK_DISC


def check(args):
    proc = args.root / "proc"
    with np.load(proc / "holdout.npz") as masks:
        hp, hi, hs = masks["hid_ptr"], masks["hid_idx"], masks["scenario"]
    rng = np.random.default_rng(20261129)
    result = {}
    for name in ("confirmation", "fixed", "reserve", "replication"):
        with np.load(args.run / (name + "_ranks.npz")) as z:
            rows, base, new = (z[k] for k in ("rows","parent","consensus"))
        p = np.empty((len(rows),2,2))
        for j,row in enumerate(rows):
            target = np.unique(hi[hp[row]:hp[row+1]])
            t = np.isin(np.stack([base[j],new[j]]),target)
            p[j,:,0] = (t @ RANK_DISC) / RANK_DISC[:len(target)].sum() if len(target) else 0
            p[j,:,1] = t.mean(axis=1) * 50 / max(1,len(target))
        v = np.zeros((1000,2,2))
        point = np.zeros((2,2))
        for k,w in enumerate(MIX):
            sub = p[hs[rows] == k]
            point += w * sub.mean(axis=0)
            for pos in range(0,1000,25):
                v[pos:pos+25] += w * sub[rng.integers(len(sub),size=(25,len(sub)))].mean(axis=1)
        def h(x):
            return 2 * x[...,0] * x[...,1] / np.maximum(x.sum(axis=-1),1e-12)
        samples = np.diff(h(v),axis=1).ravel()
        result[name] = dict(parent=float(h(point)[0]), consensus=float(h(point)[1]),
                            delta=float(np.diff(h(point))[0]),ci95=np.quantile(samples,[.025,.975]).tolist(),
                            ndcg=point[:,0].tolist(),recall=point[:,1].tolist())
    (args.run / "paired_audit.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
    if args.csv and all(v["delta"] > 0 for v in result.values()) and result["replication"]["ci95"][0] > 0:
        import sys
        import pyarrow.parquet as pq
        sys.path.insert(0,str(args.library))
        from verify_indexed_submission import audit
        with np.load(args.run / "official_ranks.npz") as z:
            ranked = z["consensus"]
        all_ix = np.unique(ranked)
        reader = pq.ParquetFile(proc / "track_ids.parquet")
        start = 0
        lookup = {}
        for batch in reader.iter_batches(batch_size=65536,columns=["song_id"]):
            stop=start+len(batch)
            ids = all_ix[np.searchsorted(all_ix,start):np.searchsorted(all_ix,stop)]
            lookup.update(zip(ids,batch.column(0).take(ids-start).to_pylist()))
            start=stop
        playlists=pq.read_table(proc / "test_meta.parquet",columns=["playlist_id"])["playlist_id"].to_pylist()
        temporary=args.csv.with_suffix(".pending.csv")
        with temporary.open("w",newline="",encoding="utf-8") as f:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerow(["playlist_id","rank","track_id"])
            for playlist, tracks in zip(playlists,ranked,strict=True):
                writer.writerows((playlist,r,lookup[t]) for r,t in enumerate(tracks,1))
        audit(SimpleNamespace(proc=proc,ranks=args.run/"official_ranks.npz",key="consensus",
                              csv=temporary,sha=sha256(temporary.read_bytes()).hexdigest(),out=args.run/"csv_audit.json"))
        temporary.replace(args.csv)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--run",type=Path,default=Path("run"))
    p.add_argument("--library",type=Path,default=Path("."))
    p.add_argument("--csv",type=Path)
    check(p.parse_args())
