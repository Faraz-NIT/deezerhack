"""Open report labels only after verifying the frozen rankings, models, and row roster."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


W=np.array([702,682,710,722,3500,684])/7000
DISC=1/np.log2(np.arange(2,52))
IDEAL=np.r_[0,DISC.cumsum()]
SIZE=1600


def sha(f):
    with f.open("rb") as st:
        return hashlib.file_digest(st,"sha256").hexdigest()


def harmonic(x):
    return 2*x[...,0]*x[...,1]/np.maximum(x.sum(-1),1e-20)


def obs(ranks,gold,visible):
    sums=np.empty((len(ranks),2))
    for i,(r,g,s) in enumerate(zip(ranks,gold,visible)):
        if len(np.unique(r))!=50 or r.min()<0 or r.max()>=8249131 or np.isin(r,s[s>=0]).any():
            raise ValueError(f"Invalid recommendations at index {i}")
        if not len(g) or len(g)!=len(np.unique(g)):raise ValueError("Invalid hidden set")
        hits=np.isin(r,g)
        sums[i]=[hits@DISC/IDEAL[min(50,len(g))],hits.sum()/len(g)]
    return sums


def interval(scene,mat,base):
    joined=np.stack([base,mat],1)
    draws=np.zeros((SIZE,2,2))
    rng=np.random.default_rng(2026112927)
    for s,w in enumerate(W):
        group=joined[scene==s]
        for st in range(0,SIZE,40):
            idx=rng.integers(len(group),size=(min(40,SIZE-st),len(group)))
            draws[st:st+len(idx)] += w*group[idx].mean(1)
    h=harmonic(draws)
    return {**{k:np.quantile(draws[:,1,j]-draws[:,0,j],[.025,.975]).tolist()
               for j,k in enumerate(("ndcg","recall"))},
            "harmonic":np.quantile(h[:,1]-h[:,0],[.025,.975]).tolist()}


def compare(candidate,base,gold,rows,v,old,scene):
    plus=minus=changes=ordered=membership=0
    for i in rows:
        a,b,truth=set(candidate[i]),set(base[i]),set(gold[i])
        plus+=len((a-b)&truth);minus+=len((b-a)&truth)
        changes+=len(a-b);membership+=(a!=b);ordered+=int(np.any(candidate[i]!=base[i]))
    n=sum(w*v[rows][scene==s].mean(0) for s,w in enumerate(W))
    p=sum(w*old[rows][scene==s].mean(0) for s,w in enumerate(W))
    return dict(harmonic_delta=float(harmonic(n)-harmonic(p)),added=plus,displaced=minus,
                net_hits=plus-minus,swaps=changes,changed_membership=membership,changed_order=ordered,
                paired95=interval(scene,v[rows],old[rows]))


def main(dest):
    recipe=json.loads((dest/"lock.json").read_text())
    masks=json.loads((dest/"roster.json").read_text())
    assert sha(dest/"blind_ranks.npz")==recipe["ranks_sha256"]
    for name,val in recipe["models"].items():
        assert sha(dest/(name+".ubj"))==val
    assert sha(dest/"sealed.npz")==masks["sealed_sha256"]
    assert sha(dest/"visible.npz")==masks["visible_sha256"]
    assert sha(dest/"protocol.json")==masks["protocol_sha256"]
    with np.load(dest/"visible.npz") as z:
        v=dict(z)
    with np.load(dest/"blind_ranks.npz") as z:
        keys=[k for k in z.files if k not in ("rows","aliases")]
        ranks={k:z[k] for k in keys};allrows=z["rows"];allaliases=z["aliases"]
    with np.load(dest/"sealed.npz") as z:
        assert np.array_equal(allrows,z["rows"])
        ptr,items=z["hid_ptr"],z["hid_idx"]
    with np.load(dest/"candidate_lists.npz") as z:
        assert np.array_equal(z["rows"],v["rows"])
        sources={k:z[k] for k in ("two_seed","one_seed")};depth=z["depth"]
    subset=np.flatnonzero(np.isin(v["role"],["blind","replication"]))
    assert np.array_equal(v["rows"][subset],allrows) and np.array_equal(allaliases,v["aliases"][subset])
    assert len(np.unique(v["aliases"]))==len(v["aliases"]) and not np.intersect1d(allaliases,v["aliases"][~np.isin(v["role"],["blind","replication"])]).size
    y=[items[l:r] for l,r in zip(ptr,ptr[1:])]
    visible=v["seeds"][subset]
    values={name:obs(rs,y,visible) for name,rs in ranks.items()}
    report={"metric":"harmonic(mean NDCG@50, mean Recall@50) weighted at the official six scenarios", "bootstrap_replicates":SIZE,
        "ranks_sha256":recipe["ranks_sha256"],"selection":recipe["selected"],"sealed_sha256":masks["sealed_sha256"]}
    for role in ("blind","replication"):
        ix=np.flatnonzero(v["role"][subset]==role);sc=v["scenario"][subset][ix]
        primary={}
        by_s={}
        for k,ar in values.items():
            local=np.stack([ar[ix][sc==s].mean(0) for s in range(6)])
            mix=W@local
            primary[k]=dict(harmonic=float(harmonic(mix)),ndcg=mix[0],recall=mix[1],
                           plain_recall=float(ar[ix,1].mean()))
            by_s[k]=local.tolist()
        pairs=[(k,"ordinary") for k in keys if k!="ordinary"]
        pairs.extend([("pair","single"),("pair","refit")])
        if "pair_half" in keys:pairs.extend([("pair_half","single_half"),("pair_half","refit_half")])
        delta={a+"_vs_"+b:compare(ranks[a],ranks[b],y,ix,values[a],values[b],sc) for a,b in pairs}
        retrieval={}
        for name,ar in sources.items():
            hits=off=queries=slots=0;rec=0.
            for j in ix:
                rr=subset[j]; a=ar[rr];a=a[a>=0]
                assert len(a)==depth[rr] and len(np.unique(a))==len(a) and not np.isin(a,visible[j]).any()
                correct=set(a)&set(y[j]);hits+=len(correct); rec+=len(correct)/len(y[j])
                off+=len(correct-set(ranks["ordinary"][j]));queries+=int(len(a)>0);slots+=len(a)
            retrieval[name]=dict(hits=hits,correct_outside_ordinary50=off,queries_with_candidates=queries,
                                 emitted_slots=slots,mean_recall=float(rec/len(ix)))
        report[role]=dict(playlists=len(ix),scores=primary,comparisons=delta,source_recall=retrieval,
                          scenario_metric_order=["ndcg","recall"],by_scenario=by_s)
        print(role,{k:round(val["harmonic"],8) for k,val in primary.items()},delta["pair_vs_ordinary"],flush=True)
    (dest/"metrics.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("run",type=Path)
    main(p.parse_args().run)
