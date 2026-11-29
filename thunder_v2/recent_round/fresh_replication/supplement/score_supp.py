"""Score only after the supplemental lock and independently verify the complete source playlists."""
import argparse
import json
from pathlib import Path

import numpy as np

from freeze import HERE, SIZES, reference, sha


NAMES=("strong","pair_residual","single_residual")
COMPS=((1,0),(2,0),(1,2))
DISCOUNT=1/np.log2(np.arange(2,52))
IDCG=np.r_[0,DISCOUNT.cumsum()]


def harmonic(v):
    return 2*v[...,0]*v[...,1]/np.maximum(v.sum(-1),1e-30)


def main(run,original,local):
    out=run/"supplement"
    lock=json.loads((out/"lock.json").read_text())
    assert lock["parent_lock"]==sha(run/"lock.json") and lock["ranks"]==sha(out/"ranks.npz")
    assert lock["recipe"]==sha(HERE/"protocol.json") and lock["sources"]["freeze.py"]==sha(HERE/"freeze.py")
    for k,expected in lock["inputs"].items():assert sha(run/k)==expected,k
    roster=json.loads((run/"roster.json").read_text())
    assert roster["sealed"]==lock["sealed_digest_as_recorded_in_prior_roster"]==sha(run/"sealed.npz")
    with np.load(run/"visible.npz") as f: visible=dict(f)
    with np.load(run/"blind_ranks.npz") as f: parent=dict(f)
    with np.load(out/"ranks.npz") as f: residual=dict(f)
    for k in ("rows","aliases"):
        np.testing.assert_array_equal(visible[k],residual[k]);np.testing.assert_array_equal(parent[k],visible[k])
    with np.load(run/"sealed.npz") as f:
        np.testing.assert_array_equal(visible["rows"],f["rows"])
        ptr,g=f["hid_ptr"],f["hid_idx"]
    with np.load(original) as f: orig={k:f[k] for k in ["pl","seed_ptr","seed_idx","hid_ptr","hid_idx","scenario"]}
    rows=visible["rows"];scene=visible["scenario"]
    np.testing.assert_array_equal(orig["pl"][rows],visible["aliases"])
    np.testing.assert_array_equal(np.bincount(scene,minlength=6),SIZES)
    assert np.all(orig["scenario"][rows]!=scene)
    ranks=[parent["equal_blend"],residual["pair_residual"],residual["single_residual"]]
    value=np.empty((len(rows),3,2))
    accounting=np.zeros((len(COMPS),5),dtype=np.int64)
    for i,row in enumerate(rows):
        source=set(orig["hid_idx"][slice(*orig["hid_ptr"][row:row+2])])|set(orig["seed_idx"][slice(*orig["seed_ptr"][row:row+2])])
        seed=set(visible["seeds"][i]);seed.discard(-1)
        y=set(g[ptr[i]:ptr[i+1]])
        assert y and len(y)==ptr[i+1]-ptr[i] and y==source-seed and seed.issubset(source)
        lists=[r[i] for r in ranks]; sets=[set(r) for r in lists]
        for j,(lst,ss) in enumerate(zip(lists,sets,strict=True)):
            assert len(ss)==50 and max(ss)<8249131 and min(ss)>=0 and not ss&seed
            if j:
                arm=("pair","single")[j-1]
                assert list(lst)==reference(lists[0],parent["ordinary"][i],parent[arm][i])
            hit=np.fromiter((x in y for x in lst),bool,count=50)
            value[i,j]=[hit@DISCOUNT/IDCG[min(50,len(y))],hit.sum()/len(y)]
        for j,(a,b) in enumerate(COMPS):
            p,q=sets[a],sets[b]
            accounting[j]+=[len((p-q)&y),len((q-p)&y),len(p-q),p!=q,np.any(lists[a]!=lists[b])]
    weights=np.asarray(SIZES)/7000
    strata=np.stack([value[scene==s].mean(0) for s in range(6)])
    mean=np.einsum("s,sam->am",weights,strata)
    rng=np.random.default_rng(2026112959);bs=np.zeros((4000,3,2))
    for s,w in enumerate(weights):
        group=value[scene==s]
        for st in range(0,len(bs),32):
            batch=rng.integers(len(group),size=(32,len(group)))
            bs[st:st+32]+=w*group[batch].mean(axis=1)
    score=harmonic(mean); score_bs=harmonic(bs)
    res={"supplement_lock_sha256":sha(out/"lock.json"),"ranks_sha256":lock["ranks"],
         "original_holdout_sha256":sha(original),"complete_playlists_verified":len(rows),
         "paired_draws":len(bs),"scores":{},"comparisons":{}}
    for j,name in enumerate(NAMES):
        res["scores"][name]=dict(harmonic=score[j],ndcg=mean[j,0],recall=mean[j,1])
    for j,(a,b) in enumerate(COMPS):
        plus,lost,slots,changed,reorder=map(int,accounting[j])
        intervals=np.quantile(bs[:,a]-bs[:,b],[.025,.975],axis=0)
        res["comparisons"][NAMES[a]+"_vs_"+NAMES[b]]=dict(
            harmonic_delta=score[a]-score[b],
            harmonic_paired95=np.quantile(score_bs[:,a]-score_bs[:,b],[.025,.975]).tolist(),
            ndcg_recall_delta=(mean[a]-mean[b]).tolist(),ndcg_recall_paired95=intervals.T.tolist(),
            correct_added=plus,correct_displaced=lost,net_correct=plus-lost,slots_swapped=slots,
            changed_membership_queries=changed,changed_order_queries=reorder)
    name="independent_audit.json" if local else "metrics.json"
    target=out/name
    target.write_text(json.dumps(res,indent=2))
    print(json.dumps(res,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("run",type=Path);p.add_argument("--original",type=Path,required=True)
    p.add_argument("--local",action="store_true")
    arg=p.parse_args();main(arg.run,arg.original,arg.local)
