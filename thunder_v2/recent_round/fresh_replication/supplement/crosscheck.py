"""Recalculate all reported point estimates from raw holdout tracks using scalar scoring."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

CODE=Path(__file__).resolve().parent
RUN=CODE.parent/"run"
ROOT=CODE.parents[2]


def main():
    load=lambda path:json.loads(path.read_text())
    remote=load(RUN/"metrics.json")
    supplement=load(RUN/"supplement/metrics.json")
    with np.load(RUN/"visible.npz") as z:vis=dict(z)
    with np.load(RUN/"blind_ranks.npz") as z:ranks={k:z[k] for k in ("equal_blend","pair","ordinary","single")}
    with np.load(RUN/"supplement/ranks.npz") as z:ranks.update({k:z[k] for k in ("pair_residual","single_residual")})
    with np.load(ROOT/"dz/proc/holdout.npz") as z:original=dict(z)
    with np.load(RUN/"sealed.npz") as z:gold=dict(z)
    weights=[1/math.log2(i+2) for i in range(50)]
    ideals=[math.fsum(weights[:i]) for i in range(51)]
    acc={k:[[],[]] for k in ranks}
    comps={**remote["comparisons"],**{k.replace("strong","equal_blend"):v for k,v in supplement["comparisons"].items()}}
    moves={k:[0,0] for k in comps}
    for i,row in enumerate(vis["rows"]):
        s,h=original["seed_ptr"],original["hid_ptr"]
        source=set(original["seed_idx"][s[row]:s[row+1]])|set(original["hid_idx"][h[row]:h[row+1]])
        seeds=set(vis["seeds"][i]);seeds.discard(-1)
        true=source-seeds
        ptr=gold["hid_ptr"];assert true==set(gold["hid_idx"][ptr[i]:ptr[i+1]])
        good={}
        for name,rows in ranks.items():
            remember={}
            for pos,t in enumerate(rows[i]):
                assert t not in remember and t not in seeds
                remember[t]=pos
            good[name]=set(remember)&true
            gain=math.fsum(weights[remember[t]] for t in good[name])
            acc[name][0].append(gain/ideals[min(50,len(true))])
            acc[name][1].append(len(good[name])/len(true))
        for key,count in moves.items():
            a,b=key.split("_vs_")
            count[0]+=len(good[a]-good[b]);count[1]+=len(good[b]-good[a])
    results={}
    scores={**remote["scores"],**{k:v for k,v in supplement["scores"].items() if k!="strong"}}
    for name,(nds,recs) in acc.items():
        n=math.fsum(nds)/len(nds);r=math.fsum(recs)/len(recs)
        h=2/(1/n+1/r)
        assert np.allclose([n,r,h],[scores[name][k] for k in ("ndcg","recall","harmonic")],rtol=0,atol=1e-12)
        results[name]=h
    for k,val in comps.items():
        added=val["gained"] if "gained" in val else val["correct_added"]
        displaced=val["displaced"] if "displaced" in val else val["correct_displaced"]
        assert moves[k]==[added,displaced]
    for rel in ("supplement/lock.json","supplement/ranks.npz"):
        expected=("15cb4ca56beb19c14b850f605506ebb316a24ab8d6b2a8f1473b7947a8ece6f6" if rel.endswith(".json")
                  else "f711a158fb05b53940e791b27b260bc5e0bea4b3f05edc4474ef4a1af15a3c4a")
        assert hashlib.sha256((RUN/rel).read_bytes()).hexdigest()==expected
    audit=dict(n=len(vis["rows"]),independently_recomputed_harmonic=results,correct_added_and_displaced=moves)
    (RUN/"supplement/scalar_crosscheck.json").write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit))


if __name__=="__main__": main()
