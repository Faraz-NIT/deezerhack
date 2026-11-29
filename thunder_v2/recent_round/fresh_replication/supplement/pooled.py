"""Descriptive pooled comparison across all three disjoint reporting cohorts."""
import json
from pathlib import Path

import numpy as np

from score_supp import DISCOUNT, IDCG, harmonic


RUN=Path(__file__).resolve().parents[1]/"run"
OLD=RUN.parent.parent/"fresh/run"
NAMES=("ordinary","pair","single","equal_blend")
WEIGHTS=np.array([702,682,710,722,3500,684])/7000


def inputs(root,combined):
    with np.load(root/"blind_ranks.npz") as f:ranks=dict(f)
    if combined:
        with np.load(root/"stronger/ranks.npz") as f:
            np.testing.assert_array_equal(ranks["ordinary"],f["ordinary"])
            ranks["equal_blend"]=f["equal_blend"]
    with np.load(root/"visible.npz") as f:
        use=np.isin(f["rows"],ranks["rows"])
        np.testing.assert_array_equal(f["rows"][use],ranks["rows"])
        scene=f["scenario"][use];cohort=f["role"][use]
    with np.load(root/"sealed.npz") as f:
        np.testing.assert_array_equal(f["rows"],ranks["rows"])
        ptr,labels=f["hid_ptr"],f["hid_idx"]
    values=np.empty((len(scene),len(NAMES),2))
    for i in range(len(scene)):
        y=set(labels[ptr[i]:ptr[i+1]])
        for j,k in enumerate(NAMES):
            hit=np.fromiter((t in y for t in ranks[k][i]),bool,count=50)
            values[i,j]=[hit@DISCOUNT/IDCG[min(50,len(y))],sum(hit)/len(y)]
    return ranks["aliases"],scene,cohort,values


def main():
    a,s,c,v=inputs(OLD,True)
    b,st,_,vt=inputs(RUN,False)
    assert len(np.unique(np.r_[a,b]))==len(a)+len(b)==13300
    cohort=np.r_[c,np.full(len(st),"third")]
    scene=np.r_[s,st]; values=np.concatenate([v,vt])
    rng=np.random.default_rng(542733)
    obs=np.zeros((4,2));boot=np.zeros((4000,4,2))
    for role in ("blind","replication","third"):
        member=cohort==role
        coefficient=member.mean()
        for sc,weight in enumerate(WEIGHTS):
            group=values[member & (scene==sc)]
            obs+=coefficient*weight*group.mean(0)
            for j in range(0,len(boot),32):
                draw=rng.integers(len(group),size=(32,len(group)))
                boot[j:j+32]+=coefficient*weight*group[draw].mean(1)
    hs=harmonic(obs);bh=harmonic(boot)
    result={"interpretation":"Retrospective aggregation of the three disjoint reporting cohorts. Cohorts weighted by number of playlists and reweighted within each cohort to the six official scenarios. Intervals stratified by cohort and scenario.",
            "scores":{k:{"harmonic":hs[j],"ndcg":obs[j,0],"recall":obs[j,1]} for j,k in enumerate(NAMES)},"contrasts":{}}
    for p,q in ((3,0),(1,0),(1,3),(1,2)):
        result["contrasts"][NAMES[p]+"_vs_"+NAMES[q]]={"delta":hs[p]-hs[q],"paired95":np.quantile(bh[:,p]-bh[:,q],[.025,.975]).tolist()}
    (RUN/"supplement/pooled.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":main()
