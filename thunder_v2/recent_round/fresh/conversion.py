"""Describe how many additional correct retrievals survive final scoring, without retuning."""
import json
from pathlib import Path

import numpy as np

from evaluate import W


def main():
    run=Path(__file__).resolve().parent/"run"
    with np.load(run/"visible.npz") as z:
        ix=np.flatnonzero(np.isin(z["role"],["blind","replication"]))
        roles,scene=z["role"][ix],z["scenario"][ix]
    with np.load(run/"candidate_lists.npz") as z:
        offers={k:z[k][ix] for k in ("two_seed","one_seed")}
    with np.load(run/"blind_ranks.npz") as z: ranks=dict(z)
    with np.load(run/"sealed.npz") as z:
        p,labels=z["hid_ptr"],z["hid_idx"]
        truth=[set(labels[a:b]) for a,b in zip(p,p[1:])]
    report={}
    for role in ("blind","replication"):
        at=np.flatnonzero(roles==role)
        totals={}
        similarities=[];recall_diff=[]
        for side,arm in (("two_seed","pair"),("one_seed","single")):
            acc=dict(correct_outside_ordinary=0,correct_offers_admitted=0,all_added_correct=0,all_added=0,
                     added_from_offers=0,lost_correct_from_offers=0)
            for a in at:
                rec=set(offers[side][a]); rec.discard(-1)
                base=set(ranks["ordinary"][a]);revised=set(ranks[arm][a]);valid=truth[a]
                acc["correct_outside_ordinary"]+=len((rec-base)&valid)
                acc["all_added"]+=len(revised-base)
                acc["all_added_correct"]+=len((revised-base)&valid)
                acc["added_from_offers"]+=len((revised-base)&rec)
                acc["correct_offers_admitted"]+=len((revised-base)&rec&valid)
                acc["lost_correct_from_offers"]+=len((base-revised)&rec&valid)
            totals[side]=acc
        for a in at:
            pair=set(offers["two_seed"][a]);single=set(offers["one_seed"][a]);pair.discard(-1);single.discard(-1)
            valid=truth[a]
            if pair: similarities.append(len(pair&single)/len(pair|single))
            recall_diff.append((len(pair&valid)-len(single&valid))/len(valid))
        diffs=np.asarray(recall_diff)
        strata=scene[at];rng=np.random.default_rng(511832)
        sampled=np.zeros(1600)
        for s,mass in enumerate(W):
            group=diffs[strata==s]
            for st in range(0,len(sampled),40):
                size=min(40,len(sampled)-st)
                sampled[st:st+size]+=mass*group[rng.integers(len(group),size=(size,len(group)))].mean(1)
        report[role]=dict(arm_counts=totals,eligible_mean_candidate_jaccard=float(np.mean(similarities)),
                          official_mix_candidate_recall_delta=sum(m*diffs[strata==s].mean() for s,m in enumerate(W)),
                          paired95=np.quantile(sampled,[.025,.975]).tolist())
    (run/"conversion.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=="__main__":main()
