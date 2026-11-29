"""Measure label-aware headroom in the portion of each source union available locally."""

import json
from pathlib import Path
import numpy as np


def main():
    root=Path(__file__).resolve().parents[3]
    prior=root/"recent_round/complement/standalone_run"
    weights=np.array([702,682,710,722,3500,684])/7000
    discounts=1/np.log2(np.arange(2,52))
    with np.load(root/"dz/proc/holdout.npz") as z:
        hidden,ptr,scene=[z[k] for k in ("hid_idx","hid_ptr","scenario")]
    final={}
    for s in ("confirmation","fixed","reserve"):
        with np.load(prior/(s+"_ranks.npz")) as z:
            rows,parent=z["rows"],z["parent"]
        with np.load(prior/(s+"_offers.npz")) as z:
            native,other=z["native"],z["ordinary_solo"]
        values=[[],[]]; increment=0
        for j,r in enumerate(rows):
            gold=set(hidden[ptr[r]:ptr[r+1]].tolist())
            ideal=discounts[:min(len(gold),50)].sum()
            if native[j,0]<0:
                hit=np.isin(parent[j],list(gold))
                stat=[hit@discounts/ideal,hit.sum()/len(gold)]
                for v in values: v.append(stat)
                continue
            core=set(parent[j].tolist())|set(native[j].tolist())
            pool=core|set(other[j].tolist())
            n=[min(len(c&gold),50) for c in (core,pool)]
            increment+=n[1]-n[0]
            for a,cnt in enumerate(n):
                values[a].append([discounts[:cnt].sum()/ideal,cnt/len(gold)])
        answer={"extra_top50_oracle_hits":increment}
        for name,val in zip(("r16_first50_plus_native120","also_specialist120"),values):
            val=np.array(val)
            ndcg,recall=weights@np.stack([val[scene[rows]==k].mean(0) for k in range(6)])
            answer[name]=dict(ndcg=float(ndcg),recall=float(recall),harmonic=float(2*ndcg*recall/(ndcg+recall)))
        final[s]=answer
    (Path(__file__).parent/"candidate_ceiling.json").write_text(json.dumps(final,indent=2)+"\n")


if __name__=="__main__":
    main()
