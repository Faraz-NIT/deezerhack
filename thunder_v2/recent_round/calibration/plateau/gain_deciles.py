"""Attribute fixed and reserve NDCG deltas to rank deciles of the delivered model pair."""
import json
import numpy as np
from measure import HERE,ROOT,read_panels,MIX,DISCOUNT,IDEAL


def main():
    with np.load(ROOT/"dz/proc/holdout.npz") as z:h=dict(z)
    report={}
    for panel in ("fixed","reserve"):
        rows,names,mat,_=read_panels(panel);scene=h["scenario"][rows]
        delta=np.zeros((len(rows),5))
        added=np.zeros(5,int);lost=np.zeros(5,int)
        for i,row in enumerate(rows):
            y=set(h["hid_idx"][slice(*h["hid_ptr"][row:row+2])])
            a,b=mat[i,names.index("equal")],mat[i,names.index("joint")]
            sa,sb=set(a),set(b)
            p=np.array([int(k in y) for k in a]);q=np.array([int(k in y) for k in b])
            delta[i]=((q-p)*DISCOUNT/IDEAL[min(50,len(y))]).reshape(5,10).sum(1)
            added+=np.array([k in y and k not in sa for k in b]).reshape(5,10).sum(1)
            lost+=np.array([k in y and k not in sb for k in a]).reshape(5,10).sum(1)
        ds=sum(w*delta[scene==s].mean(0) for s,w in enumerate(MIX))
        report[panel]=dict(official_mix_delta_NDCG=ds.sum(),delta_NDCG_by_rank_decile=ds.tolist(),
                           gained_correct_by_new_rank=added.tolist(),lost_correct_by_old_rank=lost.tolist())
    (HERE/"gain_deciles.json").write_text(json.dumps(report,indent=2));print(report)


if __name__=="__main__":main()
