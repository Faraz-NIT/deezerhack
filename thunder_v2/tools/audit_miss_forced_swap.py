"""Describe the consequence of one compulsory outside-track admission per eligible playlist."""

import argparse
from pathlib import Path

import numpy as np
import xgboost as xgb

from directional_sequence_control import score,validate_lists
from evaluate_miss_aware_taste import Metadata,bundle,candidate_features,compare500
from item_effect_rerank import truth
from retrain_residual_towers import save_json,sha
from retrieve_miss_aware_taste import ARMS


def run(args):
    meta=Metadata(args.root)
    model=xgb.Booster(model_file=args.evaluation/"admission.ubj",params={"nthread":2})
    result={"origin":"After detecting zero accepted tracks in the locked release and weight-1 diagnostic, run the same one-compulsory-swap stress test on every arm. This is descriptive only.","panels":{}}
    for key in ("development","fixed","reserve"):
        f,seed,base,data=bundle(args,key)
        additions,_=compare500(f,data)
        truth_sets=[set(truth(f,i).tolist()) for i in range(len(base))]
        scores={}
        outputs={}
        for arm in ARMS:
            ids,x=candidate_features(meta,f,seed,base,*additions[arm],data,arm,25)
            p=model.inplace_predict(x.reshape(-1,x.shape[-1])).reshape(ids.shape)
            select=np.where(ids>=0,p,-np.inf).argmax(1)
            win=ids[np.arange(len(ids)),select]
            keep=win>=0
            after=base.copy()
            after[keep,-1]=win[keep]
            validate_lists(f,after)
            hnew=np.array([int(keep[i] and win[i] in g) for i,g in enumerate(truth_sets)])
            hold=np.array([int(keep[i] and base[i,-1] in g) for i,g in enumerate(truth_sets)])
            metric=score(f,after)["overall"]
            sizes=np.array(list(map(len,truth_sets)))
            bands={}
            for lo,hi in ((1,10),(11,25),(26,50),(51,10**9)):
                sub=(sizes>=lo)&(sizes<=hi)
                bands[str(lo)]={"admitted":int(keep[sub].sum()),"gained":int(hnew[sub].sum()),"displaced":int(hold[sub].sum())}
            scores[arm]={"overall":metric,"admitted":int(keep.sum()),"gained":int(hnew.sum()),"displaced":int(hold.sum()),"hidden_sizes":bands}
            outputs[arm]=after
        dest=args.evaluation/(key+"_forced_ranks.npz")
        np.savez_compressed(dest,rows=f["rows"],r16=base,**outputs)
        result["panels"][key]={"scores":scores,"sha256":sha(dest)}
        save_json(args.evaluation/"forced_swap.json",result)
        print(key,{a:(v["overall"]["score"],v["gained"],v["displaced"],v["admitted"]) for a,v in scores.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--parent",type=Path,default=Path("/dev/shm/deezer_native_sl001_round13_heads"))
    p.add_argument("--reserve",type=Path,default=Path("/dev/shm/deezer_native_aligned_reserve_r13/reserve_65000_70000.npz"))
    p.add_argument("--r16",type=Path,default=Path("/dev/shm/dz-paired-taste-r16/results"))
    p.add_argument("--fresh",type=Path,required=True)
    p.add_argument("--retrieval",type=Path,required=True)
    p.add_argument("--evaluation",type=Path,required=True)
    run(p.parse_args())
