"""Apply the deployed residual XGBoost stack to unseen development queries."""

import argparse
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from thunder_residual import Cache, dmatrix, margin


def run(args):
    w=args.root/"experiment_parallel/residual-xenc3"
    recipe=json.loads((w/"recipe.json").read_text())
    if max(recipe["fit_rows"]+recipe["development_rows"])>60000:
        raise ValueError("Residual fit or selection crosses the intended OOF range")
    cache=Cache(args.root,recipe["extra"],split="holdout")
    prior=xgb.Booster(model_file=str(args.root/recipe["checkpoint"]),params={"device":"cpu","nthread":3})
    residual=xgb.Booster(model_file=str(w/"residual.ubj"),params={"device":"cpu","nthread":3})
    def score(rows):
        data=cache.make(rows,prior,recipe["mode"],3)
        _,ids,_,raw,_=data
        anchor=margin(data,recipe["anchor"])
        pred=(raw if recipe["anchor"]=="original" else anchor).copy()
        if recipe["trees"]:
            mat=dmatrix(data,rows,None,3,anchor)
            extra=residual.predict(mat,iteration_range=(0,recipe["trees"])).reshape(ids.shape)
            pred+=recipe["weight"]*(extra-anchor)
        return ids, pred
    check=np.array([0,157,792,2801,9999])
    ids,val=score(check)
    expected_ids=np.load(w/"validation_ids.npy",mmap_mode="r")[check]
    expected_val=np.load(w/"validation_scores.npy",mmap_mode="r")[check]
    if not np.array_equal(expected_ids,ids) or not np.allclose(expected_val[ids>=0],val[ids>=0],atol=2e-6,rtol=2e-6):
        raise ValueError("Residual OOF scorer failed to reproduce archived prediction rows")
    all_rows=np.arange(args.start,args.stop)
    if not (60000<=args.start<args.stop<=80000):
        raise ValueError("Requested rows overlap fitting or lie outside calibration panels")
    parts=[score(all_rows[n:n+256]) for n in range(0,len(all_rows),256)]
    raw_ids,raw_scores=(np.concatenate(v) for v in zip(*parts))
    np.savez_compressed(args.out,rows=all_rows,ids=raw_ids,scores=raw_scores)
    print(f"Saved {len(all_rows)} OOF residual rows with verified validation replay",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--start",type=int,default=60000)
    p.add_argument("--stop",type=int,default=65000)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
