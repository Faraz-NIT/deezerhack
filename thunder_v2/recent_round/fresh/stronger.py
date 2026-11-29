"""Replay the previously frozen ALS/artist blend on the fresh reporting queries."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import xgboost as xgb

from artist_album_recall import WORK
from artist_fresh_candidates import main as render_artist
from combine_fresh_recall_sources import FEATURES, prepare
from evaluate import sha
from render_locked_exposure_candidates import run as render_als
from train_remasked_recall_union import top


COMBINED = "6b953725969c01818c96599743d91b32a5336a2c62919564c60bd4ee140ed21e"
ORDINARY = "665590787d47013b03760e522e326b1e00bf502bdd22de93d1b3bd9b3eeddc13"


def main(args):
    out=args.run/"stronger"
    out.mkdir(exist_ok=True)
    oldpath=args.work/"union/ordinary.ubj"
    bothpath=args.work/"combined/combined.ubj"
    assert sha(oldpath)==ORDINARY and sha(bothpath)==COMBINED
    with np.load(args.run/"visible.npz") as f:
        ix=np.flatnonzero(np.isin(f["role"],["blind","replication"]))
        panel={k:f[k][ix] for k in f.files}
    assert len(ix)==6300
    spec={"primary":"previously locked equal probability blend on shared candidates; combined-only probability on new ALS or artist tracks",
          "controls":["ordinary","fresh selected single-seed","fresh selected pair-seed"],
          "models":{"ordinary":ORDINARY,"combined":COMBINED,"als":sha(args.als),"artist":sha(WORK/"artist_album.ubj")},
          "recipe_source":"tools/replicate_fresh_retrieval.py",
          "rows_sha256":sha(args.run/"visible.npz")}
    (out/"protocol.json").write_text(json.dumps(spec,indent=2))
    np.savez_compressed(out/"panels.npz",**panel)
    with np.load(args.run/"native.npz") as f:
        np.savez_compressed(out/"native.npz",ids=f["ids"][ix],scores=f["scores"][ix])
    query=np.load(args.run/"queries.npy",mmap_mode="r")
    np.save(out/"queries.npy",query[ix])
    render_als(SimpleNamespace(root=args.root,lockbox=out,model=args.als,output=out/"als.npz",
                               count=len(ix),row_start=80000,row_stop=110000))
    render_artist(out/"panels.npz",out/"artist.npz",len(ix))
    prepare(SimpleNamespace(root=args.root,fresh=out,out=out,artist=out/"artist.npz",als=out/"als.npz"))
    old=xgb.Booster(model_file=str(oldpath),params={"device":"cpu","nthread":3})
    both=xgb.Booster(model_file=str(bothpath),params={"device":"cpu","nthread":3})
    x,it,ptr=[np.load(out/(k+".npy"),mmap_mode="r") for k in ("features","ids","offsets")]
    ordinary=[]; combined=[]; equal=[]
    for start in range(0,len(ix),128):
        end=min(start+128,len(ix))
        batch=x[ptr[start]:ptr[end]]
        p0=old.predict(xgb.DMatrix(np.ascontiguousarray(batch[:,:len(FEATURES)]),feature_names=list(FEATURES),nthread=3))
        p1=both.inplace_predict(batch,validate_features=False)
        for i in range(start,end):
            ids=it[ptr[i]:ptr[i+1]]
            sl=slice(ptr[i]-ptr[start],ptr[i+1]-ptr[start])
            keep=np.any(batch[sl][:,(2,4,6)]>0,axis=1)
            p=np.where(keep,.5*(p0[sl]+p1[sl]),p1[sl])
            ordinary.append(top(ids[keep],p0[sl][keep],50)[0])
            combined.append(top(ids,p1[sl],50)[0]);equal.append(top(ids,p,50)[0])
    np.savez_compressed(out/"ranks.npz",rows=panel["rows"],aliases=panel["aliases"],
                        ordinary=np.stack(ordinary),combined=np.stack(combined),equal_blend=np.stack(equal))
    print("Frozen blend and ordinary ranks written",sha(out/"ranks.npz"),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--root",type=Path,default=Path.home()/"dz")
    cli.add_argument("--work",type=Path,default=Path("/dev/shm/deezer_public_recall_resume"))
    cli.add_argument("--run",type=Path,required=True);cli.add_argument("--als",type=Path,required=True)
    main(cli.parse_args())
