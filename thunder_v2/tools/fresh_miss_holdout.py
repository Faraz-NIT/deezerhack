"""Create a separate, predeclared evaluation cohort from previously withheld raw donors."""

import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from fresh_mask_transformer import HAS_TITLE,VISIBLE,import_archive,teacher
from retrain_residual_towers import SIZE,cpu_load,save_json


def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    ptr,seq=(cpu_load(args.root/f"proc/train_{k}.npy") for k in ("indptr","indices"))
    title=pq.read_table(args.root/"proc/train_meta.parquet",columns=["title"])["title"]
    with np.load(args.root/"proc/holdout.npz") as z:
        alias=z["pl"];sp=z["seed_ptr"];si=z["seed_idx"]
    with np.load(args.packs/"view0.npz") as z: existing=z["donors"]
    rng=np.random.default_rng(918131)
    ids=[];seeds=[];scenes=[];titles=[];hidden=[];used=set()
    # Equal seeded-scenario targets permit size-specific comparisons. Skip original masks.
    for sc in range(1,6):
        selected=0
        for row in rng.permutation(np.arange(100000,110000)):
            donor=int(alias[row])
            if donor in used:continue
            songs=seq[ptr[donor]:ptr[donor+1]]
            n=int(VISIBLE[sc]);caption=title[donor].as_py() if HAS_TITLE[sc] else None
            if len(songs)<=n or (HAS_TITLE[sc] and caption is None):continue
            picked=np.sort(rng.choice(len(songs),n,replace=False)) if sc==5 else np.arange(n)
            seed=songs[picked]
            if np.array_equal(seed,si[sp[row]:sp[row+1]]) or not np.any((seed>=0)&(seed<SIZE)):continue
            true=np.setdiff1d(songs,seed)
            if not len(true):continue
            target=np.full(25,-1,np.int32);target[:len(seed)]=seed
            seeds.append(target);scenes.append(sc);ids.append(donor);hidden.append(true);titles.append(caption)
            used.add(donor);selected+=1
            if selected==256:break
        if selected!=256:raise ValueError("Unable to obtain prespecified cohort")
    if np.intersect1d(existing,ids).size or len(set(ids))!=len(ids):raise ValueError("Fresh donor overlap")
    seed=np.stack(seeds)
    config=argparse.Namespace(root=args.root,encode_batch=256)
    queries,_,proof=teacher(config,import_archive(args.root),[seed,seed],[titles,titles],np.ones(len(ids),bool))
    np.savez_compressed(args.out/"fresh.npz",rows=np.arange(len(ids)),donors=ids,seed=seed,scenario=scenes,query=queries[0],
                        hid_ptr=np.r_[0,np.cumsum([len(x) for x in hidden])],hid_idx=np.concatenate(hidden))
    report={"donors":len(ids),"per_seeded_scenario":256,"original_alias_pool":[100000,110000],"mask_seed":918131,
            "original_visible_sets_rejected":True,"all_200k_prior_tower_donors_excluded":True,
            "origin":"Fresh challenge masks on distinct raw playlists previously withheld from the base donor item statistics; excluded from all training in this round. Historical parent components used other views of the broader withheld pool.",
            "native_query_replay":proof}
    print(report,flush=True);save_json(args.out/"fresh_proof.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--packs",type=Path,default=Path("/dev/shm/dz-fresh-r12-views-retry"))
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
