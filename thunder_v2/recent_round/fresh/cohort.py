"""Predeclare and construct eligible new masks on previously unused reserved identities."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
from remask_recall_benchmark import CATALOG, COUNTS, K, TITLE, native, scenario_roster


SEED=2026112919
ROLES=(("fit",16000,36000,3500),("select",36000,50000,700),
       ("blind",90000,110000,4200),("replication",80000,90000,2100))
ORDINARY="665590787d47013b03760e522e326b1e00bf502bdd22de93d1b3bd9b3eeddc13"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main(args):
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    prior_file=Path(__file__).with_name("prior_aliases.npz")
    with np.load(prior_file) as z:
        prior=np.concatenate([z[k] for k in z.files])
        assert len(prior)==22800 and len(np.unique(prior))==22800
    assert digest(args.ordinary)==ORDINARY
    proto=dict(seed=SEED,roles=ROLES,previous_fresh_aliases=len(prior),previous_sha256=digest(prior_file),
        ordinary_sha256=ORDINARY,model_selection="two-seed expanded and one-seed expanded head each trained on fresh fit. Blend probabilities in fixed grid 0,.25,.5,.75,1; select using harmonic on selection. Compare each against frozen ordinary and each other.",
        primary="two-seed challenger vs frozen ordinary on blind; reproduce direction on separate replication",
        secondary="two-seed vs one-seed matched votes + ranker",scores="official-mix H, NDCG@50, Recall@50, correct added/displaced and paired intervals",
        candidate_depth=64,boost_rounds=100,acceptance="Upper/lower uncertainty reported, primary has to improve both reporting panels",
        root_model_training="nnlib.prep removes archived heldout aliases before estimating counts and sampling train playlists. Native early stopping uses prefixes of first 10000 rows only. Ordinary fit is a subset of the excluded previous fresh aliases.")
    (out/"protocol.json").write_text(json.dumps(proto,indent=2))
    proc=args.root/"proc"
    with np.load(proc/"holdout.npz") as z:
        h={k:z[k] for k in z.files}
    aliases=h["pl"]
    assert len(np.unique(aliases))==len(aliases)==110000
    ptr=np.load(proc/"train_indptr.npy",mmap_mode="r")
    ix=np.load(proc/"train_indices.npy",mmap_mode="r")
    names=pq.read_table(proc/"train_meta.parquet",columns=["title"]).column(0).to_pylist()
    has=np.array([bool(names[j]) for j in aliases])
    lengths=np.diff(ptr)[aliases]
    unseen=~np.isin(aliases,prior)
    rng=np.random.default_rng(SEED)
    groups=[];rows=[];scenes=[];seeds=[];truth=[];titles=[]
    for role,lo,hi,n in ROLES:
        stage=scenario_roster(n)
        rng.shuffle(stage)
        eligible=unseen & (np.arange(len(aliases))>=lo) & (np.arange(len(aliases))<hi)
        pools=[iter(rng.permutation(np.flatnonzero(eligible & (lengths>K[s]) & ((~TITLE[s])|has) & (h["scenario"]!=s)))) for s in range(6)]
        used=set()
        for sc in stage:
            for r in pools[sc]:
                if r in used:
                    continue
                a=aliases[r];songs=ix[ptr[a]:ptr[a+1]]
                obs=songs[np.sort(rng.choice(len(songs),25,replace=False))] if sc==5 else songs[:K[sc]]
                target=np.setdiff1d(songs,obs)
                if not len(target):
                    continue
                used.add(r);rows.append(r);scenes.append(sc);seeds.append(obs);truth.append(target)
                titles.append(names[a] if TITLE[sc] else None);groups.append(role)
                break
            else:
                raise ValueError("Fresh identities exhausted "+role)
    rows=np.asarray(rows); visible=np.full((len(rows),25),-1,np.int32); groups=np.array(groups);scenes=np.array(scenes)
    assert not np.intersect1d(aliases[rows],prior).size and len(np.unique(aliases[rows]))==len(rows)
    assert not np.any(scenes==h["scenario"][rows])
    for i,v in enumerate(seeds): visible[i,:len(v)]=v
    np.savez_compressed(out/"visible.npz",rows=rows,aliases=aliases[rows],scenario=scenes,seeds=visible,role=groups)
    for name,mask in (("tuning",np.isin(groups,["fit","select"])),("sealed",np.isin(groups,["blind","replication"]))):
        yt=[truth[j] for j in np.flatnonzero(mask)]
        np.savez_compressed(out/(name+".npz"),rows=rows[mask],hid_ptr=np.r_[0,np.cumsum(list(map(len,yt)))],hid_idx=np.concatenate(yt))
    audit=dict(protocol_sha256=digest(out/"protocol.json"),visible_sha256=digest(out/"visible.npz"),sealed_sha256=digest(out/"sealed.npz"),tuning_sha256=digest(out/"tuning.npz"),
        roles={s:np.bincount(scenes[groups==s],minlength=6).tolist() for s,*_ in ROLES},previous_overlap=0,
        excluded_donors=len(aliases),fit_alias_digest=hashlib.sha256(np.sort(aliases).astype("<i8").tobytes()).hexdigest())
    (out/"roster.json").write_text(json.dumps(audit,indent=2)); print("Cohort committed",audit,flush=True)
    native(SimpleNamespace(root=args.root,out=out,queries_only=False),visible,titles,h,names)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True);p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--ordinary",type=Path,required=True)
    main(p.parse_args())
