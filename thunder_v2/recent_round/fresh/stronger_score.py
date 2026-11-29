"""Compare the archived ALS/artist blend against the trained models on identical reporting rows."""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluate import W, compare, harmonic, obs, sha


def main(dest):
    d=dest/"stronger"
    with np.load(d/"ranks.npz") as f: blend=dict(f)
    with np.load(dest/"blind_ranks.npz") as f: trained=dict(f)
    with np.load(dest/"visible.npz") as f:
        ix=np.flatnonzero(np.isin(f["role"],["blind","replication"]))
        roles,scene,seen=(f[k][ix] for k in ("role","scenario","seeds"))
        assert np.array_equal(f["aliases"][ix],trained["aliases"])
    assert np.array_equal(blend["rows"],trained["rows"]) and np.array_equal(blend["aliases"],trained["aliases"])
    assert np.array_equal(blend["ordinary"],trained["ordinary"]), "Archived ordinary top50 diverged between candidate representations"
    with np.load(dest/"sealed.npz") as f:
        assert np.array_equal(f["rows"],blend["rows"])
        ptr,items=f["hid_ptr"],f["hid_idx"]
    gold=[items[a:b] for a,b in zip(ptr,ptr[1:])]
    ranks={k:blend[k] for k in ("ordinary","combined","equal_blend")}
    ranks.update({k:trained[k] for k in ("pair","single")})
    values={k:obs(r,gold,seen) for k,r in ranks.items()}
    result={"rows_verified_identical":len(seen),"ordinary_rank_cells_verified":int(blend["ordinary"].size),
            "stronger_ranks_sha256":sha(d/"ranks.npz"),"main_ranks_sha256":sha(dest/"blind_ranks.npz")}
    for role in ("blind","replication"):
        rows=np.flatnonzero(roles==role); s=scene[rows]
        scores={};comparisons={}
        for k,v in values.items():
            mix=W@np.stack([v[rows][s==c].mean(0) for c in range(6)])
            scores[k]={"harmonic":float(harmonic(mix)),"ndcg":mix[0],"recall":mix[1]}
        for m,b in (("equal_blend","ordinary"),("pair","equal_blend"),("single","equal_blend"),("combined","ordinary")):
            comparisons[m+"_vs_"+b]=compare(ranks[m],ranks[b],gold,rows,values[m],values[b],s)
        result[role]={"scores":scores,"comparisons":comparisons}
    (d/"metrics.json").write_text(json.dumps(result,indent=2))
    for role in ("blind","replication"):print(role,result[role]["scores"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("run",type=Path)
    main(p.parse_args().run)
