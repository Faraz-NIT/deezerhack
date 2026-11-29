"""Freeze residual rankings from visible inputs, without access to report labels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ARMS = ("pair", "single")
SIZES = [702,682,710,722,3500,684]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fuse(strong, ordinary, arm):
    items, inv = np.unique(np.r_[strong, ordinary, arm], return_inverse=True)
    ranks = np.full((3,len(items)),55,dtype=np.int16)
    ranks[np.arange(3)[:,None], inv.reshape(3,50)] = np.arange(1,51)
    # Twice the priority is an exact integer for every possible rank tuple.
    priority = -2*ranks[0] + ranks[1]-ranks[2]
    order = np.lexsort((items,ranks[0],-priority))
    return items[order[:50]]


def reference(strong, ordinary, arm):
    maps=[{int(x):j for j,x in enumerate(seq,1)} for seq in (strong,ordinary,arm)]
    def ordering(k):
        s,b,a=(m.get(k,55) for m in maps)
        return s-.5*(b-a),s,k
    return sorted(set().union(*maps),key=ordering)[:50]


def main(run):
    parent=json.loads((run/"lock.json").read_text())
    roster=json.loads((run/"roster.json").read_text())
    in_files=("blind_ranks.npz","visible.npz","roster.json","protocol.json")
    for k in in_files:assert parent["artifacts"][k]==sha(run/k),k
    with np.load(run/"blind_ranks.npz") as z:
        assert set(z.files)=={"ordinary","equal_blend","rows","aliases","pair","single"}
        matrix=dict(z)
    with np.load(run/"visible.npz") as z:
        for k in ("rows","aliases"):np.testing.assert_array_equal(z[k],matrix[k])
        np.testing.assert_array_equal(np.bincount(z["scenario"],minlength=6),SIZES)
        visible=z["seeds"]
    assert len(np.unique(matrix["rows"]))==len(np.unique(matrix["aliases"]))==7000
    for name in ("ordinary","equal_blend",*ARMS):
        arr=matrix[name]
        assert arr.shape==(7000,50) and arr.dtype.kind in "iu"
        assert arr.min()>=0 and arr.max()<8249131 and not (np.diff(np.sort(arr,axis=1),axis=1)==0).any()
    out=run/"supplement"
    out.mkdir(exist_ok=True)
    if (out/"lock.json").exists():
        old=json.loads((out/"lock.json").read_text())
        assert old["recipe"]==sha(HERE/"protocol.json") and old["sources"]["freeze.py"]==sha(HERE/"freeze.py")
        assert old["parent_lock"]==sha(run/"lock.json") and old["ranks"]==sha(out/"ranks.npz")
        print("Existing supplemental lock verified",sha(out/"lock.json"),flush=True)
        return
    result={k:matrix[k] for k in ("rows","aliases")}
    checks={}
    base=matrix["equal_blend"]
    for arm in ARMS:
        rows=[]
        for s,b,a,seed in zip(base,matrix["ordinary"],matrix[arm],visible,strict=True):
            new=fuse(s,b,a)
            np.testing.assert_array_equal(new,reference(s,b,a))
            assert not np.isin(new,seed[seed>=0]).any()
            if np.array_equal(b,a): np.testing.assert_array_equal(new,s)
            rows.append(new)
        key=arm+"_residual"
        output=np.stack(rows).astype(np.int32)
        result[key]=output
        checks[key]={"events_with_changed_order":int(np.any(output!=base,axis=1).sum()),
                     "events_with_changed_membership":int(np.any(np.sort(output,axis=1)!=np.sort(base,axis=1),axis=1).sum()),
                     "rank_cells_checked_with_independent_sort":int(output.size)}
    temp=out/"ranks.part.npz"
    np.savez_compressed(temp,**result)
    temp.replace(out/"ranks.npz")
    lock={"recipe":sha(HERE/"protocol.json"),"sources":{"freeze.py":sha(HERE/"freeze.py")},
          "parent_lock":sha(run/"lock.json"),"inputs":{k:parent["artifacts"][k] for k in in_files},
          "parent_raw_rank_files":{k:parent["artifacts"][k] for k in ("pair_ranks.npz","stronger/ranks.npz")},
          "ranks":sha(out/"ranks.npz"),"sealed_digest_as_recorded_in_prior_roster":roster["sealed"],
          "identity_count":7000,"visible_diagnostics":checks}
    temp=out/"lock.part.json"
    temp.write_text(json.dumps(lock,indent=2));temp.replace(out/"lock.json")
    print("SUPPLEMENTAL RANKS FROZEN",sha(out/"lock.json"),lock["ranks"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("run",type=Path)
    main(cli.parse_args().run)
