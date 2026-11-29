"""Apply the exact cross release to reserve, authenticating the OOF correction cache."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np


root=Path.home()/"dz"
tmp=Path("/dev/shm")
research=root/"experiment_parallel/research_next"
branch=research/"cross_transfer"
sys.path[:0]=[str(branch),str(research/"scenario"),str(root/"experiment_parallel")]
from transfer_cross_attention import CHECKPOINT, Ensemble, RECIPE, collection, scored, slate


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


class LocalRows:
    def __init__(self,arr,start):
        self.arr,self.start=arr,start

    def __getitem__(self,row):
        idx=np.asarray(row)-self.start
        if np.any(idx<0) or np.any(idx>=len(self.arr)):
            raise IndexError(row)
        return self.arr[idx]


class ReadAligned:
    def __init__(self,ids,corr,rows):
        self.ids,self.corr,self.rows=ids,corr,rows

    def read(self,ensemble,rows,**kwargs):
        assert np.array_equal(rows,self.rows) and kwargs["original"]
        return self.ids,self.corr


rows=np.arange(65000,70000)
reference=json.loads((root/RECIPE).read_text())
released=json.loads((branch/"run/metrics.json").read_text())
assert released["submission_sha256"]=="29733697faf7e5f8bfb3d3bec30a2e03d1f7ab54b52c9c2e765e1c8a7a702ed2"
checkpoint=sha(root/CHECKPOINT)
src=tmp/"deezer_residual_anchor_65000_70000.npz"
e=Ensemble(root,reference["challenger"],2)
with np.load(src) as z:
    assert np.array_equal(z["rows"],rows)
    for store in [e.base,e.alt]:
        store.winning_ids=LocalRows(z["ids"],rows[0])
        store.winning_scores=LocalRows(z["scores"],rows[0])
head=research/"interest_width_heads/reserve_65000_70000.npz"
with np.load(head) as z:
    assert np.array_equal(z["rows"],rows)
    near=[z[k] for k in ("near_ids","near_scores","near_confidence","near_exact")]
# The corrected replay script creates this cache after wiring the released Xenc model
# to the reserve. Historical development-derived correction caches are ineligible.
valid=[]
for f in sorted(tmp.rglob("residual_development.npz")):
    with np.load(f) as z:
        if set(("rows","ids","correction","checkpoint")).issubset(z.files) and np.array_equal(z["rows"],rows) and str(z["checkpoint"])==checkpoint:
            valid.append(f)
if not valid:
    raise ValueError("Released-model, reserve-aligned residual_development.npz is unavailable")
with np.load(valid[0]) as z:
    old,delta=z["ids"],z["correction"]
assert np.isfinite(delta).all()
for path in valid[1:]:
    with np.load(path) as z:
        if not np.array_equal(old,z["ids"]) or not np.array_equal(delta,z["correction"]):
            raise ValueError("Two reserve-aligned corrections differ")
for lo in range(0,len(rows),250):
    batch=rows[lo:lo+250]
    generated=slate(e.base,e.old,batch,old.shape[1],original=True,labelled=False)[1]
    if not np.array_equal(generated,old[lo:lo+len(batch)]):
        raise ValueError("Correction candidate order differs from the released input")
print("Verified all 5,000 correction inputs",valid[0],flush=True)
out,_=collection(e,near,ReadAligned(old,delta,rows),rows,(released["weight"],),
                reference["selected_weight"],original=True,labelled=True)
score=scored(e.base,rows,out[0])["overall"]
dest=Path(__file__).resolve().parent
np.savez_compressed(dest/"cross_reserve.npz",rows=rows,top50=out[0])
report={"submission_sha256":released["submission_sha256"],"anchor_sha256":sha(src),
        "checkpoint_sha256":checkpoint,"reserve_sparse_input_sha256":sha(head),
        "corrections_sha256":sha(valid[0]),"corrections_source":str(valid[0]),
        "correction_candidate_rows_verified":len(rows),"weight":released["weight"],"score":score,
        "output_sha256":sha(dest/"cross_reserve.npz")}
(dest/"cross_reserve_provenance.json").write_text(json.dumps(report,indent=2))
print(score,flush=True)
