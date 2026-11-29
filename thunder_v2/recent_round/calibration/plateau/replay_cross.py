"""Replay the released cross-attention run using its original cached validation corrections."""

import json
from pathlib import Path
import sys

import numpy as np


root = Path.home() / "dz"
research = root / "experiment_parallel/research_next"
branch = research / "cross_transfer"
sys.path[:0] = [str(branch), str(research / "scenario"), str(root/"experiment_parallel")]
from transfer_cross_attention import Corrections, Ensemble, NEAR_DEV, NEIGHBOR, RECIPE, VAL, collection, scored


reference = json.loads((root / RECIPE).read_text())
released = json.loads((branch / "run/metrics.json").read_text())
assert released["submission_sha256"] == "29733697faf7e5f8bfb3d3bec30a2e03d1f7ab54b52c9c2e765e1c8a7a702ed2"
assert (branch / "correction_cache/validation.npz").exists()
e = Ensemble(root, reference["challenger"], 2)
c = Corrections(root, branch / "correction_cache")
with np.load(root / NEIGHBOR / "near_duplicate_expanded_shortlists.npz") as z:
    assert np.array_equal(z["rows"], np.r_[NEAR_DEV, VAL])
    near = [z[k][-len(VAL):] for k in ("ids","scores","confidence","exact")]
(base, cand), _ = collection(e,near,c,VAL,(0.,released["weight"]),reference["selected_weight"],
                             original=True,labelled=True)
for key,arr in (("incumbent",base),("transferred",cand)):
    got = scored(e.base, VAL, arr)["overall"]["score"]
    print(key,got,flush=True)
    assert abs(got-released["validation"][key]["overall"]["score"]) < 1e-12
np.savez_compressed(Path(__file__).resolve().parent/"cross_fixed.npz",rows=VAL,top50=cand)
