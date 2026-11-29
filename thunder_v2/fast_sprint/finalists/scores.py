"""Compare frozen joint-tower and paired-taste scores before playlist-neighbor fusion."""
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from bag_wider_interest import select_rows
from directional_sequence_control import export, read_panel, score, validate_lists
from evaluate_retrained_towers import correction
from export_tower_family_ranks import build
from item_effect_rerank import rerank
from near_duplicate_retrieval import rank_candidates
from retrain_residual_towers import Model


ROOT = Path.home()/"dz"
TMP = Path("/dev/shm")
NATIVE = TMP/"deezer_native_sl001_round13_heads"
TASTE = TMP/"deezer_native_cutoff_pairs/r16"
CHECKPOINT = ROOT/"experiment_parallel/research_next/arch_towers/fit"
FILES = {"development":"development_60000_65000", "fixed":"validation", "reserve":"reserve_65000_70000",
         "separate":"development_70000_80000", "test":"test"}
ARMS = {"equal_mix":(.5,.5),"taste_heavy":(.75,.25),"add_both":(1.,1.)}
OUT = Path("scores_run")


def digest(a):
    return sha256(np.ascontiguousarray(a, dtype="<i4").tobytes()).hexdigest()


def run_panel(part, model, expected, gallery):
    file = (TMP/"deezer_native_aligned_reserve_r13" if part=="reserve" else NATIVE)/(FILES[part]+".npz")
    native = read_panel(file)
    if part=="test" and not (TASTE/"test_head.npz").exists():
        from length_utility import read
        taste = read(SimpleNamespace(root=ROOT,parent=NATIVE,reserve=file,heads=TASTE,r16=TMP/"dz-paired-taste-r16/results"),"test")
    else:
        with np.load(TASTE/(part+"_head.npz")) as z:
            taste = {k:z[k] for k in ("rows","ids","scores","final_ids")}
    assert np.array_equal(native["rows"],taste["rows"])
    query = np.load(ROOT/("nn/out_v2/q_test.npy" if part=="test" else "nn/out_v2/q_holdout.npy"),mmap_mode="r")
    if part=="separate":
        keys=np.unique(native["ids"])
        gallery=build(SimpleNamespace(root=ROOT,fit=CHECKPOINT),np.union1d([0],keys[keys>=0]))
    # Reproduce the release's query batches before taking a reporting slice.
    delta = correction(native,{"joint":model},gallery,query)["joint"]
    if part in ("development","separate"):
        lo, hi = (63500,65000) if part=="development" else (77000,80000)
        select = (native["rows"]>=lo)&(native["rows"]<hi)
        taste = {k:v[select] for k,v in taste.items()}
        delta = delta[select]
        native = select_rows(native,lo,hi)
    joint = rerank(native,delta,.0125)
    if part in expected:
        assert digest(taste["final_ids"])==expected[part]["r16"], (part,"R16")
        if digest(joint)!=expected[part]["joint"]:
            filename = "validation" if part=="fixed" else part
            with np.load(TMP/"deezer_arch_family_ranks/towers"/(filename+".npz")) as z:
                ref=z["top50"][np.searchsorted(z["rows"], native["rows"])]
            print(part,"joint replay cells differing",int((ref!=joint).sum()),"of",joint.size,
                  "archive matches release",digest(ref)==expected[part]["joint"],flush=True)
            raise ValueError("Checkpoint replay differs from release")
    verify_taste = np.empty_like(joint)
    verify_joint = np.empty_like(joint)
    blends = {k:np.empty_like(joint) for k in ARMS}
    for i,n in enumerate(native["lengths"]):
        ids = native["ids"][i,:n]
        raw = native["scores"][i,:n]
        jj = taste["ids"][i,:n].argsort()
        pos = jj[np.searchsorted(taste["ids"][i,:n][jj],ids)]
        np.testing.assert_array_equal(taste["ids"][i,:n][pos],ids)
        paired = taste["scores"][i,:n][pos]
        adjusted = raw + .0125*max(1e-5,raw[0]-raw[49])*delta[i,:n]
        def render(v):
            perm = np.argsort(-v,kind="stable")
            if native["near_weights"][i]:
                valid = native["near_ids"][i]>=0
                return rank_candidates(ids[perm],v[perm],native["near_ids"][i,valid],
                                       native["near_scores"][i,valid],[native["near_weights"][i]])[0][:50]
            return ids[perm[:50]]
        verify_taste[i], verify_joint[i] = render(paired),render(adjusted)
        for name,(wt,wj) in ARMS.items():
            blends[name][i] = render(raw + wt*(paired-raw) + wj*(adjusted-raw))
    np.testing.assert_array_equal(verify_taste,taste["final_ids"])
    np.testing.assert_array_equal(verify_joint,joint)
    systems = {"r16":verify_taste,"joint":verify_joint,**blends}
    for top in systems.values():
        validate_lists(native,top)
    np.savez_compressed(OUT/(part+"_ranks.npz"),rows=native["rows"],**systems)
    if part=="test":
        return native,systems
    measures = {k:score(native,v)["overall"] for k,v in systems.items()}
    print(part, {k:v["score"] for k,v in measures.items()},flush=True)
    return measures


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    expected = json.loads(Path("score_reference.json").read_text())
    ck = CHECKPOINT/"joint.pt"
    assert sha256(ck.read_bytes()).hexdigest()=="e6191fd9aa750fca6e0664df416068249cf3232e6c7f1619387e3062659a4519"
    model = Model("joint")
    model.load_state_dict(torch.load(ck,map_location="cpu",weights_only=True)["state"])
    model = model.cuda().eval()
    # The archived release projected the union of all four candidate rosters in
    # fixed batches. Preserve that layout, including the final partial batch.
    keys=[np.array([0],np.int32)]
    for k in ("development","fixed","reserve","test"):
        folder = TMP/"deezer_native_aligned_reserve_r13" if k=="reserve" else NATIVE
        with np.load(folder/(FILES[k]+".npz")) as z:
            track=np.unique(z["ids"])
            keys.append(track[track>=0])
    gallery=build(SimpleNamespace(root=ROOT,fit=CHECKPOINT),np.unique(np.concatenate(keys)))
    report = {}
    for part in ("development","fixed","reserve","separate"):
        report[part] = run_panel(part,model,expected,gallery)
        (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    # Choose the simple half-and-half mix if replicable; the other two arms are controls.
    if all(v["equal_mix"]["score"]>v["r16"]["score"] for v in report.values()):
        native, systems = run_panel("test",model,expected,gallery)
        export(ROOT,OUT/"submission_score_mix.csv",native,systems["equal_mix"])


if __name__=="__main__":
    main()
