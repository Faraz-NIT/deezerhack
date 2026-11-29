"""Check the reporting identities and predictions using the original independent holdout copy."""
import hashlib
import json
from pathlib import Path

import numpy as np


DIR=Path(__file__).resolve().parent
ROOT=DIR.parents[1]
RUN=DIR/"run"
OLD=ROOT/"dz/proc/holdout.npz"
W=np.array([702,682,710,722,3500,684])/7000
D=1/np.log2(2+np.arange(50))


def main():
    with np.load(OLD) as z:original=dict(z)
    with np.load(DIR/"prior_aliases.npz") as z:
        prior=np.concatenate([z[k] for k in z.files])
    with np.load(RUN/"visible.npz") as z:visible=dict(z)
    with np.load(RUN/"sealed.npz") as z:gold=dict(z)
    with np.load(RUN/"blind_ranks.npz") as z:preds=dict(z)
    metrics=json.loads((RUN/"metrics.json").read_text())
    stronger_dir=RUN/"stronger"
    stronger_metrics={}
    if (stronger_dir/"metrics.json").exists():
        stronger_metrics=json.loads((stronger_dir/"metrics.json").read_text())
        with np.load(stronger_dir/"ranks.npz") as z:
            for name in ("rows","aliases","ordinary"):
                assert np.array_equal(z[name],preds[name])
            preds.update({k:z[k] for k in ("combined","equal_blend")})
        recipe=json.loads((stronger_dir/"protocol.json").read_text())
        for k,path in (("ordinary",ROOT/"public_recall_resume/ordinary.ubj"),
                       ("combined",ROOT/"public_recall_resume/combined/combined.ubj"),
                       ("artist",ROOT/"artist_album_choice/artist_album.ubj")):
            assert hashlib.sha256(path.read_bytes()).hexdigest()==recipe["models"][k]
    donor=json.loads((RUN/"features_provenance.json").read_text())
    known=original["pl"]; assert len(np.unique(known))==len(known)==110000
    if stronger_metrics:
        with np.load(ROOT/"artist_album_choice/rosters.npz") as z:
            assert all(not len(np.intersect1d(z[k],known)) for k in z.files)
    assert np.array_equal(visible["aliases"],known[visible["rows"]])
    assert len(np.unique(visible["aliases"]))==len(visible["aliases"])==10500
    assert not np.intersect1d(visible["aliases"],prior).size
    assert not np.any(visible["scenario"]==original["scenario"][visible["rows"]])
    assert donor["heldout_digest"]==hashlib.sha256(np.sort(known).astype("<i8").tobytes()).hexdigest()
    roster_size=donor["donors"]+len(known)
    complement=np.setdiff1d(np.arange(roster_size),known)
    assert donor["donors_digest"]==hashlib.sha256(complement.astype("<i8").tobytes()).hexdigest()
    at=np.flatnonzero(np.isin(visible["role"],["blind","replication"]))
    rows=visible["rows"][at]
    assert np.array_equal(rows,gold["rows"]) and np.array_equal(rows,preds["rows"])
    assert np.array_equal(known[rows],preds["aliases"])
    methods=[k for k in preds if k not in ("rows","aliases")]
    truth=[];sc=visible["scenario"][at]
    for j,r in enumerate(rows):
        lo,hi=original["seed_ptr"][r:r+2];s0=original["seed_idx"][lo:hi]
        lo,hi=original["hid_ptr"][r:r+2];y0=original["hid_idx"][lo:hi]
        seed=visible["seeds"][at[j]];seed=seed[seed>=0]
        assert len(seed)==[0,1,5,10,10,25][sc[j]]
        lo,hi=gold["hid_ptr"][j:j+2];y=gold["hid_idx"][lo:hi]
        assert not set(y)&set(seed) and set(y)|set(seed)==set(y0)|set(s0)
        truth.append(set(y))
        for m in methods:
            slate=preds[m][j]
            assert len(set(slate))==50 and min(slate)>=0 and max(slate)<8249131 and not set(slate)&set(seed)
    report={}
    for role in ("blind","replication"):
        ix=np.flatnonzero(visible["role"][at]==role); report[role]={}
        for m in methods:
            vals=[]; add=lose=0
            for j in ix:
                song=preds[m][j]; parent=preds["ordinary"][j];g=truth[j]
                hit=np.array([s in g for s in song])
                vals.append([sum(hit*D)/D[:min(50,len(g))].sum(),sum(hit)/len(g)])
                add+=len((set(song)-set(parent))&g);lose+=len((set(parent)-set(song))&g)
            v=np.array(vals)
            n,r=sum(w*v[sc[ix]==s].mean(0) for s,w in enumerate(W))
            harmonic=float(2*n*r/(n+r))
            result=stronger_metrics if m in ("combined","equal_blend") else metrics
            assert abs(harmonic-result[role]["scores"][m]["harmonic"])<1e-12
            if m!="ordinary":
                old=result[role]["comparisons"][m+"_vs_ordinary"]
                assert (add,lose)==(old["added"],old["displaced"])
            report[role][m]={"harmonic":harmonic,"correct_added":add,"correct_displaced":lose}
    out={"raw_source":str(OLD.relative_to(ROOT)),"prior_excluded":len(prior),
         "fresh_unique_identities":len(visible["rows"]),"complete_song_sets_verified":len(rows),
         "donor_gallery_complement_verified":len(complement),"scores":report}
    (RUN/"independent_audit.json").write_text(json.dumps(out,indent=2))
    print(out)


if __name__=="__main__":
    main()
