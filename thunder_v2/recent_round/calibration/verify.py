"""Independently verify locked rank distributions, swaps and official metrics."""

import argparse
import json
from pathlib import Path

import numpy as np


def verify(where):
    truth_path = Path(__file__).resolve().parents[2] / "dz/proc/holdout.npz"
    with np.load(truth_path) as z:
        p,y,sp,sy,scene = [z[k] for k in ("hid_ptr","hid_idx","seed_ptr","seed_idx","scenario")]
    weights = np.array([702,682,710,722,3500,684]) / 7000
    disc = np.log2(2 + np.arange(50)) ** -1
    expected = json.loads((where/"metrics.json").read_text())
    report={}
    for scope in ("confirmation","fixed","reserve"):
        with np.load(where/(scope+"_ranks.npz")) as z:
            rows = z["rows"]
            base = z["parent"]
            keys = [k for k in z.files if k.endswith("locked")]
            recovered={}
            for k in keys:
                cand=z[k]
                measures=np.zeros((len(rows),2))
                gained=lost=0
                for i,r in enumerate(rows):
                    truth=set(y[p[r]:p[r+1]])
                    seeds=set(sy[sp[r]:sp[r+1]])
                    final=set(cand[i])
                    native=set(base[i])
                    assert len(final)==50 and not final.intersection(seeds)
                    assert min(final)>=0 and max(final)<8249131
                    gained+=len((final-native)&truth)
                    lost+=len((native-final)&truth)
                    rel=[v in truth for v in cand[i]]
                    measures[i]=[np.dot(disc,rel)/disc[:min(50,len(truth))].sum(),sum(rel)/len(truth)]
                n,rec=sum(w*measures[scene[rows]==s].mean(0) for s,w in enumerate(weights))
                h=2*n*rec/(n+rec)
                entry=expected[scope][k]
                assert abs(h-entry["score"])<1e-12 and gained==entry["correct_added"] and lost==entry["correct_displaced"]
                recovered[k]=dict(harmonic=h, gained=gained, lost=lost)
            report[scope]=recovered
    (where/"verified.json").write_text(json.dumps(report,indent=2))
    print(where,report)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path,nargs="?",default=Path(__file__).resolve().parent)
    verify(p.parse_args().directory)
