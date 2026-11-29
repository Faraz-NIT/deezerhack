"""Audit exported R16 ranks, hidden hits, score, and paired uncertainty locally."""

import json
from pathlib import Path

import numpy as np


def audit(folder, archive):
    official = json.loads((folder/"metrics.json").read_text())
    disc = 1/np.log2(2+np.arange(50))
    mix = np.array([702,682,710,722,3500,684])/7000
    result = {}
    for name in ("confirmation","fixed","reserve"):
        with np.load(folder/(name+"_ranks.npz")) as z:
            row = z["rows"]
            ranks = {k:z[k] for k in z.files if k!="rows"}
        with np.load(folder.parents[2]/"recsys25/semantic"/(name+"_ranks.npz")) as z:
            np.testing.assert_array_equal(z["rows"],row)
            np.testing.assert_array_equal(z["parent"],ranks["parent"])
        scene = archive["scenario"][row]
        values = np.empty((len(row),len(ranks),2))
        hits = np.zeros((len(ranks),2),int)
        for i,r in enumerate(row):
            gold = set(archive["hid_idx"][slice(*archive["hid_ptr"][r:r+2])])
            seeds = set(archive["seed_idx"][slice(*archive["seed_ptr"][r:r+2])])
            parent = set(ranks["parent"][i])
            for j,pred in enumerate(ranks.values()):
                items = set(pred[i])
                assert len(items)==50 and not items&seeds and min(items)>=0 and max(items)<8249131
                flags = np.array([v in gold for v in pred[i]])
                values[i,j]=[flags@disc / disc[:min(len(gold),50)].sum(),sum(flags)/len(gold)]
                hits[j]+=[len((items-parent)&gold),len((parent-items)&gold)]
        rng = np.random.default_rng(47712)
        averaged = np.zeros((len(ranks),2))
        boot = np.zeros((1000,len(ranks),2))
        for s,w in enumerate(mix):
            v=values[scene==s]
            averaged+=w*v.mean(axis=0)
            for i in range(0,len(boot),50):
                boot[i:i+50]+=w*v[rng.integers(len(v),size=(50,len(v)))].mean(axis=1)
        h=2*averaged.prod(-1)/averaged.sum(-1)
        bh=2*boot.prod(-1)/boot.sum(-1)
        out={}
        for i,k in enumerate(ranks):
            ref=official[name][k]
            np.testing.assert_allclose(h[i],ref["harmonic"],rtol=0,atol=1e-12)
            np.testing.assert_array_equal(hits[i],[ref["gained"],ref["displaced"]])
            out[k]=dict(harmonic=h[i],gained=int(hits[i,0]),displaced=int(hits[i,1]),
                        paired95=np.quantile(bh[:,i]-bh[:,0],[.025,.975]).tolist())
        result[name]=out
    (folder/"audit.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    here=Path(__file__).resolve().parent
    with np.load(here.parents[1]/"dz/proc/holdout.npz") as f:
        labels=dict(f)
    for trial in ("run","augmentation"):
        audit(here/trial,labels)
