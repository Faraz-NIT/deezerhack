"""Transfer song-level ranking residuals from disjoint masked development playlists."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import normalize

from router import ROOT, HERE, avg, metrics_per_row
sys.path.insert(0, str(ROOT / "recsys25"))
from consensus import evaluate


OUT = HERE / "neighborhood"
STRENGTH = (0., .04, .12, .35, 1.)
NEIGHBORS = 16


def history(h, name, r):
    return np.unique(h[name+"_idx"][h[name+"_ptr"][r]:h[name+"_ptr"][r+1]])


def input_matrix(rows, ranks, h, dictionary, idf):
    ind, val, ptr = [], [], [0]
    rankw = 1 / np.sqrt(np.arange(1,51)+4)
    for i,r in enumerate(rows):
        seeds = history(h,"seed",r)
        ids = np.r_[ranks[i],seeds]
        w = np.r_[rankw,np.ones(len(seeds))*.8]
        pos = np.searchsorted(dictionary,ids).clip(max=len(dictionary)-1)
        found = dictionary[pos] == ids
        ind.extend(pos[found])
        val.extend(w[found]*idf[pos[found]])
        ptr.append(len(val))
    x = sparse.csr_matrix((np.asarray(val,np.float32),ind,ptr),shape=(len(rows),len(dictionary)))
    return normalize(x)


def fit(h):
    with np.load(ROOT/"native_cutoff_pairs/r16/separate_ranks.npz") as z:
        rows, top = z["rows"], z["parent"]
    assert np.array_equal(rows,np.arange(70000,80000))
    seeds = [history(h,"seed",r) for r in rows]
    hidden = [history(h,"hid",r) for r in rows]
    dictionary, df = np.unique(np.r_[top.ravel(),*seeds], return_counts=True)
    idf = np.log1p(len(rows)/(1+df)).clip(1,5)**.5
    features = input_matrix(rows,top,h,dictionary,idf)
    hit = np.stack([np.isin(tt,yy) for tt,yy in zip(top,hidden)])
    sc = h["scenario"][rows]
    probs = []
    for s in range(6):
        ids = sc == s
        p = (hit[ids].sum(0)+10*hit.mean(0))/(ids.sum()+10)
        p = IsotonicRegression(increasing=False).fit_transform(np.arange(50), p)
        probs.append(p + np.linspace(1e-6,0,50))
    probs = np.asarray(probs)
    # Each column is a real song. Hidden tracks missing from the metadata catalog are ineligible.
    cats = np.unique(np.r_[top.ravel(),*hidden])
    cats = cats[(cats>=0)&(cats<8249131)]
    fi = np.searchsorted(cats,top)
    known = sparse.csr_matrix((probs[sc].ravel(),fi.ravel(),np.arange(0,top.size+1,50)),shape=(len(rows),len(cats)))
    elig = [a[(a>=0)&(a<8249131)] for a in hidden]
    positive = sparse.csr_matrix((np.ones(sum(map(len,elig)),np.float32),np.searchsorted(cats,np.concatenate(elig)),
                                 np.r_[0,np.cumsum(list(map(len,elig)))]),shape=known.shape)
    rng=np.random.default_rng(7102)
    shuffled=np.arange(len(rows))
    for s in range(6):
        idx=np.flatnonzero(sc==s)
        shuffled[idx]=rng.permutation(idx)
    return rows, dictionary, idf, features, cats, positive, known, probs, shuffled


def neighborhood(gallery,query):
    src,weight,ptr=[],[],[0]
    for i in range(0,query.shape[0],128):
        sims=(query[i:i+128] @ gallery.T).toarray()
        idx=np.argpartition(-sims, NEIGHBORS-1, axis=1)[:,:NEIGHBORS]
        for row,n in zip(sims,idx):
            n=n[row[n]>0]
            # Uniform aggregation within the top cosine neighbors.
            src.extend(n)
            weight.extend(np.ones(len(n))/max(1,len(n)))
            ptr.append(len(src))
    return sparse.csr_matrix((np.asarray(weight,np.float32),src,ptr),shape=(query.shape[0],gallery.shape[0]))


def rank(candidates,prior,gain,alpha):
    # First 50 candidates are the original ordered head. Stable ties retain R16 priority.
    return candidates[np.argsort(-(prior + alpha*gain),kind="stable")[:50]]


def table(rows, base, h, mem):
    fitrows, dic,idf,feat,cats,pos,known,prior,shuffle=mem
    assert not np.intersect1d(rows,fitrows).size
    x=input_matrix(rows,base,h,dic,idf)
    pop=neighborhood(feat,x)
    modes = ("residual","ordinary","shuffled")
    tables={m:[] for m in modes}
    for start in range(0,len(rows),256):
        part=pop[start:start+256]
        observed=part@pos
        expect=part@known
        shuffled=part@(pos[shuffle]-known[shuffle])
        difference=observed-expect
        for j,r in enumerate(rows[start:start+256]):
            at=start+j
            native=base[at]
            seeds=history(h,"seed",r)
            pr=prior[h["scenario"][r]]
            for m,mat in zip(modes,(difference,observed,shuffled)):
                idx=mat.indices[mat.indptr[j]:mat.indptr[j+1]]
                val=mat.data[mat.indptr[j]:mat.indptr[j+1]]
                order=np.argsort(idx)
                ids,delta=cats[idx[order]],val[order]
                posn=np.searchsorted(ids,native).clip(max=max(0,len(ids)-1))
                if len(ids):
                    pref=np.where(ids[posn]==native,delta[posn],0.)
                else:
                    pref=np.zeros(50)
                ok=(delta>0)&~np.isin(ids,np.r_[native,seeds])
                inds=np.flatnonzero(ok)
                # Large candidate source; only its top 24 can join the native list.
                shortlist=inds[np.lexsort((ids[inds],-delta[inds]))[:24]]
                candidates=np.r_[native,ids[shortlist]]
                init=np.r_[pr,np.full(len(shortlist),pr[-1]*.60)]
                tables[m].append((candidates,init,np.r_[pref,delta[shortlist]]))
    return tables


def get_panel(key):
    with np.load(ROOT/"recsys25/semantic"/(key+"_ranks.npz")) as z:
        return z["rows"],z["parent"]


def main():
    OUT.mkdir(exist_ok=True)
    with np.load(ROOT/"dz/proc/holdout.npz") as z:
        h={k:z[k] for k in ("scenario","hid_idx","hid_ptr","seed_idx","seed_ptr")}
    mem=fit(h)
    results={"fit_rows":[70000,80000],"fit_playlists":len(mem[0]),"neighbors":NEIGHBORS,
             "neighbors_by":"weighted predicted-track and visible-seed bags, cosine, 16 uniform neighbors",
             "prior":"within-scenario R16 rank hit rate via monotone regression, outside prior 60% of rank 50",
             "paper":"https://doi.org/10.3390/app16199947","selection":{}}
    for part in ("selection","confirmation","fixed","reserve"):
        rows,base=get_panel(part)
        tables=table(rows,base,h,mem)
        if part=="selection":
            weights={}
            for m,T in tables.items():
                scores=[]
                for w in STRENGTH:
                    a=np.stack([rank(*t,w) for t in T])
                    scores.append(avg(rows,metrics_per_row(rows,base,a[:,None],h)[:,1],h))
                weights[m]=STRENGTH[int(np.argmax(scores))]
                results[part][m]=scores
            results["weights"]=weights
            (OUT/"lock.json").write_text(json.dumps(results,indent=2))
            print("Selected",weights,flush=True)
            continue
        rs={}
        for m,T in tables.items():
            for label,w in (("locked",weights[m]),("matched",weights["residual"]),("active",.12)):
                rs[m+"_"+label]=np.stack([rank(*t,w) for t in T])
        same={}
        result={}
        for k,a in rs.items():
            ref=next((older for older in same if np.array_equal(a,rs[older])),None)
            result[k]=evaluate(rows,a,base,h) if ref is None else same[ref]
            same[k]=result[k]
        results[part]=result
        (OUT/"metrics.json").write_text(json.dumps(results,indent=2))
        np.savez_compressed(OUT/(part+"_ranks.npz"),rows=rows,parent=base,
                            **{k:a for k,a in rs.items() if k.endswith("locked") or k.endswith("active")})
        print(part,[(k,v["score"],v["correct_added"],v["correct_displaced"]) for k,v in result.items()],flush=True)


if __name__=="__main__":
    main()
