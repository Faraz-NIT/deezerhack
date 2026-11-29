"""Standardize local score differences to where official CSV predictions actually change."""
import json
from pathlib import Path
import numpy as np
import pyarrow.csv as csv
import pyarrow.parquet as pq
from measure import HERE,ROOT,PUBLIC_FILES,read_panels,DISCOUNT,IDEAL,three


def load_official():
    meta=pq.read_table(ROOT/"dz/proc/test_meta.parquet").to_pydict()
    title=np.array([bool(v) for v in meta["title"]]); length=np.diff(np.load(ROOT/"dz/proc/test_indptr.npy"))
    scene=np.select([length==0,length==1,length==5,(length==10)&~title,(length==10)&title,length==25],range(6),default=-1)
    assert np.array_equal(np.bincount(scene),[702,682,710,722,3500,684])
    ids={};output={}
    for ix,name in ((0,"xenc"),(2,"equal"),(3,"joint")):
        f=csv.read_csv(ROOT.parent/"submissions_v2"/PUBLIC_FILES[ix])
        assert np.array_equal(f["rank"].to_numpy().reshape(7000,50),np.tile(np.arange(1,51),(7000,1)))
        blk=np.asarray(f["playlist_id"].to_pylist(),dtype=object).reshape(7000,50)
        assert (blk==blk[:,:1]).all() and np.array_equal(blk[:,0],meta["playlist_id"])
        output[name]=np.fromiter((ids.setdefault(x,len(ids)) for x in f["track_id"].to_pylist()),np.int32).reshape(7000,50)
    return scene,output


def detail(a,b,sc):
    strata=[]; dec=np.zeros((len(sc),5));moved=np.zeros_like(dec)
    for i,(before,after) in enumerate(zip(a,b)):
        old=set(before);new=np.fromiter((x not in old for x in after),bool,count=50)
        changed=(before[:10]!=after[:10]).sum()
        swaps=new.sum()
        strata.append((sc[i],min(3,swaps),min(2,changed)))
        dec[i]=new.reshape(5,10).sum(1);moved[i]=(before!=after).reshape(5,10).sum(1)
    return np.array(strata),dec,moved


def main():
    os,official=load_official()
    with np.load(ROOT/"dz/proc/holdout.npz") as f: gold=dict(f)
    out={}
    for pre in ("xenc","equal"):
        ostate,od,om=detail(official[pre],official["joint"],os)
        key=pre+"_to_joint"
        out[key]={"official_additions_by_rank_decile":od.sum(0).astype(int).tolist(),
                  "official_changed_positions_by_rank_decile":om.sum(0).astype(int).tolist(),
                  "official_additions_per_query_by_scenario":[od[os==s].sum(1).mean() for s in range(6)]}
        for panel in ("fixed","reserve"):
            rows,names,arr,_=read_panels(panel);s=gold["scenario"][rows]
            a,b=arr[:,names.index(pre)],arr[:,names.index("joint")]
            local,ld,lm=detail(a,b,s)
            maskcode=lambda x:np.ravel_multi_index(x.T,(6,4,3))
            src=maskcode(local); target=maskcode(ostate)
            vals=np.zeros((len(s),2,2))
            for i,row in enumerate(rows):
                hidden=set(gold["hid_idx"][slice(*gold["hid_ptr"][row:row+2])])
                for j,ranks in enumerate((a[i],b[i])):
                    hit=np.fromiter((t in hidden for t in ranks),bool,count=50)
                    vals[i,j]=[hit@DISCOUNT/IDEAL[min(50,len(hidden))],hit.sum()/len(hidden)]
            # A missing fine cell backs off to the same scenario, quantified in report.
            fine=np.zeros((2,2));covered=0
            for c,n in zip(*np.unique(target,return_counts=True)):
                m=src==c
                if not m.any():m=s==(c//12)
                else:covered+=n
                fine+=n/len(os)*vals[m].mean(0)
            probs=np.bincount(os)/len(os)
            coarse=np.einsum("s,sam->am",probs,np.stack([vals[s==i].mean(0) for i in range(6)]))
            counts=np.einsum("s,sd->d",probs,np.stack([ld[s==i].mean(0) for i in range(6)]))*len(os)
            rankloc=np.einsum("s,sd->d",probs,np.stack([lm[s==i].mean(0) for i in range(6)]))*len(os)
            h=lambda ar:float(np.diff(three(ar)[:,-1])[0])
            out[key][panel]={"scenario_standardized_H_delta":h(coarse),"movement_standardized_H_delta":h(fine),
                "official_query_count_with_matching_fine_cell":int(covered),"official_query_count":len(os),
                "expected_adds_by_decile_at_official_mix_and_size":counts.tolist(),"official_over_expected_by_decile":np.divide(od.sum(0),counts,out=np.zeros(5),where=counts>0).tolist(),
                "expected_changed_positions_by_decile_at_official_mix_and_size":rankloc.tolist(),"local_additions_per_query_by_scenario":[ld[s==i].sum(1).mean() for i in range(6)]}
    (HERE/"delivery.json").write_text(json.dumps(out,indent=2))
    for k,v in out.items():
        print(k,v["official_additions_by_rank_decile"],[(x,v[x]["scenario_standardized_H_delta"],v[x]["movement_standardized_H_delta"],v[x]["official_over_expected_by_decile"],v[x]["official_query_count_with_matching_fine_cell"]) for x in ("fixed","reserve")],flush=True)


if __name__=="__main__":main()
