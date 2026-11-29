"""Recover era affinities from year- and decade-named training playlists."""

import argparse
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
import pyarrow.parquet as pq

from bag_wider_interest import select_rows
from directional_sequence_control import export, read_panel, score, validate_lists
from item_effect_rerank import rerank
from paired_playlist_score import evaluate as paired


FIRST, BINS = 1940, 18
ARMS = ("date_and_seeds", "explicit_date", "seed_era", "shuffled_dates")
WEIGHTS = (0., .006, .015, .035, .075)
DATE = re.compile(r"(?<!\d)(19[4-9]\d|20[0-2]\d)(?!\d)\s*(['’]?s)?|(?<!\w)([4-9]0|00|10|20)['’]?s(?!\w)|(?:annees|anos|years|jahr[e]?|decada)\s+([4-9]0|00|10|20)(?!\d)")
DECADE_MARK = re.compile(r"(?:annees|anos|decada|years|jahr[e]?)\s*$")


def era_bins(title):
    if not title:
        return ()
    folded = "".join(c for c in unicodedata.normalize("NFKD",title.casefold()) if not unicodedata.combining(c))
    bins = set()
    for m in DATE.finditer(folded):
        full, suffix, short, named = m.groups()
        if full:
            year=int(full)
            decade = year%10==0 and (bool(suffix) or DECADE_MARK.search(folded[:m.start()]) or folded.strip()==full)
        else:
            value=int(short or named)
            year=(1900 if value>=40 else 2000)+value
            decade=True
        slot=(year-FIRST)//5
        bins.add(slot)
        if decade and slot+1<BINS:
            bins.add(slot+1)
    return tuple(sorted(bins))


def titles(path):
    return pq.read_table(path,columns=["title"]).column(0).to_pylist()


def smoothed(counts, prior, strength):
    total=counts.sum(axis=1,keepdims=True)
    return (counts+strength*prior)/(total+strength)


class Affinity:
    def __init__(self, root):
        def load(name):
            return np.load(root/"proc"/(name+".npy"),mmap_mode="r")
        self.artist = load("track_artist")
        with np.load(root/"proc/holdout.npz") as h:
            self.original=h["pl"]
        train=titles(root/"proc/train_meta.parquet")
        self.test_titles=titles(root/"proc/test_meta.parquet")
        self.held_titles=[train[i] for i in self.original]
        allowed=np.ones(len(train),bool)
        allowed[self.original]=False
        date_by_text={name:era_bins(name) for name in set(train)}
        donors=np.asarray([i for i in np.flatnonzero(allowed) if date_by_text[train[i]]],dtype=np.int32)
        date=np.zeros((len(donors),BINS),dtype=np.float32)
        for k,i in enumerate(donors):
            codes=list(date_by_text[train[i]])
            date[k,codes]=1/len(codes)
        ptr,idx=load("train_indptr"),load("train_indices")
        unique=[np.unique(idx[ptr[i]:ptr[i+1]]) for i in donors]
        self.support=np.unique(np.concatenate(unique))
        self.slot=np.full(len(self.artist),-1,dtype=np.int32)
        self.slot[self.support]=np.arange(len(self.support))
        artist_ids=np.unique(self.artist[self.support])
        artist_ids=artist_ids[artist_ids>=0]
        self.art_slot=np.full(int(self.artist.max())+2,-1,dtype=np.int32)
        self.art_slot[artist_ids]=np.arange(len(artist_ids))
        lens=ptr[donors+1]-ptr[donors]
        strata=np.searchsorted(np.quantile(lens,np.arange(.1,1,.1)),lens)
        perm=np.arange(len(donors))
        rng=np.random.default_rng(7181)
        for band in np.unique(strata):
            chosen=np.flatnonzero(strata==band)
            perm[chosen]=rng.permutation(chosen)
        self.prior=(date.sum(0)+1)/(len(donors)+BINS)
        self.versions={}
        self.audit=dict(training_playlists=int(allowed.sum()),dated_playlists=len(donors),
                        track_support=len(self.support),artist_support=len(artist_ids),bucket_mass=date.sum(0).tolist())
        for name,values in (("real",date),("shuffle",date[perm])):
            song_sum=np.zeros((len(self.support),BINS),dtype=np.float32)
            art_sum=np.zeros((len(artist_ids),BINS),dtype=np.float32)
            for i,tracks in enumerate(unique):
                song_sum[self.slot[tracks]]+=values[i]
                artists=np.unique(self.artist[tracks])
                artists=artists[artists>=0]
                art_sum[self.art_slot[artists]]+=values[i]
            arts=np.vstack((smoothed(art_sum,self.prior,28.),self.prior))
            indices=self.art_slot[self.artist[self.support]]
            songs=smoothed(song_sum,arts[indices],5.)
            self.versions[name]=(songs,arts)
        print(json.dumps(self.audit),flush=True)

    def profiles(self, ids, which):
        song,art=self.versions[which]
        s,a=self.slot[ids],self.art_slot[self.artist[ids]]
        profile=art[a].copy()
        mask=s>=0
        profile[mask]=song[s[mask]]
        return profile

    def corrections(self, frame, is_test=False):
        shape=frame["ids"].shape
        result={arm:np.zeros(shape,np.float32) for arm in ARMS}
        explicit_count,seed_count=0,0
        title_list=self.test_titles if is_test else self.held_titles
        for i,n in enumerate(frame["lengths"]):
            code=frame["scenario"][i]
            dates=era_bins(title_list[frame["rows"][i]]) if code in (0,1,4,5) else ()
            a,b=frame["seed_ptr"][i:i+2]
            seeds=np.unique(frame["seed_idx"][a:b])
            explicit_count+=bool(dates)
            seed_count+=bool(len(seeds))
            if not (dates or len(seeds)):
                continue
            ids=frame["ids"][i,:n]
            for which in ("real","shuffle"):
                item=self.profiles(ids,which)
                dated,evidence=np.zeros(n,np.float32),np.zeros(n,np.float32)
                if dates:
                    dated=np.log(np.maximum(.1,(item[:,dates]/self.prior[list(dates)]).mean(1))).clip(-2.,2.)
                if len(seeds):
                    query=self.profiles(seeds,which).mean(0)
                    evidence=np.log(np.maximum(.1,item@(query/self.prior))).clip(-1.5,1.5)
                joint=.72*dated+.28*evidence if dates else evidence
                if which=="real":
                    for arm,value in zip(ARMS[:3],(joint,dated,evidence)):
                        result[arm][i,:n]=value
                else:
                    result["shuffled_dates"][i,:n]=joint
        return result,dict(explicit_titles=explicit_count,seeded=seed_count)


def run(args):
    args.output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((args.panels/"manifest.json").read_text())
    if not manifest["complete"]:
        raise ValueError("Incomplete checkpoint panels")
    profiles=Affinity(args.root)
    source=lambda name:read_panel(args.panels/(name+".npz"))
    dev=select_rows(source("development_60000_65000"),62000,65000)
    delta,coverage=profiles.corrections(dev)
    grid={a:{} for a in ARMS}
    for a in ARMS:
        for w in WEIGHTS:
            top=rerank(dev,delta[a],w)
            grid[a][w]={name:score(dev,top,mask)["overall"]["score"] for name,mask in
                (("selection",dev["rows"]<63500),("confirmation",dev["rows"]>=63500))}
    selected=max(((a,w) for a in ARMS for w in WEIGHTS),key=lambda k:(grid[k[0]][k[1]]["selection"],-k[1]))
    arm,weight=selected
    confirmed=weight>0 and grid[arm][weight]["confirmation"]>grid[arm][0.]["confirmation"]
    fixed=source("validation")
    baseline=score(fixed,fixed["final_ids"])
    if abs(baseline["overall"]["score"]-manifest["validation_score"])>1e-12:
        raise ValueError("Incorrect frozen parent score")
    delta,fixed_coverage=profiles.corrections(fixed)
    diagnostic=weight or .035
    tops={name:rerank(fixed,d,diagnostic) for name,d in delta.items()}
    for top in tops.values():
        validate_lists(fixed,top)
    matched={k:score(fixed,t) for k,t in tops.items()}
    result=dict(training=profiles.audit,development=grid,selected=selected,confirmed=confirmed,
                diagnostic_weight=diagnostic,validation=matched,parent=baseline,coverage=dict(development=coverage,validation=fixed_coverage))
    result["promoted"]=confirmed and matched[arm]["overall"]["score"]>baseline["overall"]["score"]
    if result["promoted"]:
        result["paired"]=paired(fixed,tops[arm],600,2907)
        np.savez_compressed(args.output/"validation_top50.npz",rows=fixed["rows"],top50=tops[arm])
        for name in ("reserve_65000_70000","test"):
            f=source(name)
            deltas,part_coverage=profiles.corrections(f,name=="test")
            result["coverage"][name]=part_coverage
            top=rerank(f,deltas[arm],weight)
            validate_lists(f,top)
            if np.any(top>=manifest["metadata_count"]):
                raise ValueError("Track outside metadata")
            if name=="test":
                result["submission_sha256"]=export(args.root,args.output/"submission.csv",f,top)
            else:
                result["reserve"]=dict(parent=score(f,f["final_ids"]),selected=score(f,top))
    (args.output/"metrics.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(selected=selected,confirmed=confirmed,promoted=result["promoted"],
        fixed={k:v["overall"]["score"] for k,v in matched.items()})),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--panels",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    run(p.parse_args())
