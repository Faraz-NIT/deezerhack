"""Test gap-tolerant local playlist motifs against identical-donor order controls."""

import argparse
import ctypes
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq

from entity_collaboration_ranker import DEV, FIT, VAL, Catalog, Panel
from export_interest_union import load_near
from graph_union_benchmark import score_top
from tail_ceiling import load, summarize


ARMS = ("actual_order", "permuted_query", "unordered_local")
WEIGHTS = (0., .01, .025, .05, .10, .20)
PROPOSALS = 128
SEEDS = 10


def pointer(dtype):
    return np.ctypeslib.ndpointer(dtype=dtype,flags="C_CONTIGUOUS")


def build(args, panels):
    catalog = Catalog(args.root)
    limit = pq.ParquetFile(args.root/"proc/track_text.parquet").metadata.num_rows
    canon = np.ascontiguousarray(load(args.root,"feat/track_song2.npy"),dtype=np.int32)
    if len(canon)!=len(catalog.track_count) or np.any(canon<0) or limit>len(canon):
        raise ValueError("Canonical groups and the official metadata catalog do not align.")
    with np.load(args.donors,allow_pickle=False) as cache:
        if not np.array_equal(cache["rows"],np.r_[FIT,DEV,VAL]) or bool(cache["official"]):
            raise ValueError("Use the same masked top-64 dense donor cache from the frozen fits.")
        donors = np.ascontiguousarray(cache["donors"][len(FIT):],dtype=np.int32)
        cosine = np.ascontiguousarray(cache["cosine"][len(FIT):],dtype=np.float32)
    seeds = [x.astype(np.int32,copy=False) for panel in panels for x in panel.seeds]
    scenario = np.ascontiguousarray(np.concatenate([p.raw["scenario"] for p in panels]),dtype=np.uint8)
    width = max(p.frozen.shape[1] for p in panels)
    count = len(seeds)
    head = np.full((count,width),-1,dtype=np.int32)
    at = 0
    for panel in panels:
        head[at:at+len(panel.frozen),:panel.frozen.shape[1]] = panel.frozen
        at += len(panel.frozen)
    shown = np.concatenate(seeds)
    offsets = np.r_[0,np.cumsum([len(x) for x in seeds])].astype(np.int64)
    if (donors.shape!=(count,64) or donors.shape!=cosine.shape or np.any(~np.isfinite(cosine))
            or np.any((donors<0)|(donors>=len(catalog.keep))) or not catalog.keep[donors].all()
            or np.any((shown<0)|(shown>=len(canon))) or np.any(head>=limit)
            or np.any(np.diff(cosine,axis=1)>0)):
        raise ValueError("One or more queries, donors, or eligible candidates failed the paired input checks.")
    active = np.isin(scenario,[2,3,4])
    if np.any((np.diff(offsets)[active]<2)|(np.diff(offsets)[active]>SEEDS)):
        raise ValueError("Only the ordered five/ten-track prefixes are supported.")
    shuffle = np.zeros((count,SEEDS),dtype=np.uint8)
    rng = np.random.default_rng(72277)
    for i in np.flatnonzero(active):
        n = offsets[i+1]-offsets[i]
        shuffle[i,:n] = rng.permutation(n)
    features = np.zeros((len(ARMS),count,width),dtype=np.float32)
    proposals = np.full((len(ARMS),count,PROPOSALS),-1,dtype=np.int32)
    scores = np.zeros(proposals.shape,dtype=np.float32)
    diagnostics = np.zeros((count,4),dtype=np.int32)
    function = ctypes.CDLL(str(args.library.resolve())).local_playlist_motifs
    signature = (np.int64,np.int32,np.int32,np.int64,np.int32,np.uint8,np.uint8,np.int32,np.float32,np.int32,
                 np.float32,np.int32,np.float32,np.int32)
    function.argtypes = [ctypes.c_int]*6 + [pointer(dt) for dt in signature]
    function.restype = None
    function(count,donors.shape[1],width,PROPOSALS,limit,args.threads,catalog.play_ptr,catalog.play_idx,canon,
             offsets,shown,scenario,shuffle,donors,cosine,head,features,proposals,scores,diagnostics)
    if (np.any(~np.isfinite(features)) or np.any(features<0) or np.any(proposals>=limit)
            or np.any(diagnostics[~active]) or np.any(proposals[:,~active]>=0)
            or np.any(diagnostics[:,3]>diagnostics[:,0]) or np.any(np.diff(scores,axis=2)>0)):
        raise ValueError("The motif kernel failed to preserve scenario or eligibility constraints.")
    for i in np.flatnonzero(active):
        visible = canon[seeds[i]]
        for tracks in proposals[:,i]:
            found = tracks[tracks>=0]
            if len(np.unique(found))!=len(found) or np.isin(canon[found],visible).any():
                raise ValueError("A motif continuation repeats a visible canonical song or a proposal.")
    return features,proposals,diagnostics,limit


def benchmark(panel, family, near, options, capture=None):
    matrix = {choice:np.empty((len(panel.frozen),2),dtype=np.float64) for choice in options}
    change = {choice:np.zeros(len(panel.frozen),dtype=bool) for choice in options}
    for i,truth in enumerate(panel.hidden):
        ids,scores = panel.head(i)
        native = panel.raw["final_ids"][i]
        neighbors, confidence, weight = panel.sparse(i)
        replay = near.rank_candidates(ids,scores,neighbors,confidence,[weight])[0] if weight else ids[:50]
        if not np.array_equal(replay,native):
            raise ValueError(f"The exact parent replay changed on {panel.raw['rows'][i]}.")
        base = family[:,i,:len(ids)]
        scale = max(float(base.max()),1e-8)
        power = np.sqrt(base/scale)
        span = max(float(scores[0]-scores[49]),1e-8)
        truth = np.unique(truth)
        for choice in options:
            ranked = native
            if choice != "parent":
                arm, amount = choice
                if amount and np.any(power[arm]):
                    values = scores+amount*span*power[arm]
                    order = np.argsort(-values,kind="stable")
                    ranked = near.rank_candidates(ids[order],values[order],neighbors,confidence,[weight])[0] if weight else ids[order[:50]]
            change[choice][i] = not np.array_equal(native,ranked)
            matrix[choice][i] = score_top(truth,ranked)[0]
            if capture is not None:
                capture[choice][i] = ranked
    return matrix,change


def coverage(panel, diag, proposals, selector):
    active = np.isin(panel.raw["scenario"],[2,3,4]) & selector
    subst = diag[active]
    summary = {"ordered_prefix_queries":int(active.sum()),"motif_donor_pairs":[int(i) for i in subst[:,:3].sum(axis=0)],
               "queries_with_motif":[int(i) for i in (subst[:,:3]>0).sum(axis=0)],
               "ordered_pairs_below_near_gate":int(subst[:,3].sum()),"queries_with_pairs_below_near_gate":int((subst[:,3]>0).sum())}
    extra = np.zeros(len(ARMS),dtype=np.int64)
    unique_slots = 0
    matching_queries = 0
    for i in np.flatnonzero(active):
        old,_ = panel.head(i)
        near,_,_ = panel.sparse(i)
        known = np.r_[old,near,panel.raw["final_ids"][i]]
        outside = [tracks[(tracks>=0)&~np.isin(tracks,known)] for tracks in proposals[:,i]]
        budget = min(100,*(len(out) for out in outside))
        if budget:
            unique_slots+=budget
            matching_queries+=1
            extra += [np.isin(out[:budget],panel.hidden[i]).sum() for out in outside]
    summary["matched_novel_oracle"] = {"queries":matching_queries,"candidate_slots_per_arm":unique_slots,
                                        "additional_hidden_track_hits":dict(zip(ARMS,extra.tolist(),strict=True))}
    return summary


def key(choice):
    return choice if choice=="parent" else f"{ARMS[choice[0]]}_{choice[1]:.3f}"


def run(args):
    start = monotonic()
    args.output.mkdir(parents=True,exist_ok=True)
    panels = [Panel(args.heads/name,rows) for name,rows in (("development_70000_80000.npz",DEV),("validation.npz",VAL))]
    family,proposals,diag,limit = build(args,panels)
    print(f"Extracted matched donor motifs for {len(DEV)+len(VAL):,} playlists in {monotonic()-start:.1f}s",flush=True)
    near = load_near(args.root)
    options = tuple((i,w) for i in range(len(ARMS)) for w in WEIGHTS)
    first, changes = benchmark(panels[0],family[:,:len(DEV)],near,("parent",*options))
    scenarios = panels[0].raw["scenario"]
    half = len(DEV)//2
    dev = {key(choice):{name:{"metrics":summarize(item[part],scenarios[part])["overall"],"changed":int(changes[choice][part].sum())}
                         for name,part in (("selection",slice(None,half)),("confirmation",slice(half,None)))}
           for choice,item in first.items()}
    chosen = tuple(max((case for case in options if case[0]==i),key=lambda case:(dev[key(case)]["selection"]["metrics"]["score"],-case[1]))
                   for i in range(len(ARMS)))
    diagnostics = tuple(max((case for case in options if case[0]==i and case[1]>0),
                            key=lambda case:(dev[key(case)]["selection"]["metrics"]["score"],-case[1]))
                        for i in range(len(ARMS)))
    matched = tuple((i,chosen[0][1]) for i in range(1,len(ARMS)))
    controls_at_nonzero = tuple((i,diagnostics[0][1]) for i in range(1,len(ARMS)))
    contenders = tuple(dict.fromkeys(("parent",*chosen,*matched,*diagnostics,*controls_at_nonzero)))
    ranks = {case:np.empty((len(VAL),50),dtype=np.int32) for case in contenders}
    fixed, change = benchmark(panels[1],family[:,len(DEV):],near,contenders,capture=ranks)
    values = {key(case):{"metrics":summarize(data,panels[1].raw["scenario"]),"changed":int(change[case].sum())} for case,data in fixed.items()}
    if abs(values["parent"]["metrics"]["overall"]["score"]-args.reference)>1e-10:
        raise ValueError("The metadata-only baseline did not replay to the verified fixed score.")
    for predicted in ranks.values():
        if np.any((predicted<0)|(predicted>=limit)) or np.any(np.diff(np.sort(predicted,axis=1),axis=1)==0):
            raise ValueError("Motif scoring produced an invalid or repeated catalog track.")
    observers = {"selection":coverage(panels[0],diag[:len(DEV)],proposals[:,:len(DEV)],np.arange(len(DEV))<half),
                 "confirmation":coverage(panels[0],diag[:len(DEV)],proposals[:,:len(DEV)],np.arange(len(DEV))>=half),
                 "validation":coverage(panels[1],diag[len(DEV):],proposals[:,len(DEV):],np.ones(len(VAL),dtype=bool))}
    safe = all(dev[key(chosen[0])][phase]["metrics"]["score"] > max(dev[key(other)][phase]["metrics"]["score"] for other in ("parent",*chosen[1:],*matched))
               for phase in ("selection","confirmation"))
    win = bool(safe and values[key(chosen[0])]["metrics"]["overall"]["score"]>max(
        values[key(other)]["metrics"]["overall"]["score"] for other in ("parent",*chosen[1:],*matched)))
    result = {"development":dev,"validation":values,"independent_choices":[key(case) for case in chosen],
              "matched_controls":[key(case) for case in matched],"diagnostic_nonzero_choices":[key(case) for case in diagnostics],
              "diagnostic_matched_controls":[key(case) for case in controls_at_nonzero],"coverage":observers,"promoted":win,
              "seconds":monotonic()-start}
    (args.output/"metrics.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    np.savez_compressed(args.output/"validation_top50.npz",rows=VAL,parent=ranks["parent"],
                        names=np.asarray([key(case) for case in contenders[1:]]),predictions=np.stack([ranks[case] for case in contenders[1:]]))
    print(json.dumps({"validation":{case:data["metrics"]["overall"] for case,data in values.items()},"coverage":observers,"promoted":win}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.home()/"dz")
    parser.add_argument("--heads",type=Path,required=True)
    parser.add_argument("--donors",type=Path,required=True)
    parser.add_argument("--library",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--reference",type=float,required=True)
    parser.add_argument("--threads",type=int,choices=(1,2),default=2)
    run(parser.parse_args())


if __name__=="__main__":
    main()
