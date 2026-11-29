"""Regrade the exact R16 top 120 with frozen fresh-mask classifiers and source controls."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
from scipy.special import expit
import xgboost as xgb

from bag_wider_interest import select_rows
from combine_fresh_recall_sources import NEW, source_features
from directional_sequence_control import read_panel, validate_lists
from near_duplicate_retrieval import WIDTH as SPARSE_WIDTH
from paired_playlist_score import evaluate as paired
from train_remasked_recall_union import CATALOG, Donors, FEATURES, outcome, summary


DEPTH = 120
GRID = (0., .005, .0125, .025, .05, .10)
ARMS = ("ordinary", "combined", "probability_mean", "als_only", "artist_only")
PANELS = {"development":"development_60000_65000", "fixed":"validation", "reserve":"reserve_65000_70000", "test":"test"}


def sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def report(path, result):
    pending = path.with_suffix(".part.json")
    pending.write_text(json.dumps(result, indent=2)+"\n",encoding="utf-8")
    pending.replace(path)


def aggregate_head(dense, values, near, votes, weight):
    if not weight:
        return dense[:DEPTH], values[:DEPTH]
    order = np.argsort(-np.where(dense >= 0, values, -np.inf))[:SPARSE_WIDTH]
    priors, scores = dense[order], values[order]
    priors, scores = priors[priors>=0], scores[priors>=0]
    valid = near>=0
    if not valid.any():
        return priors[:DEPTH], scores[:DEPTH]
    options, mapped = np.unique(np.r_[priors, near[valid]], return_inverse=True)
    left, right = np.zeros(len(options)), np.zeros(len(options))
    common, extra = mapped[:len(priors)], mapped[len(priors):]
    span = scores[0]-scores[-1]
    left[common] = (scores-scores[-1])/span if span>1e-6 else 1-np.arange(len(priors))/len(priors)
    right[extra] = (votes[valid]/votes[valid][0])**.65
    priority = np.full(len(options),2*SPARSE_WIDTH)
    priority[extra] = SPARSE_WIDTH+np.arange(len(extra))
    priority[common] = np.arange(len(common))
    combined = (1-weight)*left + weight*right
    take = np.lexsort((options,priority,-(1-weight)*left-weight*right))[:DEPTH]
    return options[take], combined[take]


def read_heads(args, part):
    src = args.reserve if part=="reserve" else args.parent / f"{PANELS[part]}.npz"
    saved = args.heads / f"{part}_head.npz"
    frame = read_panel(src)
    if part=="test" and not saved.exists():
        from types import SimpleNamespace
        from length_utility import read as original_r16_replay
        late = original_r16_replay(SimpleNamespace(root=args.root, parent=args.parent, reserve=args.reserve, heads=args.heads,r16=args.r16),"test")
        head = {k:late[k] for k in ("ids","scores","final_ids","rows")}
    else:
        head = read_panel(saved)
    with np.load(args.r16 / f"{part}_ranks.npz", allow_pickle=False) as r16:
        expected,r = r16["late"],r16["rows"]
    if not np.array_equal(r,frame["rows"]) or not np.array_equal(r,head["rows"]) or not np.array_equal(expected,head["final_ids"]):
        raise ValueError(f"Cached R16 dense candidates do not share the published reference on {part}.")
    ids = np.empty((len(r),DEPTH),dtype=np.int32)
    normalized = np.empty((len(r),DEPTH),dtype=np.float64)
    for i,n in enumerate(frame["lengths"]):
        if n<DEPTH:
            raise ValueError("R16 wider dense head does not have 120 candidates.")
        ids[i], normalized[i] = aggregate_head(head["ids"][i,:n],head["scores"][i,:n],frame["near_ids"][i],
                                               frame["near_scores"][i],float(frame["near_weights"][i]))
    if not np.array_equal(ids[:,:50],expected):
        row = np.flatnonzero(np.any(ids[:,:50]!=expected,axis=1))[0]
        raise ValueError(f"Exact aggregate replay differs after native+sparse scoring at {part}/{r[row]}.")
    if np.any((ids<0)|(ids>=CATALOG)) or np.any(np.diff(np.sort(ids,axis=1),axis=1)==0) or not np.isfinite(normalized).all():
        raise ValueError("Aggregate head contains duplicate or ineligible tracks, or nonfinite scores.")
    validate_lists(frame,ids[:,:50])
    frame["final_ids"] = expected
    frame["broad_ids"],frame["broad_scores"] = ids,normalized
    if part=="development":
        frame = select_rows(frame,62_000,65_000)
    frame["seeds"] = np.full((len(frame["rows"]),25),-1,dtype=np.int32)
    for i,(start,stop) in enumerate(zip(frame["seed_ptr"][:-1],frame["seed_ptr"][1:],strict=True)):
        frame["seeds"][i,:stop-start]=frame["seed_idx"][start:stop]
    return frame,{"original_frame_sha256":sha(src),"saved_r16_reference_sha256":sha(args.r16 / f"{part}_ranks.npz"),
                  "dense_head_sha256":sha(saved) if saved.exists() else None, "rows":len(frame["rows"]), "exact_top50_replay":True}


def standardize(scores, selected=None):
    selected = np.ones(len(scores),dtype=bool) if selected is None else selected
    out = np.zeros(len(scores),dtype=np.float32)
    if selected.sum()>1:
        low,centre,high = np.quantile(scores[selected],(.10,.50,.90))
        out[selected] = np.clip((scores[selected]-centre)/max(float(high-low),1e-6),-1.5,1.5)
    return out


def originals(args, part, f, donors, ordinary, combined, manifest):
    official = part=="test"
    side = "test" if official else "holdout"
    files = args.root / "nn/out_v2"
    native_ids,native_scores,query = (np.load(files/k,mmap_mode="r") for k in (f"{side}_ix.npy",f"{side}_sc.npy",f"q_{side}.npy"))
    with np.load(args.root / "proc/holdout.npz",allow_pickle=False) as masks:
        aliases = masks["pl"]
    titles = pq.read_table(args.root / "proc/test_meta.parquet",columns=["title"])["title"].to_pylist() if official else None
    als_path,artist_path = args.als / f"{part}.npz",args.artist / f"{part}.npz"
    if sha(als_path)!=manifest["files"][part]["sha256"]:
        raise ValueError("The current ALS snapshot is different from its frozen manifest.")
    a,b = read_panel(als_path),read_panel(artist_path)
    if not np.array_equal(a["rows"],f["rows"]) or not np.array_equal(b["rows"],f["rows"]):
        raise ValueError("One original-mask source does not match the R16 playlist roster.")
    if official and not np.array_equal(b["playlist_ids"],f["playlist_ids"]):
        raise ValueError("Official artist source does not share the exact playlist IDs.")
    als_ix=list(a["names"]).index("exposure_als")
    conf=np.zeros((len(ARMS),len(f["rows"]),DEPTH),dtype=np.float32)
    native_hash=sha256()
    for offset in range(0,len(f["rows"]),128):
        block, holders, where = [], [], [0]
        for i in range(offset,min(offset+128,len(f["rows"]))):
            row=int(f["rows"][i])
            seed=f["seed_idx"][f["seed_ptr"][i]:f["seed_ptr"][i+1]]
            base=native_ids[row]
            keep=(base>=0)&(base<CATALOG)&~np.isin(base,seed)
            base,raw=base[keep][:400],native_scores[row][keep][:400]
            if len(base)!=400:
                raise ValueError("The original B+C scorer has incomplete candidate logits.")
            native_hash.update(base.astype("<i4",copy=False).tobytes())
            arms = []
            for ids,score in ((a["ids"][als_ix,i],a["scores"][als_ix,i]),(b["ids"][i],b["scores"][i])):
                mask=(ids>=0)&(ids<CATALOG)&np.isfinite(score)&~np.isin(ids,seed)
                arms.extend((ids[mask],score[mask]))
            at,av,bt,bv=arms
            current=f["broad_ids"][i]
            ids,data=donors.row(int(f["scenario"][i]),int(aliases[row]) if not official else -1,seed,base,raw,query[row],
                                (titles[row] or "") if official else None,np.r_[at,bt,current])
            extra=source_features(ids,base,a["on_native"][als_ix,i],at,av,bt,bv)
            pos=np.searchsorted(ids,current)
            if not np.array_equal(ids[pos],current):
                raise ValueError("Sparse candidate insertion dropped one of the original R16 top-120 items.")
            kept=np.column_stack((data[pos],extra[pos])).astype(np.float16)
            conf[3,i]=standardize(extra[pos,1],extra[pos,0]>0)
            conf[4,i]=standardize(extra[pos,3],extra[pos,5]>0)
            holders.append(i)
            block.append(kept)
            where.append(where[-1]+len(kept))
        x=np.concatenate(block)
        old=ordinary.inplace_predict(np.ascontiguousarray(x[:,:len(FEATURES)]),validate_features=False,predict_type="margin")
        all_features=combined.inplace_predict(x,validate_features=False,predict_type="margin")
        for j,i in enumerate(holders):
            raw1,raw2=old[where[j]:where[j+1]],all_features[where[j]:where[j+1]]
            v1,v2=expit(raw1),expit(raw2)
            conf[0,i]=standardize(v1)
            conf[1,i]=standardize(v2)
            conf[2,i]=standardize(.5*(v1+v2))
    if native_hash.hexdigest()!=manifest["files"][part]["native_400_id_sha256"]:
        raise ValueError("ALS scores differ from the transfer ranker's original B+C ordering.")
    return conf,{"als_sha256":sha(als_path),"artist_sha256":sha(artist_path),"native_400_id_sha256":native_hash.hexdigest()}


def rank(f, delta, w):
    if not w:
        return f["broad_ids"][:,:50]
    scores=f["broad_scores"]
    span=np.maximum(scores[:,0]-scores[:,49],1e-5)
    order=np.argsort(-(scores+(w*span)[:,None]*delta),axis=1,kind="stable")[:,:50]
    return np.take_along_axis(f["broad_ids"],order,axis=1)


def metrics(f, answer, use=slice(None)):
    i=np.arange(len(answer))[use]
    x=summary(f,i,outcome(f,i,answer[use]))
    reference=f["final_ids"][use]
    a,d=f["hid_ptr"],f["hid_idx"]
    swap=np.zeros((2,5),dtype=np.int64)
    for j,r in enumerate(i):
        target=d[a[r]:a[r+1]]
        now,old=answer[r],reference[j]
        plus=np.setdiff1d(now,old,assume_unique=True)
        minus=np.setdiff1d(old,now,assume_unique=True)
        change=np.array((len(plus),len(plus)>0,np.isin(plus,target).sum(),np.isin(minus,target).sum(),1),dtype=np.int64)
        swap[0]+=change
        if len(target)>50:
            swap[1]+=change
    keys=("new_slots","changed_playlists","correct_added","correct_displaced","playlists")
    x["swaps"]={t:dict(zip(keys,row.tolist(),strict=True)) for t,row in zip(("all","hidden_over_50"),swap,strict=True)}
    return x


def select_key(m):
    return (m["official_mix"]["score"],m["official_mix"]["recall"])


def filename(choice):
    return "parent" if choice=="parent" else f"{choice[0]}_{choice[1]:.4f}"


def run(args):
    start=monotonic()
    args.out.mkdir(parents=True,exist_ok=False)
    model_lock=json.loads((args.study/"locked.json").read_text())
    ordinary_file,combined_file=args.ordinary,args.study/"combined.ubj"
    if sha(combined_file)!=model_lock["weights_sha256"]:
        raise ValueError("Frozen combined model file changed since development.")
    ordinary=xgb.Booster(model_file=str(ordinary_file),params={"device":"cpu","nthread":2})
    combined=xgb.Booster(model_file=str(combined_file),params={"device":"cpu","nthread":2})
    if ordinary.num_features()!=len(FEATURES) or combined.num_features()!=len(FEATURES)+len(NEW):
        raise ValueError("Frozen donor and combined ranker feature contracts changed.")
    manifest=json.loads((args.als/"manifest.json").read_text())
    donors=Donors(args.root)
    f, provenance=read_heads(args,"development")
    signal, extras=originals(args,"development",f,donors,ordinary,combined,manifest)
    development={**provenance,**extras}
    selection=f["rows"]<63_500
    plans=[("parent",rank(f,None,0.))]+[((arm,w),rank(f,signal[i],w)) for i,arm in enumerate(ARMS) for w in GRID if w]
    table={case:metrics(f,arr,selection) for case,arr in plans}
    chosen=max(table,key=lambda x:(*select_key(table[x]),x=="parent",-(x[1] if x!="parent" else 0.)))
    best={name:max(["parent",*((name,w) for w in GRID if w)],key=lambda x:(*select_key(table[x]),x=="parent")) for name in ARMS}
    strongest = chosen[1] if chosen!="parent" else .025
    matched=tuple((arm,strongest) for arm in ARMS)
    tested=tuple(dict.fromkeys(("parent",chosen,*best.values(),*matched)))
    lock={"chosen":filename(chosen),"original_mask_selection":[62_000,63_500],"confirmation_rows":[63_500,65_000],
          "weights_including_parent":GRID,"selected_each_source":{a:filename(x) for a,x in best.items()},
          "matched_strength":strongest,"selection":{filename(x):table[x] for x in table},
          "fresh_source_fit_mask_indices_range":[10_000,50_000],"ordinary_sha256":sha(ordinary_file),"combined_sha256":sha(combined_file),
          "combined_training_lock_sha256":sha(args.study/"locked.json"),"match_scope":"All arms score the same exact 120 R16 aggregate candidates, including original dense + sparse candidates after the parent top-50 cutoff.",
          "scoring":"Query-normalized frozen logits converted to probability; 50/50 average before normalization. Extra source controls use available raw ALS/artist evidence only."}
    report(args.out/"locked.json",lock)
    print("Locked",filename(chosen),flush=True)
    result={**lock,"inputs":{"development":development},"files":{}}
    for role in ("confirmation","fixed","reserve"):
        if role=="confirmation":
            use=~selection
        else:
            f,provenance=read_heads(args,role)
            signal,extras=originals(args,role,f,donors,ordinary,combined,manifest)
            result["inputs"][role]={**provenance,**extras}
            use=np.ones(len(f["rows"]),dtype=bool)
        saves={}
        measured={}
        for case in tested:
            if case=="parent":
                out=rank(f,None,0.)
            else:
                name,w=case
                out=rank(f,signal[ARMS.index(name)],w)
            validate_lists(f,out)
            label=filename(case)
            saves[label]=out[use]
            measured[label]=metrics(f,out,use)
            if role!="confirmation" and case==chosen and case!="parent":
                measured[label]["paired_vs_r16"]=paired(f,out,700,63351)
        result[role]=measured
        dest=args.out/f"{role}_top50.npz"
        np.savez_compressed(dest,rows=f["rows"][use],**saves)
        result["files"][role]={"sha256":sha(dest),"rows":len(f["rows"][use])}
        print(role, {k:v["official_mix"]["score"] for k,v in measured.items()},flush=True)
    label=filename(chosen)
    promoted=chosen!="parent" and all(result[role][label]["official_mix"]["score"]>result[role]["parent"]["official_mix"]["score"]
                and result[role][label]["official_mix"]["recall"]>=result[role]["parent"]["official_mix"]["recall"] for role in ("confirmation","fixed","reserve"))
    # A combined arm also has to improve upon ordinary at the same score strength.
    if chosen!="parent" and chosen[0] in ("combined","probability_mean"):
        control=filename(("ordinary",chosen[1]))
        promoted &= all(result[role][label]["official_mix"]["score"]>result[role][control]["official_mix"]["score"] for role in ("confirmation","fixed","reserve"))
    result.update(promoted=bool(promoted),seconds=monotonic()-start)
    report(args.out/"metrics.json",result)
    if promoted:
        test,base_proof=read_heads(args,"test")
        ext,src_proof=originals(args,"test",test,donors,ordinary,combined,manifest)
        arm,w=chosen
        out=rank(test,ext[ARMS.index(arm)],w)
        validate_lists(test,out)
        dest=args.out/"official_top50.npz"
        np.savez_compressed(dest,rows=test["rows"],playlist_ids=test["playlist_ids"],parent=test["final_ids"],top50=out)
        changed=np.asarray([np.count_nonzero(~np.isin(a,b)) for a,b in zip(out,test["final_ids"],strict=True)])
        result["official"]={**base_proof,**src_proof,"rank_sha256":sha(dest),"changed_playlists":int(np.count_nonzero(changed)),"new_slots":int(changed.sum())}
        report(args.out/"metrics.json",result)
    print("qualified",promoted,"winner",label,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    for q in ("parent","reserve","heads","r16","ordinary","study","artist","als","out"):
        p.add_argument("--"+q,type=Path,required=True)
    run(p.parse_args())
