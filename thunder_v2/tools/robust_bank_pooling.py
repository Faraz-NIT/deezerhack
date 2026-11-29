"""Compare fixed-budget robust pooling inside the frozen six-ranker library."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from bag_wider_interest import select_rows
from directional_sequence_control import score, validate_lists
from export_interest_union import load_near
from export_native_residual import digest, atomically
from paired_playlist_score import evaluate
from scenario_union import write_submission
from select_ranker_library import LIBRARY, Library
from train_neural_union import HEAD, canonical


TOTAL=.15
DEV="development_60000_65000.npz"
EXTRA="development_70000_80000.npz"
FIXED="validation.npz"
RESERVE="reserve_65000_70000.npz"
TEST="test.npz"
BASE="parent_equal"
POOLS=(BASE,"trim_one","median","winsor_one","top_two","half_trim_one","half_median",*(f"only_{name}" for name in LIBRARY))


def read(path):
    with np.load(path,allow_pickle=False) as data:
        return {name:data[name] for name in data.files}


def verify_files(folder,metadata,names):
    if not metadata["complete"]:
        raise ValueError("An exact frozen parent manifest is required.")
    for name in names:
        if digest(folder/name)!=metadata["files"][name]["sha256"]:
            raise ValueError(f"The frozen input {folder/name} disagrees with the manifest.")


def pool(values,method):
    uniform=values.mean(axis=0)
    if method==BASE:
        return uniform
    if method.startswith("only_"):
        return values[LIBRARY.index(method.removeprefix("only_"))]
    ordered=np.sort(values,axis=0)
    if method in ("trim_one","half_trim_one"):
        agreed=ordered[1:-1].mean(axis=0)
    elif method in ("median","half_median"):
        agreed=ordered[2:4].mean(axis=0)
    elif method=="winsor_one":
        agreed=(ordered[1:-1].sum(axis=0)+ordered[1]+ordered[-2])/len(values)
    elif method=="top_two":
        agreed=ordered[-2:].mean(axis=0)
    else:
        raise ValueError(f"Unknown pool {method}.")
    return (uniform+agreed)/2 if method.startswith("half_") else agreed


def same_rows(left,right):
    return all(np.array_equal(left[name],right[name]) for name in ("rows","scenario","seed_ptr","seed_idx","near_ids","near_scores","near_weights"))


def fixed_alignment(library,args,name,dev_only):
    current=read(args.parent/name)
    equal=read(args.equal/name)
    if not same_rows(current,equal):
        raise ValueError("The native publication changed the incoming sparse actions or seed rows.")
    ancestor=read(args.dev_ancestor if name==DEV else args.ancestor/name)
    if not same_rows(equal,ancestor):
        raise ValueError(f"Saved pre-bank context does not align on {name}.")
    if dev_only:
        current,equal,ancestor=(select_rows(x,62_000,65_000) for x in (current,equal,ancestor))
    official=name==TEST
    output=None
    if official:
        output=library.test(ancestor)
    override=None
    if name==DEV:
        corrected=read(args.dev_residual)
        where=np.searchsorted(corrected["rows"],current["rows"])
        if np.any(where>=len(corrected["rows"])) or not np.array_equal(corrected["rows"][where],current["rows"]):
            raise ValueError("The aligned upstream development logits do not cover these rows.")
        override=[]
        for row,idx in zip(current["rows"],where,strict=True):
            ids,values=corrected["ids"][idx],corrected["scores"][idx]
            valid=(ids>=0)&(ids<args.catalog_limit)
            override.append(canonical(ids[valid],values[valid],library.store.seeds(row),HEAD))
    bank=library.build(ancestor,original=name in (TEST,FIXED),base_override=override)
    weights=np.full(len(LIBRARY),TOTAL/len(LIBRARY))
    weights=np.r_[1-weights.sum(),weights]
    aligned=[]
    for i,(ids,score_bank) in enumerate(bank):
        length,current_length=int(equal["lengths"][i]),int(current["lengths"][i])
        published=equal["ids"][i,:length]
        same=weights@score_bank
        ordering=np.argsort(-same,kind="stable")
        if (len(ids)!=length or not np.array_equal(ids[ordering],published)
                or not np.allclose(same[ordering],equal["scores"][i,:length],rtol=0,atol=1e-11)):
            raise ValueError(f"The original equal-bank scores failed exact replay for {name} row {current['rows'][i]}.")
        observed=current["ids"][i,:current_length]
        sort_ids=np.argsort(ids)
        p=sort_ids[np.searchsorted(ids[sort_ids],observed).clip(max=len(ids)-1)]
        if current_length!=length or not np.array_equal(ids[p],observed):
            raise ValueError("The native publication changed the complete candidate universe.")
        aligned.append(score_bank[1:,p])
    return current,aligned,output


def apply(panel,aligned,near,method,return_scores=False):
    original=panel["final_ids"]
    ranks=original.copy()
    updated=[]
    for i,rankers in enumerate(aligned):
        length=int(panel["lengths"][i])
        ids=panel["ids"][i,:length]
        native=panel["scores"][i,:length]
        sparse=panel["near_ids"][i]
        votes=panel["near_scores"][i]
        weight=panel["near_weights"][i]
        prior=near.rank_candidates(ids,native,sparse,votes,[weight])[0] if weight else ids[:50]
        if not np.array_equal(prior,original[i]):
            raise ValueError("The native baseline and exact sparse ranking disagree.")
        if method==BASE:
            if return_scores:
                updated.append((ids,native))
            continue
        values=native+TOTAL*(pool(rankers,method)-rankers.mean(axis=0))
        order=np.argsort(-values,kind="stable")
        head,raw=ids[order],values[order]
        ranks[i]=near.rank_candidates(head,raw,sparse,votes,[weight])[0] if weight else head[:50]
        if return_scores:
            updated.append((head,raw))
    return ranks,updated


def measured(panel,bank,near,keys):
    scores={}
    ranks={}
    for method in keys:
        pred,_=apply(panel,bank,near,method)
        validate_lists(panel,pred)
        scores[method]=score(panel,pred)["overall"]
        ranks[method]=pred
    return scores,ranks


def publication(args,library,near,report):
    target=args.successor
    target.mkdir(parents=True,exist_ok=False)
    files={}
    method=report["selected"]
    with np.load(args.output/"validation_top50.npz",allow_pickle=False) as result:
        already=result[method]
    for name in (DEV,EXTRA,FIXED,RESERVE,TEST):
        panel,bank,test=fixed_alignment(library,args,name,False)
        ranks,heads=apply(panel,bank,near,method,return_scores=True)
        validate_lists(panel,ranks)
        if np.any(ranks>=args.catalog_limit):
            raise ValueError("Official output contains a recording outside the original metadata catalog.")
        if name==FIXED and not np.array_equal(already,ranks):
            raise ValueError("Publication disagrees with the pinned 10,000 selected fixed ranks.")
        frame=dict(panel)
        frame["ids"],frame["scores"]=panel["ids"].copy(),panel["scores"].copy()
        frame["final_ids"]=ranks
        for i,(ids,values) in enumerate(heads):
            frame["ids"][i,:len(ids)],frame["scores"][i,:len(ids)]=ids,values
        metadata={"rows":[int(panel["rows"][0]),int(panel["rows"][-1])+1],"parent_sha256":digest(args.parent/name)}
        if name==TEST:
            catalog,playlists=test
            from types import SimpleNamespace
            store=SimpleNamespace(masks={key:frame[key] for key in ("seed_ptr","seed_idx")})
            checksum=write_submission(args.root,target/"submission.csv",store,catalog,playlists,ranks)
            frame["submission_sha256"]=np.asarray(checksum)
            metadata["score"]=None
        else:
            metadata["metrics"]=score(panel,ranks)["overall"]
            metadata["score"]=metadata["metrics"]["score"]
        file=target/name
        atomically(file,frame)
        metadata.update({"sha256":digest(file),"bytes":file.stat().st_size})
        files[name]=metadata
        print(f"Published {name}",flush=True)
    manifest={"complete":True,"selected":method,"metadata_count":args.catalog_limit,"catalog_limit":args.catalog_limit,
              "validation_score":files[FIXED]["score"],"test_sha256":checksum,"files":files,
              "parent_manifest":str(args.parent/"manifest.json"),"parent_manifest_sha256":digest(args.parent/"manifest.json"),
              "metrics_sha256":digest(args.output/"metrics.json"),"train_model_changes":False,"bank_total":TOTAL,
              "residual":"native_parent + .15 * (robust_bank - arithmetic_mean_bank)","models":report["models"]}
    pending=target/"manifest.pending"
    pending.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    pending.replace(target/"manifest.json")
    print(json.dumps({"csv_sha256":checksum,"published":str(target)}),flush=True)


def run(args):
    start=monotonic()
    torch.set_num_threads(args.threads)
    if args.device=="cuda" and torch.cuda.mem_get_info()[0]<55*1024**3:
        raise RuntimeError("Wait for 55 GiB free before replaying the original bank on the shared GPU.")
    for folder in (args.parent,args.equal,args.ancestor):
        manifest=json.loads((folder/"manifest.json").read_text())
        verify_files(folder,manifest,(DEV,EXTRA,FIXED,RESERVE,TEST))
    correct=json.loads((args.equal/"manifest.json").read_text())["development_replay"]
    if digest(args.dev_ancestor)!=correct["spectral"] or digest(args.dev_residual)!=correct["residual"]:
        raise ValueError("The aligned development ancestor hashes differ from the published equal baseline.")
    args.output.mkdir(parents=True,exist_ok=True)
    library=Library(args)
    near=load_near(args.root)
    model_hashes={str(path):digest(path) for path in library.dependencies()}
    expected=json.loads((args.equal/"manifest.json").read_text())["models"]
    if model_hashes!=expected:
        raise ValueError("The original six-ranker library weights differ from the saved checkpoint.")
    if args.publish_only:
        report=json.loads((args.output/"metrics.json").read_text())
        if not report["promoted"]:
            raise ValueError("No frozen developmental and fixed winner is available to publish.")
        publication(args,library,near,report)
        return
    dev,components,_=fixed_alignment(library,args,DEV,True)
    first=dev["rows"]<63_500
    ds={}
    for method in POOLS:
        ranks,_=apply(dev,components,near,method)
        ds[method]={name:score(dev,ranks,part)["overall"] for name,part in (("selection",first),("confirmation",~first))}
    selected=max(POOLS,key=lambda method:(ds[method]["selection"]["score"],method==BASE))
    confirm=selected!=BASE and ds[selected]["confirmation"]["score"]>ds[BASE]["confirmation"]["score"]
    record={"development":ds,"selected":selected,"confirmed":bool(confirm),"models":model_hashes,"bank":LIBRARY,"bank_total":TOTAL,
            "selection_rows":[62_000,63_500],"confirmation_rows":[63_500,65_000],"parent_sha256":digest(args.parent/"manifest.json"),
            "controls":POOLS,"existing_mean_replay_verified":True}
    (args.output/"development.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
    print(f"Aligned selection chose {selected}, confirmed={confirm}",flush=True)
    del components
    validation,components,_=fixed_alignment(library,args,FIXED,False)
    fixed,ranked=measured(validation,components,near,POOLS)
    if abs(fixed[BASE]["score"]-args.reference)>1e-12:
        raise ValueError("The common native residual comparator did not replay exactly.")
    np.savez_compressed(args.output/"validation_top50.npz",rows=validation["rows"],**ranked)
    paired={name:evaluate(validation,pred) for name,pred in ranked.items() if name!=BASE}
    del components
    baseline_reserve,reserve_components,_=fixed_alignment(library,args,RESERVE,False)
    reserve,reserve_ranks=measured(baseline_reserve,reserve_components,near,POOLS)
    np.savez_compressed(args.output/"reserve_top50.npz",rows=baseline_reserve["rows"],**reserve_ranks)
    reserve_paired=evaluate(baseline_reserve,reserve_ranks[selected])
    record.update({"validation":fixed,"validation_paired":paired,"reserve":reserve,"selected_reserve_paired":reserve_paired,
                   "reserve_used_for_selection":False,"reserve_parent_sha256":digest(args.parent/RESERVE),
                   "promoted":bool(confirm and fixed[selected]["score"]>args.reference),"seconds":monotonic()-start})
    (args.output/"metrics.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"fixed":fixed,"selected":selected,"promoted":record["promoted"],"reserve":reserve}),flush=True)
    if args.successor and record["promoted"]:
        publication(args,library,near,record)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.home()/"dz")
    for path in ("parent","equal","ancestor","dev_ancestor","dev_residual","output"):
        parser.add_argument("--"+path.replace("_","-"),type=Path,required=True)
    parser.add_argument("--successor",type=Path)
    parser.add_argument("--reference",type=float,default=.2278138917706327)
    parser.add_argument("--catalog-limit",type=int,default=8249131)
    parser.add_argument("--threads",type=int,choices=(1,2),default=2)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--publish-only",action="store_true")
    args=parser.parse_args()
    if args.publish_only and not args.successor:
        parser.error("Publication needs a new successor directory.")
    run(args)


if __name__=="__main__":
    main()
