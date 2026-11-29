"""Replay the deployed six-ranker blend on development and retain its candidate scores."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cache_interest_width_heads import digest, update_manifest, write_panel
from directional_sequence_control import read_panel, score
from export_interest_union import load_near
from publish_bag_heads import replace_heads
from select_ranker_library import LIBRARY, Library, rank
from train_neural_union import HEAD, canonical


def run(args):
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=False)
    development="reserve_65000_70000.npz" if args.reserve else "development_60000_65000.npz"
    source=json.loads((args.parent / "manifest.json").read_text())
    audit=json.loads(args.audit.read_text())
    raw_hash,spectral_hash=digest(args.raw_residual),digest(args.corrected)
    if not source["complete"]:
        raise ValueError("Incomplete parent")
    if not args.reserve and (spectral_hash!=audit["corrected_parent_sha256"] or raw_hash!=audit["raw_residual_sha256"]):
        raise ValueError("Development inputs differ from the audited spectral parent")
    dev=read_panel(args.corrected)
    if args.reserve:
        if not audit["complete"] or audit["rows"]!=[65000,70000] or not np.array_equal(dev["rows"],np.arange(65000,70000)):
            raise ValueError("Reserve ancestor coverage differs")
        prior=score(dev,dev["final_ids"])["overall"]
        if any(abs(v-audit["reserve"]["deployed_anchor"][k])>1e-12 for k,v in prior.items()):
            raise ValueError("Corrected reserve ancestor does not reproduce")
    lib=Library(args)
    near=load_near(args.root)
    with np.load(args.raw_residual) as z:
        if not np.array_equal(z["rows"],dev["rows"]):
            raise ValueError("Different development playlists")
        anchor=[]
        for row,ids,values in zip(dev["rows"],z["ids"],z["scores"],strict=True):
            valid=(ids>=0)&(ids<args.catalog_limit)
            anchor.append(canonical(ids[valid],values[valid],lib.store.seeds(row),HEAD))
    bank=lib.build(dev, original=False, base_override=anchor)
    heads=[]
    final=rank(dev,bank,near,np.full(len(LIBRARY),.15/len(LIBRARY)),restore=heads)
    replace_heads(dev,heads,final)
    if np.any(dev["ids"]>=args.catalog_limit) or np.any(final<0):
        raise ValueError("Library produced an ineligible candidate")
    halves=((dev["rows"]>=62000)&(dev["rows"]<63500),dev["rows"]>=63500)
    expected=[] if args.reserve else audit["residual_aligned"]["0.15"]
    if not args.reserve:
        for subset,ref in zip(halves,expected,strict=True):
            actual=score(dev,final,subset)["overall"]
            for k in ("ndcg","recall","score"):
                if abs(actual[k]-ref[k])>1e-12:
                    raise ValueError(f"Audited {k} differs")
    out=args.output/development
    write_panel(out,dev,near)
    for fname in source["files"]:
        if fname!=development:
            (args.output/fname).symlink_to((args.parent/fname).resolve(strict=True))
    key="reserve_replay" if args.reserve else "development_replay"
    source[key]={"replaces_sha256":source["files"][development]["sha256"],
        "residual":raw_hash,"spectral":spectral_hash,"verified_half_metrics":expected}
    info=source["files"][development]
    info["sha256"]=digest(out)
    info["score"]=score(dev,final)["overall"]
    if "bytes" in info:
        info["bytes"]=out.stat().st_size
    update_manifest(args.output/"manifest.json",source)
    print(json.dumps({"development":info,"validation_score":source["validation_score"]}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    for name in ("parent","corrected","audit","raw-residual","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--device",default="cuda")
    p.add_argument("--reserve",action="store_true")
    p.add_argument("--catalog-limit",type=int,default=8249131)
    run(p.parse_args())
