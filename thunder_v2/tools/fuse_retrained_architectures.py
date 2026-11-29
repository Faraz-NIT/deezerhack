"""Evaluate a single fixed reciprocal-rank ensemble across all supervised architecture studies."""

import argparse
import json
from pathlib import Path

import numpy as np

from bag_wider_interest import select_rows
from directional_sequence_control import export,read_panel,score,validate_lists
from paired_playlist_score import evaluate


FAMILIES=("numemb","towers","poisson","titles","attention")
RANK_VALUE=1./(60+np.arange(1,51))-1./111


def fuse(votes):
    reference=votes[0]
    if any(x.shape!=reference.shape for x in votes):
        raise ValueError("Unequal ranking dimensions")
    result=np.empty_like(reference)
    for i,ballots in enumerate(zip(*votes,strict=True)):
        flat=np.concatenate(ballots)
        tracks,first,inverse=np.unique(flat,return_index=True,return_inverse=True)
        votesum=np.bincount(inverse,weights=np.tile(RANK_VALUE,len(ballots)),minlength=len(tracks))
        # Ties use first appearance, giving the frozen incumbent first priority.
        result[i]=tracks[np.lexsort((first,-votesum))[:50]]
    return result


def run(args):
    args.output.mkdir(parents=True,exist_ok=False)
    recipes={fam:json.loads((args.families/fam/"recipe.json").read_text()) for fam in FAMILIES}
    result={"recipes":recipes,"rule":"One equal vote per architecture family and the frozen incumbent; reciprocal rank k=60, censored below 50, tied by first appearance."}
    panels={"development":args.panels/"development_60000_65000.npz","validation":args.panels/"validation.npz",
            "reserve":args.reserve,"test":args.panels/"test.npz"}
    for name,path in panels.items():
        panel=read_panel(path)
        if name=="development":
            panel=select_rows(panel,62000,65000)
        votes=[panel["final_ids"]]
        for fam in FAMILIES:
            file=args.families/fam/(name+".npz")
            if not file.is_file() and recipes[fam].get("use_parent",False):
                votes.append(votes[0])
                continue
            with np.load(file,allow_pickle=False) as data:
                rows=data["rows"]
                pos=np.searchsorted(rows,panel["rows"])
                if len(np.unique(rows))!=len(rows) or np.any(pos>=len(rows)) or not np.array_equal(rows[pos],panel["rows"]):
                    raise ValueError(f"Unaligned {fam}/{name}")
                ranked=data["top50"][pos]
            validate_lists(panel,ranked)
            if ranked.max()>=8249131:
                raise ValueError(f"Ineligible track in {fam}/{name}")
            votes.append(ranked)
        top=fuse(votes)
        validate_lists(panel,top)
        np.savez_compressed(args.output/(name+".npz"),rows=panel["rows"],parent=panel["final_ids"],top50=top)
        if name=="development":
            split=panel["rows"]<63500
            result[name]={lab:{"parent":score(panel,votes[0],part)["overall"],"ensemble":score(panel,top,part)["overall"]}
                          for lab,part in (("selection",split),("confirmation",~split))}
        elif name=="test":
            if result["promoted"]:
                result["csv_sha256"]=export(args.root,args.output/"submission.csv",panel,top)
        else:
            result[name]=evaluate(panel,top,1000,9537)
            if name=="validation" and abs(result[name]["parent"]["overall"]["score"]-.2278138917706327)>1e-12:
                raise ValueError("Different fixed incumbent")
            if name=="reserve":
                result["promoted"]=all(v["ensemble"]["score"]>v["parent"]["score"] for v in result["development"].values()) and result["validation"]["score_difference"]>0 and result["reserve"]["score_difference"]>0
        print(name,flush=True)
    (args.output/"metrics.json").write_text(json.dumps(result,indent=2))
    print("promotion",result["promoted"],"fixed",result["validation"]["challenger"]["overall"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    for field in ("panels","reserve","output","families"):
        p.add_argument("--"+field,type=Path,required=True)
    run(p.parse_args())
