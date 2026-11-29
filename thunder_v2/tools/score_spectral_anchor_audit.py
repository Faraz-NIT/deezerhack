"""Apply the saved spectral graph to a residual-anchored development panel."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from cache_interest_width_heads import write_panel
from directional_sequence_control import read_panel, score
from entity_collaboration_ranker import Panel
from export_interest_union import load_near
from export_spectral_playlist import prepare, validate
from spectral_playlist_benchmark import ARMS, read
from spectral_playlist_graph import run as render


def main(args):
    root=args.root
    w=root/"experiment_parallel/research_next"
    parent=w/"metadata_spectral_interest_heads"
    basis=parent/"basis.npz"
    manifest=json.loads((parent/"manifest.json").read_text())
    start,stop=(65000,70000) if args.reserve else (60000,65000)
    name="reserve_65000_70000" if args.reserve else "development_60000_65000"
    args.output.mkdir(parents=True,exist_ok=True)
    device="cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=55*1024**3 else "cpu"
    render(SimpleNamespace(root=root,threads=2,batch=64,device=device,vocabulary=262144,rank=192,power=4,
        basis=basis,output=args.output/"graph",heads=args.heads,panels=[name],save_basis=False))
    panel=Panel(args.heads/(name+".npz"),np.arange(start,stop))
    data=read(args.output/"graph"/(name+".npz"),panel,manifest["metadata_count"])
    near=load_near(root)
    result=prepare(panel,data,near,ARMS.index(manifest["graph_source"]),manifest["blend_amount"],None)
    validate(panel,result,manifest["metadata_count"])
    dest=args.output/(name+".npz")
    write_panel(dest,result,near)
    legacy=read_panel(parent/(name+".npz"))
    rows=result["rows"]
    report={"rows":[start,stop],"device":device,"complete":True,"parent_validation_score":manifest["validation_score"]}
    splits=(("reserve",np.ones(len(rows),bool)),) if args.reserve else (("selection",(rows>=62000)&(rows<63500)),("confirmation",rows>=63500))
    for label,sel in splits:
        report[label]={key:score(f,f["final_ids"],sel)["overall"] for key,f in (("legacy",legacy),("deployed_anchor",result))}
    report["changed_rankings"]=int(np.any(legacy["final_ids"]!=result["final_ids"],axis=1).sum())
    (args.output/"comparison.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--heads",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--reserve",action="store_true")
    main(p.parse_args())
