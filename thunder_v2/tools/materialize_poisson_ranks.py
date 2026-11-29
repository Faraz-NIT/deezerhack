"""Materialize the preselected Poisson architecture arm for a fixed cross-family ensemble."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from entity_collaboration_ranker import Panel
from export_interest_union import load_near
from export_spectral_playlist import atomically, digest, prepare, validate
from graph_union_benchmark import score_top
from poisson_playlist_benchmark import SLICES, read
from poisson_playlist_graph import PANELS, SOURCES
from tail_ceiling import summarize


def run(args):
    report_path=args.graph/"study/metrics.json"
    report=json.loads(report_path.read_text(encoding="utf-8"))
    selected=report["selected"]
    args.output.mkdir(parents=True,exist_ok=False)
    if not selected.startswith(("poisson_rate_","poisson_lift_")) or selected.endswith("0.000"):
        (args.output/"recipe.json").write_text(json.dumps({"selected":"parent","source_selected":selected},indent=2)+"\n",encoding="utf-8")
        return
    label,value=selected.rsplit("_",1)
    slot,amount=SOURCES.index(label),float(value)
    root=args.root
    limit=pq.ParquetFile(root/"proc/track_text.parquet").metadata.num_rows
    near=load_near(root)
    panels={"development":("development_60000_65000",args.heads/"development_60000_65000.npz"),
            "validation":("validation",args.heads/"validation.npz"),"reserve":("reserve_65000_70000",args.reserve),
            "test":("test",args.heads/"test.npz")}
    provenance={}
    for role,(stem,source) in panels.items():
        panel=Panel(source,PANELS[stem],labelled=role!="test")
        if role in ("validation","reserve"):
            old=args.graph/"study"/f"{role}_top50.npz"
            with np.load(old,allow_pickle=False) as archive:
                place=archive["names"].tolist().index(selected)
                ranked=archive["predictions"][place]
                if not np.array_equal(archive["rows"],panel.raw["rows"]) or not np.array_equal(archive["parent"],panel.raw["final_ids"]):
                    raise ValueError("A previously archived arm does not align to the declared native parent.")
        else:
            folder=args.graph/"official" if role=="test" else args.graph
            signals=read(folder/f"{stem}.npz",panel,limit)
            ranked=prepare(panel,signals,near,slot,amount,None)["final_ids"]
            if role=="development":
                result=np.asarray([score_top(t,r)[0] for t,r in zip(panel.hidden,ranked,strict=True)])
                for label,section in SLICES:
                    fresh=summarize(result[section],panel.raw["scenario"][section])["overall"]["score"]
                    prior=report["development"][selected][label]["metrics"]["score"]
                    if abs(fresh-prior)>1e-12:
                        raise ValueError("Independent exact development split replay disagrees with recorded selection or confirmation.")
        validate(panel,{"final_ids":ranked},limit)
        dest=args.output/f"{role}.npz"
        atomically(dest,{"rows":panel.raw["rows"],"top50":ranked})
        provenance[role]={"sha256":digest(dest),"input_head_sha256":digest(source),
                          "rows":[int(panel.raw["rows"][0]),int(panel.raw["rows"][-1])+1]}
    recipe={"selected":selected,"standalone_promoted":report["promoted"],"selection_rows":report["selection_rows"],
            "selection_score":report["development"][selected]["selection"]["metrics"]["score"],
            "confirmation_score":report["development"][selected]["confirmation"]["metrics"]["score"],
            "validation_score":report["validation"][selected]["metrics"]["overall"]["score"],
            "reserve_score":report["corrected_reserve"][selected]["metrics"]["overall"]["score"],
            "parent_manifest_sha256":digest(args.heads/"manifest.json"),"factor_sha256":digest(args.graph/"poisson_factors.npz"),
            "study_sha256":digest(report_path),"files":provenance}
    pending=args.output/"recipe.pending"
    pending.write_text(json.dumps(recipe,indent=2)+"\n",encoding="utf-8")
    pending.replace(args.output/"recipe.json")
    print(json.dumps({"selected":selected,"standalone_promoted":report["promoted"],"output":str(args.output)}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    for name in ("heads","reserve","graph","output"):
        p.add_argument("--"+name,type=Path,required=True)
    run(p.parse_args())


if __name__=="__main__":
    main()
