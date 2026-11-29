"""Render the development-selected title or cross-encoder variant for rank fusion."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bag_wider_interest import select_rows
from directional_sequence_control import read_panel,validate_lists
from item_effect_rerank import rerank


@torch.no_grad()
def run(args):
    metrics=json.loads((args.results/"metrics.json").read_text())
    arm,*settings=metrics["selected"]
    enabled=arm not in ("parent","permuted_titles") and settings[-1]>0
    args.output.mkdir(parents=True,exist_ok=False)
    recipe={"family":args.family,"selected":metrics["selected"],"use_parent":not enabled}
    if enabled:
        if args.family=="titles":
            from evaluate_title_architectures import Bank,rankings
            model=Bank(args)
            def render(panel,official):
                corrections,_=model.evidence(panel,official)
                return rankings(panel,corrections,arm,*settings)
        else:
            from finetune_attention_adapters import Experiment
            model=Experiment(args)
            state=torch.load(args.results/(arm+".pt"),map_location="cpu",weights_only=True)
            restored=model.models[arm].load_state_dict(state["state"],strict=False)
            if restored.unexpected_keys or set(state["state"])!={k for k,p in model.models[arm].named_parameters() if p.requires_grad}:
                raise ValueError("Adapter state differs from selected architecture")
            def render(panel,official):
                d=model.evidence(panel,"test" if official else "holdout",only=arm)
                return rerank(panel,d[arm],settings[0])
        panels={"development":args.panels/"development_60000_65000.npz",
                "validation":args.panels/"validation.npz","reserve":args.reserve,"test":args.panels/"test.npz"}
        for name,path in panels.items():
            panel=read_panel(path)
            if name=="development":
                panel=select_rows(panel,62000,65000)
            if name=="validation":
                with np.load(args.results/"fixed.npz") as earlier:
                    if not np.array_equal(panel["final_ids"],earlier["parent"]):
                        raise ValueError("Earlier comparison used a different native parent")
                    top=earlier["top50"]
            else:
                top=render(panel,name=="test")
            validate_lists(panel,top)
            np.savez_compressed(args.output/(name+".npz"),rows=panel["rows"],top50=top)
    (args.output/"recipe.json").write_text(json.dumps(recipe,indent=2))
    print(recipe,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--family",choices=("titles","attention"),required=True)
    for field in ("panels","reserve","output","results"):
        p.add_argument("--"+field,type=Path,required=True)
    p.add_argument("--models",type=Path)
    p.add_argument("--basis",type=Path)
    p.add_argument("--batch",type=int,default=24)
    run(p.parse_args())
