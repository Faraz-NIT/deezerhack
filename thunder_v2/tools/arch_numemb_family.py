"""Stage the preselected neural architecture's rankings for a fixed cross-family ensemble."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from arch_numemb_ranker import EXPECTED, LIMIT, NumericRanker, RowArray
from bag_wider_interest import select_rows
from cache_interest_width_heads import digest, update_manifest
from directional_sequence_control import read_panel, validate_lists
from export_interest_union import load_near
from select_ranker_library import CatalogJoinedStore
from train_harmonic_lambdamart import ranks
from train_tabm_interest import Anchor, Predictor, prepare_test


def main(args):
    args.out.mkdir(parents=True,exist_ok=False)
    args.catalog_limit=LIMIT
    args.threads=2
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.10)
    report=json.loads((args.results/"metrics.json").read_text())
    arm,strength=report["selected"]
    if report["parent_score"]!=EXPECTED or arm=="mean":
        raise ValueError("Expected the independently preselected individual architecture")
    store=CatalogJoinedStore(args.root,LIMIT)
    near=load_near(args.root)
    source=Anchor(args.root,2)
    weights=args.results/(arm+".pt")
    state=torch.load(weights,map_location="cpu",weights_only=True)
    model=NumericRanker(state["quantiles"],arm)
    model.load_state_dict(state["state"])
    models={"width":state["width"],arm:Predictor(model.cuda(),torch.device("cuda"))}
    files={}
    for label,panel_name in (("development","development_60000_65000"),("validation","validation"),("reserve","reserve_65000_70000"),("test","test")):
        directory=args.reserve if label=="reserve" else args.heads
        panel=read_panel(directory/(panel_name+".npz"))
        if label in ("validation","reserve"):
            cache=args.results/("fixed_ranks.npz" if label=="validation" else "reserve_ranks.npz")
            with np.load(cache) as z:
                if not np.array_equal(z["rows"],panel["rows"]):
                    raise ValueError("Frozen rank cache changed")
                top=z[arm].copy()
        else:
            if label=="development":
                panel=select_rows(panel,62000,65000)
                with np.load(args.raw_dev) as z:
                    store.winning_ids=RowArray(z["rows"],z["ids"])
                    store.winning_scores=RowArray(z["rows"],z["scores"])
            else:
                prepare_test(args,store,panel)
            top=ranks(store,source,models,panel,near,[(arm,strength)],original=True,catalog_limit=LIMIT,
                      predict=Predictor.predict)[0]
        validate_lists(panel,top)
        if top.max()>=LIMIT:
            raise ValueError("Ineligible metadata track")
        saved=args.out/(label+".npz")
        np.savez_compressed(saved,rows=panel["rows"],top50=top)
        files[label]={"count":len(top),"sha256":digest(saved)}
    update_manifest(args.out/"recipe.json",dict(name="numemb",selected=[arm,strength],confirmed=report["confirmed"],
                    parent=EXPECTED,selection_rows=[62000,63500],confirmation_rows=[63500,65000],
                    model=weights.name,weights_sha256=digest(weights),files=files))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("/dev/shm/deezer_arch_family_ranks/numemb"))
    p.add_argument("--heads",type=Path,default=Path("/dev/shm/deezer_native_sl001_round13_heads"))
    p.add_argument("--reserve",type=Path,default=Path("/dev/shm/deezer_native_aligned_reserve_r13"))
    p.add_argument("--raw-dev",type=Path,default=Path("/dev/shm/deezer_residual_anchor_60000_65000.npz"))
    main(p.parse_args())
