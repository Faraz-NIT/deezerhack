"""Render the already-selected tower slate recipe on four common ensemble panels."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from directional_sequence_control import read_panel,validate_lists
from evaluate_retrained_towers import correction,parent
from item_effect_rerank import rerank
from retrain_residual_towers import AUDIO,COLLAB,ITEM_WIDTH,WIDTH,Model,cpu_load,cuda,save_json,sha,unit


class LocalFeatures:
    def __init__(self,keys,features):
        self.keys=cuda(keys).long()
        self.values=features

    def __getitem__(self,index):
        return self.values[torch.searchsorted(self.keys,index)]


def build(args,keys):
    with np.load(args.fit/"projection.npz") as z:
        center,P,cm,C=[cuda(z[k],torch.float32) for k in ("center","P","cm","C")]
    proc=args.root/"proc"
    emb=cpu_load(args.root/"nn/out_v2/item_emb.npy")
    collab=cpu_load(proc/"collab_i8.npy");scale=cpu_load(proc/"collab_scale.npy")
    audio=cpu_load(proc/"audio_pca128.npy");present=cpu_load(proc/"audio_has.npy")
    popularity=cpu_load(proc/"track_poprank.npy")
    with np.load(args.root/"feat/item_stats.npz") as z: counts=z["cnt"]
    feats=torch.empty((len(keys),ITEM_WIDTH),dtype=torch.float16,device="cuda")
    for lo in range(0,len(keys),32768):
        s=slice(lo,min(lo+32768,len(keys)));idx=keys[s]
        a=unit((cuda(emb[idx],torch.float32)-center)@P)*WIDTH**.5
        cs=cuda(scale[idx],torch.float32)
        c=unit((cuda(collab[idx],torch.float32)*cs[:,None]-cm)@C)*COLLAB**.5
        c*=cs.gt(0)[:,None]
        has=cuda(present[idx]).bool()
        au=unit(cuda(audio[idx,:AUDIO],torch.float32))*AUDIO**.5*has[:,None]
        fields=torch.stack([cuda(np.log1p(counts[idx])/8,torch.float32),
                            cuda(np.log1p(np.maximum(popularity[idx],0))/14,torch.float32),cs.gt(0),has],1)
        feats[s]=torch.cat((a,c,au,fields),1).half()
    return SimpleNamespace(feat=LocalFeatures(keys,feats),proj=P)


def run(args):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(1.8*1024**3/torch.cuda.get_device_properties(0).total_memory)
    args.out.mkdir(parents=True,exist_ok=False)
    study=json.loads(args.study.read_text())
    arm,weight=study["selected"]
    windows={"development":"development_60000_65000","validation":"validation","reserve":"reserve_65000_70000","test":"test"}
    keys=[np.array([0],dtype=np.int32)]
    for n in windows.values():
        with np.load(parent(args,n)) as z:
            ids=np.unique(z["ids"])
            keys.append(ids[ids>=0])
    gallery=build(args,np.unique(np.concatenate(keys)))
    state=torch.load(args.fit/(arm+".pt"),map_location="cpu",weights_only=True)
    model=Model(arm);model.load_state_dict(state["state"]);model=model.cuda().eval()
    report={"family":"two-tower same-slate residual","selected":[arm,weight],"selected_using":[62000,63500],
            "frozen_selection_sha256":sha(args.study),"model_sha256":sha(args.fit/(arm+".pt")),"files":{}}
    for label,name in windows.items():
        f=read_panel(parent(args,name))
        q=cpu_load(args.root/"nn/out_v2"/("q_test.npy" if label=="test" else "q_holdout.npy"))
        raw=correction(f,{arm:model},gallery,q)[arm]
        ranks=rerank(f,raw,weight)
        validate_lists(f,ranks)
        if label=="validation":
            with np.load(args.study.with_name("validation_top50.npz")) as old:
                if not np.array_equal(old[arm],ranks):
                    raise ValueError("Compact item rendering disagrees with original fixed rankings")
        out=args.out/(label+".npz")
        np.savez_compressed(out,rows=f["rows"],top50=ranks)
        report["files"][label]={"sha256":sha(out),"rows":len(ranks),"parent":str(parent(args,name))}
        print("exported",label,len(ranks),flush=True)
    report["peak_reserved_gib"]=torch.cuda.max_memory_reserved()/1024**3
    save_json(args.out/"recipe.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--fit",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--study",type=Path,default=Path("/dev/shm/deezer_arch_towers_eval/same_slate.json"))
    p.add_argument("--parent",type=Path,default=Path("/dev/shm/deezer_native_sl001_round13_heads"))
    p.add_argument("--reserve",type=Path,default=Path("/dev/shm/deezer_native_aligned_reserve_r13/reserve_65000_70000.npz"))
    run(p.parse_args())
