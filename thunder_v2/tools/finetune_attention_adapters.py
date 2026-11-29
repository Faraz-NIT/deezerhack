"""Fine-tune an archived cross-encoder with matched head and low-rank attention adapters."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from bag_wider_interest import select_rows
from directional_sequence_control import export, read_panel, score, validate_lists
from item_effect_rerank import rerank
from paired_playlist_score import evaluate


ARMS = ("head_only", "attention_rank8", "attention_rank32", "attention_and_head")
STRENGTHS = (0., .025, .10, .35, 1.)
LIMIT = 8_249_131


class AdaptedLinear(nn.Module):
    def __init__(self, original, rank):
        super().__init__()
        self.original = original
        self.down = nn.Linear(original.in_features,rank,bias=False)
        self.up = nn.Linear(rank,original.out_features,bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, value):
        return self.original(value) + self.up(self.down(value))


def make_model(arm, xenc, warm, tables, data):
    model=xenc.XEnc(warm["cfg"],tables,data.F,data.S,warm["norm"])
    model.load_state_dict(warm["state"])
    model.requires_grad_(False)
    if arm in ("head_only", "attention_and_head"):
        model.head.requires_grad_(True)
    if arm in ("attention_rank8", "attention_rank32", "attention_and_head"):
        rank=32 if arm=="attention_rank32" else 8
        for block in model.blocks:
            block.q=AdaptedLinear(block.q,rank)
            block.v=AdaptedLinear(block.v,rank)
    return model.to("cuda").eval()


class Experiment:
    def __init__(self,args):
        self.args=args
        sys.path.insert(0,str(args.root/"xenc"))
        import xenc
        self.xenc=xenc
        self.warm_path=args.root/"xenc/v3_x3a_f2of5_s0.pt"
        self.warm=torch.load(self.warm_path,map_location="cpu",weights_only=False)
        self.cfg=SimpleNamespace(**self.warm["args"])
        self.tables=xenc.load_tables(self.cfg)
        self.data=xenc.QSet(self.cfg,"holdout")
        if tuple(self.data.fn)!=tuple(self.warm["features"]) or xenc.fold_rows(self.data.Q,5,2)!=(50000,70000):
            raise ValueError("Incompatible archived fold or tabular features")
        self.models={}
        for name in ("original",*ARMS):
            torch.manual_seed(57710)
            self.models[name]=make_model(name,xenc,self.warm,self.tables,self.data)

    def fit(self):
        result={}
        optimizers={}
        for name in ARMS:
            model=self.models[name]
            trainable=[p for p in model.parameters() if p.requires_grad]
            result[name]={"parameters":sum(p.numel() for p in trainable),"epochs":[]}
            optimizers[name]=torch.optim.AdamW(trainable,lr=.00022,weight_decay=.015)
        fit=np.sort(np.random.default_rng(48923).choice(np.arange(50000,60000),6000,replace=False))
        start=monotonic()
        for epoch in range(2):
            losses={name:torch.zeros((),device="cuda") for name in ARMS}
            step=0
            batches=self.xenc.batches(self.data,fit,self.args.batch,True,1.,32999+epoch)
            for batch in self.xenc.prefetch(batches):
                data=self.xenc.gpu(batch)
                valid=(data["cand"]>=0)&(data["cand"]<LIMIT)
                valid &= ~((data["cand"][:,:,None]==data["seeds"][:,None,:]).any(2))
                y=data["y"]&valid
                with torch.no_grad(), torch.autocast("cuda",dtype=torch.bfloat16):
                    initial,_=self.models["original"](data)
                for name,opt in optimizers.items():
                    model=self.models[name]
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        logits,_=model(data)
                    if epoch==0 and step==0 and not torch.allclose(logits[valid],initial[valid],atol=.03,rtol=.003):
                        raise ValueError(f"{name} changed predictions before fine-tuning")
                    logits=logits.float()
                    objective=self.xenc.base_loss(logits,y,valid,"both",self.cfg.bcew)
                    penalty=((logits[valid]-initial[valid].float())**2).mean()
                    loss=objective+.025*penalty
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
                    opt.step()
                    losses[name]+=loss.detach()
                step+=1
            for name in ARMS:
                value=float(losses[name]/step)
                if not np.isfinite(value):
                    raise ValueError("Nonfinite adapter training objective")
                result[name]["epochs"].append(value)
                delta={k:v.detach().cpu() for k,v in self.models[name].named_parameters() if v.requires_grad}
                torch.save({"arm":name,"epoch":epoch+1,"state":delta},self.args.output/(name+".pt"))
            print("epoch",epoch+1,"seconds",round(monotonic()-start,1),{k:v["epochs"][-1] for k,v in result.items()},flush=True)
        with self.warm_path.open("rb") as f:
            source_hash=file_digest(f,"sha256").hexdigest()
        (self.args.output/"training.json").write_text(json.dumps({"source":self.warm_path.name,
            "source_sha256":source_hash,"fit_range":[50000,60000],"fit_playlists":len(fit),
            "steps_per_epoch":step,"arms":result},indent=2))

    @torch.inference_mode()
    def evidence(self,panel,which="holdout",only=None):
        qs=self.data if which=="holdout" else self.xenc.QSet(self.cfg,"test")
        arms=(only,) if only else ARMS
        changes={a:np.zeros_like(panel["scores"],dtype=np.float32) for a in arms}
        rows=panel["rows"]
        offset=0
        for batch in self.xenc.prefetch(self.xenc.batches(qs,rows,self.args.batch)):
            data=self.xenc.gpu(batch)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                original=self.models["original"](data)[0].float().cpu().numpy()
                values={a:self.models[a](data)[0].float().cpu().numpy() for a in arms}
            raw_ids=batch["cand"].numpy()
            for j in range(len(raw_ids)):
                i=offset+j
                valid=(raw_ids[j]>=0)&(raw_ids[j]<LIMIT)
                order=np.flatnonzero(valid)[np.argsort(raw_ids[j,valid],kind="stable")]
                if not len(order):
                    continue
                sorted_ids=raw_ids[j,order]
                target=panel["ids"][i,:panel["lengths"][i]]
                ix=sorted_ids.searchsorted(target).clip(0,len(order)-1)
                present=sorted_ids[ix]==target
                slot=order[ix[present]]
                if len(slot)<5:
                    continue
                old=original[j,slot]
                q10,q90=np.quantile(old,[.10,.90])
                for a in arms:
                    v=values[a][j,slot]-old
                    changes[a][i,np.flatnonzero(present)]=np.clip((v-np.median(v))/max(.1,q90-q10),-1,1)
            offset+=len(raw_ids)
        if offset!=len(rows):
            raise ValueError("Missing cross-encoder evaluation rows")
        return changes


def run(args):
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    exp=Experiment(args)
    exp.fit()
    dev=select_rows(read_panel(args.panels/"development_60000_65000.npz"),62000,65000)
    delta=exp.evidence(dev)
    split=dev["rows"]<63500
    grid={}
    for arm in ARMS:
        for w in STRENGTHS:
            top=rerank(dev,delta[arm],w)
            grid[arm,w]=[score(dev,top,part)["overall"]["score"] for part in (split,~split)]
    arm,w=max(grid,key=lambda k:(grid[k][0],-k[1]))
    confirmed=w>0 and grid[arm,w][1]>grid[arm,0.][1]
    print("development",arm,w,confirmed,grid[arm,w],flush=True)
    fixed=read_panel(args.panels/"validation.npz")
    base=score(fixed,fixed["final_ids"])["overall"]
    if abs(base["score"]-.2278138917706327)>1e-12:
        raise ValueError("Cross-encoder evaluated against wrong parent")
    d=exp.evidence(fixed)
    predictions={a:rerank(fixed,d[a],w or .10) for a in ARMS}
    for ranks in predictions.values():
        validate_lists(fixed,ranks)
    scores={a:score(fixed,v)["overall"] for a,v in predictions.items()}
    promote=confirmed and scores[arm]["score"]>base["score"]
    rt=predictions[arm] if w else fixed["final_ids"]
    report={"development":{str(k):v for k,v in grid.items()},"selected":[arm,w],"confirmed":confirmed,
        "baseline":base,"fixed":scores,"diagnostic_weight":w or .10,"promoted":promote,
        "paired":evaluate(fixed,rt,600,49273)}
    np.savez_compressed(args.output/"fixed.npz",rows=fixed["rows"],parent=fixed["final_ids"],top50=rt)
    if w:
        reserve=read_panel(args.reserve)
        r=rerank(reserve,exp.evidence(reserve,only=arm)[arm],w)
        report["reserve"]=evaluate(reserve,r,400,9628)
    if promote:
        test=read_panel(args.panels/"test.npz")
        tt=rerank(test,exp.evidence(test,"test",arm)[arm],w)
        validate_lists(test,tt)
        if np.any(tt>=LIMIT):
            raise ValueError("Test candidate outside metadata")
        report["csv_sha256"]=export(args.root,args.output/"submission.csv",test,tt)
    (args.output/"metrics.json").write_text(json.dumps(report,indent=2))
    print("fixed",scores,"promotion",promote,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    for field in ("panels","reserve","output"):
        p.add_argument("--"+field,type=Path,required=True)
    p.add_argument("--batch",type=int,default=24)
    run(p.parse_args())
