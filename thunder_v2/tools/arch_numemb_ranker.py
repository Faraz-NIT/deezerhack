"""Train scalar and learned periodic numerical encoders on identical playlist slates."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bag_wider_interest import select_rows
from cache_interest_width_heads import digest, update_manifest
from directional_sequence_control import export, read_panel, score, validate_lists
from export_interest_union import load_near
from paired_playlist_score import evaluate
from select_ranker_library import CatalogJoinedStore
from train_harmonic_lambdamart import ranks, shortlist
from train_tabm_interest import Anchor, Predictor, prepare_test, ranking_loss


ARMS = ("scalar", "scalar_matched", "periodic_smooth", "periodic_fine")
SEED = 93721
WIDTH = 96
FREQUENCIES = 4
MIXES = (.015,.05,.12,.25)
LIMIT = 8249131
EXPECTED = .2278138917706327


class NumericRanker(nn.Module):
    def __init__(self, quantiles, arm):
        super().__init__()
        q = torch.as_tensor(quantiles)
        columns = len(q)
        self.register_buffer("median", (q[:,3]+q[:,4])*.5)
        scale = q[:,5]-q[:,2]
        scale = torch.where(scale>1e-4,scale,(q[:,7]-q[:,0])*.25)
        self.register_buffer("scale",torch.where(scale>1e-4,scale,torch.ones_like(scale)))
        self.periodic = arm.startswith("periodic")
        if self.periodic:
            spread = .35 if arm=="periodic_smooth" else 1.5
            self.omega = nn.Parameter(torch.randn(columns,FREQUENCIES)*spread)
        scalar_inputs = columns*2
        periodic_inputs = columns*(2+2*FREQUENCIES)
        inputs = periodic_inputs if self.periodic else scalar_inputs
        hidden = WIDTH
        if arm=="scalar_matched":
            target = periodic_inputs*WIDTH+WIDTH**2+3*WIDTH+columns*FREQUENCIES
            hidden = round((-(scalar_inputs+3)+math.sqrt((scalar_inputs+3)**2+4*target))/2)
        self.project = nn.Linear(inputs,hidden)
        self.hidden = nn.Linear(hidden,hidden)
        self.head = nn.Linear(hidden,1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, numeric):
        ok = numeric.isfinite()
        x = ((torch.where(ok,numeric.float(),self.median)-self.median)/self.scale).clamp(-6,6)
        encoded = [x,(~ok).float()]
        if self.periodic:
            angle = x.unsqueeze(-1)*self.omega*(2*math.pi)
            encoded.extend([angle.sin().flatten(-2),angle.cos().flatten(-2)])
        value=F.dropout(F.silu(self.project(torch.cat(encoded,dim=-1))),.08,self.training)
        value=F.dropout(F.silu(self.hidden(value)),.08,self.training)
        return self.head(value).float()


def train(args, arms=ARMS, builder=NumericRanker, paper="https://arxiv.org/abs/2203.05556"):
    prepared=json.loads((args.data/"ready.json").read_text())
    args.out.mkdir(parents=True,exist_ok=False)
    if torch.cuda.mem_get_info()[0]<10*1024**3:
        raise RuntimeError("Insufficient capacity for a matched training run")
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.10)
    rows=np.load(args.data/"rows.npy")
    if len(rows)!=24000 or sha256(rows.astype("<i8").tobytes()).hexdigest()!=prepared["rows_sha256"]:
        raise ValueError("Prepared rows differ from the frozen fit split")
    inputs=tuple(torch.as_tensor(np.load(args.data/(name+".npy")),device="cuda")
                 for name in ("numeric","labels","anchor","weights"))
    quantiles=np.load(args.data/"quantiles.npy")
    record=dict(**prepared,batch=args.batch,epochs=args.epochs,optimizer="AdamW",learning_rate=.0008,
                weight_decay=.02,loss="listwise + 0.25 weighted BCE with frozen anchor",arms={},
                paper=paper)
    for arm in arms:
        torch.manual_seed(SEED)
        model=builder(quantiles,arm).cuda()
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.02)
        history=[]
        started=monotonic()
        for epoch in range(args.epochs):
            order=torch.randperm(len(rows),device="cuda",generator=torch.Generator(device="cuda").manual_seed(SEED+epoch))
            losses=[]
            for batch in order.split(args.batch):
                numeric,labels,base,weight=(t[batch] for t in inputs)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    loss=ranking_loss(model(numeric),base,labels,weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step()
                losses.append(loss.detach())
            history.append(float(torch.stack(losses).mean()))
            print(arm,"epoch",epoch+1,"loss",history[-1],flush=True)
        if not np.isfinite(history).all():
            raise ValueError("Nonfinite training loss")
        artifact=args.out/(arm+".pt")
        torch.save({"state":{k:v.detach().cpu() for k,v in model.state_dict().items()},
                    "quantiles":torch.as_tensor(quantiles),"arm":arm,"width":prepared["width"]},artifact)
        record["arms"][arm]=dict(parameters=sum(p.numel() for p in model.parameters()),loss=history,
                                 sha256=digest(artifact),seconds=monotonic()-started)
        update_manifest(args.out/"training.json",record)
        del optimizer,model
    record["peak_gpu_bytes"]=torch.cuda.max_memory_allocated()
    update_manifest(args.out/"training.json",record)


class RowArray:
    def __init__(self,rows,data):
        self.start=int(rows[0])
        if not np.array_equal(rows,self.start+np.arange(len(rows))):
            raise ValueError("Noncontiguous raw development anchor")
        self.data=data

    def __getitem__(self,row):
        index=row-self.start
        if not 0<=index<len(self.data):
            raise ValueError("Raw anchor lacks this row")
        return self.data[index]


class MeanModel(nn.Module):
    def __init__(self, models):
        super().__init__()
        self.members=nn.ModuleList(models)

    def forward(self, values):
        return torch.stack([member(values) for member in self.members]).mean(0)


def standalone(panel,store,source,models,arms,mean_arms):
    outputs={name:np.empty_like(panel["final_ids"]) for name in ("anchor",*arms,"mean")}
    for first in range(0,len(panel["rows"]),256):
        rows=panel["rows"][first:first+256]
        values,ids,_,ptr,prior=shortlist(store,source,rows,models["width"],catalog_limit=LIMIT)
        evidence={arm:models[arm].predict(values,prior,ptr) for arm in arms}
        evidence["mean"]=np.mean([evidence[a] for a in mean_arms],axis=0)
        evidence["anchor"]=prior
        for j,tracks in enumerate(ids):
            for name,logits in evidence.items():
                order=np.argsort(-logits[ptr[j]:ptr[j+1]],kind="stable")
                outputs[name][first+j]=tracks[order[:50]]
    for top in outputs.values():
        validate_lists(panel,top)
    return {name:score(panel,v)["overall"] for name,v in outputs.items()}


def evaluate_models(args, arms=ARMS, builder=NumericRanker,
                    mean_arms=("scalar_matched","periodic_smooth","periodic_fine"),
                    compare_arms=("periodic_smooth","periodic_fine")):
    if not (args.out/"training.json").is_file():
        raise FileNotFoundError("Train the frozen matched models first")
    info=json.loads((args.out/"training.json").read_text())
    if set(info["arms"])!=set(arms):
        raise ValueError("Incomplete matched training")
    args.catalog_limit=LIMIT
    args.threads=2
    device=torch.device("cuda")
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.10)
    models={"width":info["width"]}
    for arm in arms:
        path=args.out/(arm+".pt")
        if digest(path)!=info["arms"][arm]["sha256"]:
            raise ValueError(f"{arm} weight digest changed")
        state=torch.load(path,map_location="cpu",weights_only=True)
        model=builder(state["quantiles"],arm)
        model.load_state_dict(state["state"])
        models[arm]=Predictor(model.to(device),device)
    models["mean"]=Predictor(MeanModel([models[a].model for a in mean_arms]),device)
    near=load_near(args.root)
    source=Anchor(args.root,2)
    store=CatalogJoinedStore(args.root,LIMIT)
    raw_original=store.winning_ids,store.winning_scores
    def predict(panel,plans,part):
        if part in ("development","reserve"):
            raw=args.raw_dev if part=="development" else args.raw_reserve
            with np.load(raw) as z:
                store.winning_ids=RowArray(z["rows"],z["ids"])
                store.winning_scores=RowArray(z["rows"],z["scores"])
        elif part=="fixed":
            store.winning_ids,store.winning_scores=raw_original
        else:
            prepare_test(args,store,panel)
        return ranks(store,source,models,panel,near,plans,original=True,catalog_limit=LIMIT,predict=Predictor.predict)
    manifest=json.loads((args.heads/"manifest.json").read_text())
    if abs(manifest["validation_score"]-EXPECTED)>1e-12:
        raise ValueError("Different frozen native parent")
    d=select_rows(read_panel(args.heads/"development_60000_65000.npz"),62000,65000)
    scorers=(*arms,"mean")
    plans=[("parent",0.)]+[(a,w) for a in scorers for w in MIXES]
    ranks_dev=predict(d,plans,"development")
    sel=d["rows"]<63500
    grid={p:[score(d,v,part)["overall"] for part in (sel,~sel)] for p,v in zip(plans,ranks_dev,strict=True)}
    choice=max(plans,key=lambda p:(grid[p][0]["score"],-p[1]))
    confirmed=choice[1]>0 and grid[choice][1]["score"]>grid[plans[0]][1]["score"]
    diagnostic=choice[1] or .05
    report=dict(parent_score=EXPECTED,selected=choice,confirmed=confirmed,diagnostic=diagnostic,
                selection=[62000,63500],confirmation=[63500,65000],training=info,
                development=[dict(config=p,selection=v[0],confirmation=v[1]) for p,v in grid.items()])
    update_manifest(args.out/"development.json",report)
    print("dev selection",choice,"confirmed",confirmed,flush=True)
    matched=[plans[0]]+[(a,diagnostic) for a in scorers]
    for part,path in (("fixed",args.heads/"validation.npz"),("reserve",args.reserve/"reserve_65000_70000.npz")):
        panel=read_panel(path)
        actual=score(panel,panel["final_ids"])["overall"]["score"]
        expected=EXPECTED if part=="fixed" else .22501685257671422
        if abs(actual-expected)>1e-12:
            raise ValueError("Deployed reserve/fixed parent mismatch")
        ranking=predict(panel,matched,part)
        out={}
        for (arm,_),v in zip(matched,ranking,strict=True):
            validate_lists(panel,v)
            if v.max()>=LIMIT:
                raise ValueError("Ineligible ranked track")
            out[arm]=v
        report[part]={a:score(panel,v) for a,v in out.items()}
        report[part+"_paired"]={a:evaluate(panel,v,600,61781)["paired_bootstrap_95pct"] for a,v in out.items() if a!="parent"}
        np.savez_compressed(args.out/(part+"_ranks.npz"),rows=panel["rows"],**out)
        update_manifest(args.out/"metrics.json",report)
        if part=="fixed":
            report["standalone_fixed_same_160"]=standalone(panel,store,source,models,arms,mean_arms)
            comparison=dict(panel,final_ids=out["scalar_matched"])
            report["fixed_architecture_minus_matched_95pct"]={a:evaluate(comparison,out[a],600,61781)["paired_bootstrap_95pct"]
                                                             for a in compare_arms}
            update_manifest(args.out/"metrics.json",report)
    release=confirmed and report["fixed"][choice[0]]["overall"]["score"]>EXPECTED
    report["promoted"]=bool(release)
    if release:
        panel=read_panel(args.heads/"test.npz")
        pred=predict(panel,[choice],"test")[0]
        validate_lists(panel,pred)
        if pred.max()>=LIMIT:
            raise ValueError("Ineligible official track")
        report["csv_sha256"]=export(args.root,args.out/"submission.csv",panel,pred)
    update_manifest(args.out/"metrics.json",report)
    print("fixed",{k:v["overall"]["score"] for k,v in report["fixed"].items()},"release",release,flush=True)


def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("train","evaluate"))
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--data",type=Path,default=Path("/dev/shm/deezer_arch_numemb_train"))
    p.add_argument("--heads",type=Path,default=Path("/dev/shm/deezer_native_sl001_round13_heads"))
    p.add_argument("--reserve",type=Path,default=Path("/dev/shm/deezer_native_aligned_reserve_r13"))
    p.add_argument("--raw-dev",type=Path,default=Path("/dev/shm/deezer_residual_anchor_60000_65000.npz"))
    p.add_argument("--raw-reserve",type=Path,default=Path("/dev/shm/deezer_residual_anchor_65000_70000.npz"))
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--epochs",type=int,default=4)
    return p.parse_args()


if __name__=="__main__":
    args=arguments()
    (train if args.mode=="train" else evaluate_models)(args)
