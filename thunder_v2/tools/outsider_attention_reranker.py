"""Train matched rerankers on narrow OOF heads and real retrieved outsiders."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

from evaluate_privileged_rank_distillation import DEV, RESERVE, VAL, panel_at
from privileged_rank_distillation import guarded_device, row_digest, seed_matrix
from tail_ceiling import IDEAL, WEIGHTS, load
from train_top50_ranker import top50_loss


FIT = np.r_[10_000:50_000, 80_000:110_000]
PANELS = {"development": (DEV,"development_60000_65000"), "validation": (VAL,"validation"),
          "reserve": (RESERVE,"reserve_65000_70000")}
SOURCES = ["https://proceedings.neurips.cc/paper/2021/hash/162d18156abe38a3b32851b72b1d44f5-Abstract.html",
           "https://aclanthology.org/2021.emnlp-main.224/"]
ARMS = ("head_attention", "expanded_attention", "expanded_additive")
WIDTH = 160
OUTSIDERS = 80
SEED = 20274
DIM = 512


def unique(values, seen, size, width):
    keep=[]
    used=set(int(track) for track in seen)
    for track in values:
        track=int(track)
        if 0<=track<size and track not in used:
            used.add(track)
            keep.append(track)
            if len(keep)==width:
                break
    return np.asarray(keep,dtype=np.int32)


class Sources:
    def __init__(self, root, side="holdout"):
        self.v3=load(root,f"feat/v3_{side}_cand.npy")
        self.xenc=load(root,f"xenc/v3_{side}_xenc3.npy")
        self.extra=[load(root,p) for p in (f"nn/out_v2/{side}_ix.npy",f"nn/out_mm/{side}_ix.npy",f"nn/out_mm/tail_{side}_ix.npy")]
        if self.xenc.shape!=(*self.v3.shape,2) or any(len(a)!=len(self.v3) for a in self.extra):
            raise ValueError("Exact original v3 and retrieved outsider candidate rows do not align.")

    def ordered(self,row):
        value=self.xenc[row,:,0]
        order=np.argsort(-np.where(np.isfinite(value),value,-np.inf),kind="stable")
        return self.v3[row,order]

    def outsiders(self,row,seen,size):
        pools=[*(p[row] for p in self.extra),self.ordered(row)]
        lanes=np.full((max(map(len,pools)),len(pools)),-1,dtype=np.int32)
        for column,pool in enumerate(pools):
            lanes[:len(pool),column]=pool
        return unique(lanes.ravel(),seen,size,OUTSIDERS)


class Catalog:
    def __init__(self,root,device):
        self.device=device
        self.size=pq.ParquetFile(root/"proc/track_text.parquet").metadata.num_rows
        emb=np.load(root/"nn/out_v2/item_emb.npy",mmap_mode="c",allow_pickle=False)
        if emb.shape[1]!=DIM or self.size>len(emb):
            raise ValueError("Official track metadata and frozen B+C item embeddings disagree.")
        self.items=torch.as_tensor(emb[:self.size],device=device)
        self.bias=torch.as_tensor(load(root,"nn/out_v2/item_bias.npy")[:self.size].copy(),dtype=torch.float32,device=device)
        with load(root,"feat/item_stats.npz") as data:
            count=data["cnt"][:self.size]
        self.count=torch.as_tensor(np.log1p(count).astype(np.float32),device=device)

    def inputs(self,ids,seed,query):
        exist=(seed>=0)&(seed<self.size)
        seed_ids=torch.where(exist,seed,0)
        tracks=ids.clamp_min(0)
        item=self.items[tracks].float()
        known=self.items[seed_ids].float()
        e=F.normalize(item,dim=2)
        a=F.normalize(known,dim=2)
        score=(item@query.float()[:,:,None]).squeeze(2)+self.bias[tracks]
        valid=ids>=0
        ordered=score.masked_fill(~valid,-1e4).topk(50,dim=1).values
        scale=(ordered[:,0]-ordered[:,49]).clamp_min(.30)[:,None]
        norm=((score-ordered[:,49,None])/scale).clamp(-8,3)
        cos=e@a.transpose(1,2)
        active=exist[:,None,:]
        best=cos.masked_fill(~active,-10).amax(2)
        best=best.masked_fill(~exist.any(1,keepdim=True),0.)
        average=(cos*active).sum(2)/exist.sum(1,keepdim=True).clamp_min(1)
        numeric=torch.stack((norm,score/8,self.bias[tracks]/8,self.count[tracks]/12,
                             item.norm(dim=2)/6,best,average,(e@F.normalize(query.float(),dim=1)[:,:,None]).squeeze(2)),2)
        return e,a,exist,numeric,norm.masked_fill(~valid,-100.),valid


class Reranker(nn.Module):
    def __init__(self,attention):
        super().__init__()
        width=96
        self.attention=attention
        self.item=nn.Linear(DIM,width,bias=False)
        self.query=nn.Linear(DIM,width)
        self.position=nn.Embedding(25,width)
        self.scenario=nn.Embedding(6,width)
        layer=nn.TransformerEncoderLayer(width,4,192,dropout=.10,batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,1,enable_nested_tensor=False)
        self.numeric=nn.Sequential(nn.Linear(8,width),nn.LayerNorm(width),nn.SiLU())
        self.mix=nn.MultiheadAttention(width,4,dropout=.10,batch_first=True)
        self.head=nn.Sequential(nn.Linear(width*3,width),nn.LayerNorm(width),nn.SiLU(),nn.Dropout(.10),nn.Linear(width,1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self,item,seeds,exist,number,query,scene):
        q=self.query(F.layer_norm(query.float(),(DIM,)))+self.scenario(scene)
        pos=self.position(torch.arange(seeds.shape[1],device=seeds.device))[None]
        seen=self.item(seeds*10)+.15*pos*(scene!=5)[:,None,None]
        hidden=F.pad(~exist,(1,0),value=False)
        context=self.encoder(torch.cat((q[:,None],seen),1),src_key_padding_mask=hidden)
        track=self.item(item*10)
        scalar=self.numeric(number)
        input=track+scalar+q[:,None]
        if self.attention:
            combined=self.mix(input,context,context,key_padding_mask=hidden,need_weights=False)[0]
        else:
            weights=self.mix.in_proj_weight.chunk(3,dim=0)
            bias=self.mix.in_proj_bias.chunk(3,dim=0)
            valid=(~hidden).unsqueeze(2)
            common=(context*valid).sum(1,keepdim=True)/valid.sum(1,keepdim=True)
            additive=F.linear(input,weights[0],bias[0])+F.linear(common,weights[1],bias[1])+F.linear(common,weights[2],bias[2])
            combined=self.mix.out_proj(F.dropout(additive.tanh(),p=self.mix.dropout,training=self.training))
        return 1.5*self.head(torch.cat((track,scalar,combined),2)).squeeze(2).float().tanh()


def bring(device,values):
    return torch.as_tensor(values,device=device)


def forward(model,catalog,ids,seeds,query,scene):
    item,known,exist,number,prior,valid=catalog.inputs(ids,seeds,query)
    with torch.autocast(device_type=catalog.device.type,dtype=torch.bfloat16,enabled=catalog.device.type=="cuda"):
        delta=model(item,known,exist,number,query,scene)
    return prior+delta,delta,prior,valid


def fit_slates(args,sources,catalog):
    chosen=np.sort(np.random.default_rng(SEED).choice(FIT,args.fit,replace=False))
    with load(args.root,"proc/holdout.npz") as a:
        masks={key:a[key] for key in ("seed_ptr","seed_idx","hid_ptr","hid_idx","scenario")}
    known=seed_matrix(masks["seed_ptr"],masks["seed_idx"],chosen)
    head=np.empty((len(chosen),WIDTH),dtype=np.int32)
    extended=np.empty_like(head)
    labels=[np.empty_like(head,dtype=np.float32) for _ in range(2)]
    counts=np.empty(len(chosen),dtype=np.int64)
    for i,row in enumerate(chosen):
        narrow=unique(sources.ordered(row),known[i],catalog.size,WIDTH)
        other=sources.outsiders(row,np.r_[narrow,known[i]],catalog.size)
        if len(narrow)<WIDTH or len(other)<OUTSIDERS:
            raise ValueError(f"Matched real candidate budget is short on training row {row}.")
        head[i]=narrow
        extended[i]=np.r_[narrow[:WIDTH-OUTSIDERS],other]
        lo,hi=masks["hid_ptr"][row:row+2]
        future=np.unique(masks["hid_idx"][lo:hi])
        counts[i]=len(future)
        labels[0][i]=np.isin(narrow,future)
        labels[1][i]=np.isin(extended[i],future)
    report={"fit_rows_sha256":row_digest(chosen),"draws":len(chosen),"narrow_hits":int(labels[0].sum()),
            "expanded_hits":int(labels[1].sum()),"outsider_training_hits":int(labels[1][:,-OUTSIDERS:].sum()),
            "held_candidate_width":WIDTH,"expanded_outsider_slots":OUTSIDERS}
    return chosen,known,masks["scenario"][chosen],counts,(head,extended),labels,report


def train(args,catalog):
    began=monotonic()
    args.output.mkdir(parents=True,exist_ok=False)
    rows,seeds,scene,counts,candidates,relevance,report=fit_slates(args,Sources(args.root),catalog)
    device=catalog.device
    q=bring(device,load(args.root,"nn/out_v2/q_holdout.npy")[rows])
    known=bring(device,seeds)
    scenes=bring(device,scene.astype(np.int64))
    lengths=bring(device,counts)
    ideal=bring(device,IDEAL.astype(np.float32))
    freq=np.bincount(scene,minlength=6)/len(scene)
    weights=bring(device,(WEIGHTS/freq.clip(min=.001)).astype(np.float32))
    traces={}
    print(f"Prepared matched {len(rows):,} OOF candidate slates | {monotonic()-began:.1f}s",flush=True)
    for arm in ARMS:
        torch.manual_seed(SEED)
        second=arm!="head_attention"
        items,target=bring(device,candidates[second]),bring(device,relevance[second])
        model=Reranker(arm!="expanded_additive").to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=.00055,weight_decay=.025)
        trace=[]
        for epoch in range(args.epochs):
            perm=torch.Generator(device=device).manual_seed(SEED+epoch)
            total=torch.zeros((),device=device)
            steps=0
            model.train()
            for batch in torch.randperm(len(rows),generator=perm,device=device).split(args.batch):
                opt.zero_grad(set_to_none=True)
                scores,delta,_,valid=forward(model,catalog,items[batch],known[batch],q[batch],scenes[batch])
                objective=top50_loss(scores,target[batch],valid,lengths[batch],scenes[batch],ideal,weights)
                loss=objective+.035*delta.square().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                steps+=1
                total+=loss.detach()
            mean=float(total/steps)
            if not np.isfinite(mean):
                raise ValueError("A matched outsider model produced nonfinite training loss.")
            trace.append({"steps":steps,"objective":mean})
            print(f"{arm} epoch {epoch+1}: {mean:.6f} | {monotonic()-began:.1f}s",flush=True)
        traces[arm]=trace
        torch.save({"state":{name:value.cpu() for name,value in model.state_dict().items()},"arm":arm,
                    "fit_rows_sha256":report["fit_rows_sha256"]},args.output/f"{arm}.pt")
    if len({tuple(v["steps"] for v in epochs) for epochs in traces.values()})!=1:
        raise ValueError("The training arms did not use identical optimizer steps.")
    report.update({"papers":SOURCES,"metadata_size":catalog.size,"fit_windows":[[10000,50000],[80000,110000]],"training":traces,
                   "minutes":(monotonic()-began)/60,"oversampling":False,"label_injection":False})
    (args.output/"training.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


@torch.inference_mode()
def propose(args,catalog,models,panel,sources,queries):
    rows=panel["rows"]
    known=seed_matrix(panel["seed_ptr"],panel["seed_idx"],np.arange(len(rows)))
    ids=np.full((len(rows),panel["ids"].shape[1]+OUTSIDERS),-1,dtype=np.int32)
    for i,row in enumerate(rows):
        n=panel["lengths"][i]
        head=panel["ids"][i,:n]
        if np.any(head<0) or np.any(head>=catalog.size) or len(np.unique(head))!=n:
            raise ValueError("Frozen incumbent is not metadata-clean and unique.")
        outsider=sources.outsiders(row,np.r_[head,known[i],panel["near_ids"][i]],catalog.size)
        if len(outsider)!=OUTSIDERS:
            raise ValueError(f"The new seat budget could not be met on row {row}.")
        ids[i,:n+OUTSIDERS]=np.r_[head,outsider]
    result={"rows":rows,"ids":ids,"eligible_catalog":np.array(catalog.size),"base":np.zeros(ids.shape,dtype=np.float32)}
    result.update({name:np.zeros(ids.shape,dtype=np.float32) for name in ARMS})
    for start in range(0,len(rows),args.batch):
        stop=slice(start,start+args.batch)
        device=catalog.device
        packed,seen,q,scene=[bring(device,x) for x in (ids[stop],known[stop],queries[rows[stop]],panel["scenario"][stop].astype(np.int64))]
        e,a,v,num,prior,_=catalog.inputs(packed,seen,q)
        result["base"][stop]=prior.cpu().numpy()
        for name,model in models.items():
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                offset=model(e,a,v,num,q,scene)
            result[name][stop]=offset.cpu().numpy()
    if any(not np.isfinite(result[name]).all() for name in ("base",*ARMS)):
        raise ValueError("Aligned native feature extraction produced nonfinite candidate scores.")
    return result


def render(args,catalog):
    models={}
    for arm in ARMS:
        state=torch.load(args.output/f"{arm}.pt",map_location="cpu",weights_only=True)
        if state["arm"]!=arm:
            raise ValueError("Checkpoint belongs to a different matched arm.")
        model=Reranker(arm!="expanded_additive").to(catalog.device)
        model.load_state_dict(state["state"])
        models[arm]=model.eval()
    args.proposals.mkdir(parents=True,exist_ok=True)
    if args.test:
        panel=panel_at(args.reference/"test.npz",np.arange(7000))
        result=propose(args,catalog,models,panel,Sources(args.root,"test"),load(args.root,"nn/out_v2/q_test.npy"))
        np.savez_compressed(args.proposals/"test.npz",**result)
        return
    source=Sources(args.root)
    queries=load(args.root,"nn/out_v2/q_holdout.npy")
    for key,(rows,name) in PANELS.items():
        panel=panel_at(args.reference/f"{name}.npz",rows)
        result=propose(args,catalog,models,panel,source,queries)
        np.savez_compressed(args.proposals/f"{key}.npz",**result)
        print(f"Scored {len(rows):,} equally budgeted {key} slates",flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path.home()/"dz")
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--reference",type=Path)
    ap.add_argument("--proposals",type=Path)
    ap.add_argument("--render",action="store_true")
    ap.add_argument("--test",action="store_true")
    ap.add_argument("--fit",type=int,default=32_000)
    ap.add_argument("--epochs",type=int,default=4)
    ap.add_argument("--batch",type=int,default=160)
    ap.add_argument("--threads",type=int,choices=(1,2),default=2)
    ap.add_argument("--min-free-gib",type=float,default=55.)
    args=ap.parse_args()
    if not 1000<=args.fit<=len(FIT) or min(args.batch,args.epochs)<1 or (args.render and not(args.reference and args.proposals)):
        ap.error("Unsupported matched fit settings or missing inference reference.")
    catalog=Catalog(args.root,guarded_device(args.threads,args.min_free_gib))
    if args.render:
        render(args,catalog)
    else:
        train(args,catalog)


if __name__=="__main__":
    main()
