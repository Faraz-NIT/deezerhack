"""Compare two independent fresh masks with exact one-mask replay at equal supervision."""

import argparse
import importlib
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

from adapt_neural_retrieval import retrieve
from evaluate_privileged_rank_distillation import DEV, RESERVE, VAL, panel_at
from privileged_rank_distillation import guarded_device, row_digest, seed_matrix
from tail_ceiling import WEIGHTS, load


SEED = 20276
PAPERS = ["https://arxiv.org/abs/1904.06690",
          "https://proceedings.neurips.cc/paper/2017/hash/dbd22ba3bd0df8f385bdac3e9f8be207-Abstract.html"]
ARMS = ("fixed_replay", "fresh_two_views")
METHODS = ("native", *ARMS)
VISIBLE = np.array([0,1,5,10,10,25])
HAS_TITLE = np.array([True,True,False,False,True,True])
TITLE_VOCAB = 32768
DIMENSION = 512
POSITIVES, NEGATIVES, HARD, WIDTH = 12,128,192,120
PANELS = {"development": DEV, "validation": VAL, "reserve": RESERVE}


def import_archive(root):
    if root.resolve() != (Path.home()/"dz").resolve():
        raise ValueError("The native archived preprocessing module expects the benchmark under ~/dz.")
    sys.path.insert(0,str(root/"nn/out_v2"))
    return importlib.import_module("nnlib")


def draw_view(sequence, title, eligible, rng):
    allowed=(VISIBLE<len(sequence))&(~HAS_TITLE|(title is not None))
    probabilities=WEIGHTS*allowed
    probabilities /= max(probabilities.sum(),1e-12)
    if not probabilities.any():
        return None
    for _ in range(8):
        scene=int(rng.choice(6,p=probabilities))
        width=VISIBLE[scene]
        if scene==5:
            select=np.sort(rng.choice(len(sequence),width,replace=False))
            seeds=sequence[select]
            mask=np.ones(len(sequence),dtype=bool)
            mask[select]=False
            remaining=sequence[mask]
        else:
            seeds,remaining=sequence[:width],sequence[width:]
        actual=np.setdiff1d(remaining[(remaining>=0)&(remaining<eligible)],seeds)
        if len(actual):
            return scene,seeds,title if HAS_TITLE[scene] else None,actual
    return None


def dataset(root, donors, eligible):
    offsets,items=(load(root,f"proc/train_{name}.npy") for name in ("indptr","indices"))
    titles=pq.read_table(root/"proc/train_meta.parquet",columns=["title"])["title"].to_pylist()
    with load(root,"proc/holdout.npz") as collection:
        withheld=collection["pl"]
    if len(np.unique(withheld))!=110000 or len(offsets)!=len(titles)+1:
        raise ValueError("The raw donor IDs and masked-playlist archive do not align.")
    active=np.diff(offsets)>=6
    active[withheld]=False
    seeds=[np.full((donors,25),-1,dtype=np.int32) for _ in range(2)]
    groups=[np.empty(donors,dtype=np.int8) for _ in range(2)]
    labels=[[],[]]
    seen_title=[[],[]]
    output=[]
    source=np.random.default_rng(SEED).permutation(np.flatnonzero(active))
    random=[np.random.default_rng(SEED+65+i) for i in range(2)]
    for row in source:
        a,b=offsets[row:row+2]
        sequence=items[a:b]
        views=[draw_view(sequence,titles[row],eligible,rng) for rng in random]
        if any(view is None for view in views):
            continue
        i=len(output)
        output.append(row)
        for h,(scene,visible,title,hidden) in enumerate(views):
            seeds[h][i,:len(visible)]=visible
            groups[h][i]=scene
            seen_title[h].append(title)
            labels[h].append(hidden)
        if len(output)==donors:
            break
    output=np.asarray(output,dtype=np.int32)
    if len(output)!=donors or np.intersect1d(output,withheld).size or len(np.unique(output))!=donors:
        raise ValueError("Fresh data did not meet the requested distinct, excluded donor count.")
    same=(groups[0]==groups[1])&np.all(seeds[0]==seeds[1],axis=1)
    return output,seeds,groups,seen_title,labels,same


def replay_inputs(root, rows, test=False):
    if test:
        offset,ix=(load(root,f"proc/test_{name}.npy") for name in ("indptr","indices"))
        titles=pq.read_table(root/"proc/test_meta.parquet",columns=["title"])["title"].to_pylist()
        return seed_matrix(offset,ix,rows),titles
    with load(root,"proc/holdout.npz") as data:
        flags,alias,seeds=(data[key] for key in ("scenario","pl","seed_idx"))
        visible=seed_matrix(data["seed_ptr"],seeds,rows)
    title=pq.read_table(root/"proc/train_meta.parquet",columns=["title"])["title"].to_pylist()
    return visible,[title[alias[i]] if HAS_TITLE[flags[i]] else None for i in rows]


@torch.inference_mode()
def native_encode(lib, network, seeds, title, available, batch):
    d=network.d
    result=np.empty((len(seeds),d),dtype=np.float32)
    for lo in range(0,len(seeds),batch):
        cut=slice(lo,lo+batch)
        packed=seeds[cut]
        valid=packed>=0
        tensor=lambda value: torch.as_tensor(value,device="cuda")
        with lib.AC():
            q=network.encode(tensor(packed.clip(min=0)),tensor(valid),tensor(title[cut]),tensor(available[cut]),tensor(valid.sum(1)==25))
        result[cut]=q.float().cpu().numpy()
    return result


def teacher(args,lib,seeds,titles,same):
    with load(args.root,"proc/holdout.npz") as data:
        filters=data["scenario"][50_000:52_000]
    test_rows=np.concatenate([np.flatnonzero(filters==s)[:12]+50_000 for s in range(6)])
    fixture, names=replay_inputs(args.root,test_rows)
    frame, lookup=lib.title_matrix(names)
    baseline=load(args.root,"nn/out_v2/q_holdout.npy")[test_rows]
    features=[lib.title_matrix(t) for t in titles]
    results=[np.empty((len(ids),DIMENSION),dtype=np.float16) for ids in seeds]
    proof=[]
    changed=np.flatnonzero(~same)
    report=json.loads((args.root/"nn/out_v2/metrics.json").read_text(encoding="utf-8"))
    if [Path(x).parent.name for x in report["ckpt"]]!=["runB","runC"]:
        raise ValueError("The frozen item tower expects the archived native B+C teacher order.")
    at=0
    for member in range(2):
        saved=lib.load_ckpt(str(args.root/"nn/out_v2"/f"model_{member}.pt"))
        cfg=saved["args"]
        native=lib.prep(idmin=cfg["idmin"],entmin=cfg.get("entmin",3),train=False)
        network=lib.Model(native,cfg["d"],cfg["layers"],cfg["heads"],cfg["dropout"]).to("cuda")
        network.load_state_dict(saved["model"])
        network.eval()
        del saved
        columns=slice(at,at+cfg["d"])
        known=native_encode(lib,network,fixture,frame,lookup,args.encode_batch)
        reference=baseline[:,columns]
        rel=np.linalg.norm(known-reference,axis=1)/np.linalg.norm(reference,axis=1).clip(min=.01)
        if np.max(rel)>.02:
            raise ValueError(f"Archived B+C teacher replay failed on the visible-only smoke: relative L2 {rel.max():.5f}.")
        proof.append({"member":member,"relative_l2_max":float(rel.max()),"replayed_queries":len(test_rows)})
        print(f"Native teacher {member} replay verified before scaling, rel L2 max {rel.max():.6f}",flush=True)
        results[0][:,columns]=native_encode(lib,network,seeds[0],features[0][0],features[0][1],args.encode_batch)
        results[1][:,columns]=results[0][:,columns]
        if len(changed):
            results[1][changed,columns]=native_encode(lib,network,seeds[1][changed],features[1][0][changed],features[1][1][changed],args.encode_batch)
        at=columns.stop
        del network,native
        torch.cuda.empty_cache()
    if at!=DIMENSION:
        raise ValueError("Native query width does not match the frozen item tower.")
    vectors=[np.where(x>0,1+(x-1)%(TITLE_VOCAB-1),0).astype(np.int32) for x,_ in features]
    return results,vectors,proof


class Gallery:
    def __init__(self, root, device):
        self.size=pq.ParquetFile(root/"proc/track_text.parquet").metadata.num_rows
        self.device=device
        item=np.load(root/"nn/out_v2/item_emb.npy",mmap_mode="c",allow_pickle=False)[:self.size]
        self.items=torch.as_tensor(item,device=device)
        self.bias=torch.as_tensor(load(root,"nn/out_v2/item_bias.npy")[:self.size].copy(),dtype=torch.float16,device=device)
        if item.shape!=(self.size,DIMENSION):
            raise ValueError("Frozen item tower is outside the official catalog or has incorrect width.")


def samples(rng,target,proposed,seen,size):
    pool=np.full(POSITIVES+NEGATIVES,-1,dtype=np.int32)
    use=rng.choice(target,min(POSITIVES,len(target)),replace=False)
    pool[:len(use)]=use
    keep=(proposed>=0)&(proposed<size)&~np.isin(proposed,np.r_[target,seen])
    valid=proposed[keep]
    valid=valid[np.sort(np.unique(valid,return_index=True)[1])]
    first,tail=valid[:NEGATIVES//2],valid[NEGATIVES//2:]
    negatives=np.r_[first,rng.choice(tail,min(NEGATIVES-len(first),len(tail)),replace=False)]
    if not len(use):
        raise ValueError("A fresh view has no eligible positive labels.")
    missing=NEGATIVES-len(negatives)
    while len(negatives)<NEGATIVES:
        needed=NEGATIVES-len(negatives)
        extra=rng.choice(size,2*needed,replace=False)
        extra=extra[~np.isin(extra,np.r_[target,seen,negatives])]
        negatives=np.r_[negatives,extra[:needed]]
    pool[POSITIVES:]=negatives
    return pool,missing


def mine(args,gallery,queries,seeds,targets,same):
    result=[]
    fallback=[]
    for view in range(2):
        cut=np.arange(len(seeds[view])) if not view else np.flatnonzero(~same)
        buffer=np.empty((len(seeds[view]),POSITIVES+NEGATIVES),dtype=np.int32) if not view else result[0].copy()
        generator=np.random.default_rng(SEED+401+view)
        began=monotonic()
        replacements=0
        for lo in range(0,len(cut),6000):
            index=cut[lo:lo+6000]
            native=torch.as_tensor(queries[view][index],device=gallery.device)
            orig,_=retrieve(native,gallery.items,gallery.bias,seeds[view][index],HARD,args.search_batch)
            for row,pool in zip(index,orig,strict=True):
                buffer[row],missing=samples(generator,targets[view][row],pool,seeds[view][row],gallery.size)
                replacements+=missing
            if lo%24000==0 or lo+6000>=len(cut):
                print(f"View {view+1} exact B+C hard mining {min(lo+6000,len(cut)):,}/{len(cut):,} | {monotonic()-began:.1f}s",flush=True)
        result.append(buffer)
        fallback.append(replacements)
    return result,fallback


def prepare(args,device):
    args.scratch.mkdir(parents=True,exist_ok=False)
    lib=import_archive(args.root)
    size=pq.ParquetFile(args.root/"proc/track_text.parquet").metadata.num_rows
    ids,seeds,scene,titles,targets,same=dataset(args.root,args.donors,size)
    query,tokens,proof=teacher(args,lib,seeds,titles,same)
    gallery=Gallery(args.root,device)
    candidates,fallback=mine(args,gallery,query,seeds,targets,same)
    for i in range(2):
        np.savez(args.scratch/f"view{i}.npz",donors=ids,seed=seeds[i],scene=scene[i],query=query[i],title=tokens[i],
                 candidates=candidates[i],independent=i==1)
    log={"papers":PAPERS,"fit_donors":len(ids),"donor_ids_sha256":row_digest(ids),"entire_heldout_aliases_excluded":110000,
         "native_teacher_replay":proof,"scenarios_by_view":[np.bincount(x,minlength=6).tolist() for x in scene],
         "exact_matching_second_view":int(same.sum()),"new_second_view":int((~same).sum()),"replayed_title_visibility":True,
         "metadata_rows":size,"hard_depth":HARD,"fit_positives":POSITIVES,"fit_negatives":NEGATIVES,
         "uniform_shortfall_replacements_by_distinct_view":fallback,
         "independence_note":"Frozen B+C saw permissible raw train donors. The new matched Transformer uses distinct donors and excludes every evaluation mask alias."}
    (args.scratch/"preparation.json").write_text(json.dumps(log,indent=2)+"\n",encoding="utf-8")


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        h=128
        self.native=nn.Linear(DIMENSION,h)
        self.seed=nn.Linear(DIMENSION,h,bias=False)
        self.text=nn.Embedding(TITLE_VOCAB,h,padding_idx=0)
        self.position=nn.Embedding(25,h)
        self.case=nn.Embedding(6,h)
        self.no_title=nn.Parameter(torch.zeros(h))
        self.title_norm=nn.LayerNorm(h)
        layer=nn.TransformerEncoderLayer(h,4,2*h,dropout=.10,batch_first=True,norm_first=True)
        self.layers=nn.TransformerEncoder(layer,1,enable_nested_tensor=False)
        self.out=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,256),nn.SiLU(),nn.Linear(256,DIMENSION))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self,q,seed,visible,words,scene):
        cls=self.native(F.layer_norm(q.float(),(DIMENSION,)))+self.case(scene)
        count=words.ne(0).sum(1,keepdim=True)
        title=self.text(words).sum(1)/count.clamp_min(1).sqrt()
        name=torch.where(count>0,self.title_norm(title),self.no_title[None])
        position=self.position(torch.arange(seed.shape[1],device=seed.device))[None]*(scene!=5)[:,None,None]
        known=self.seed(F.normalize(seed.float(),dim=2)*10)+.25*position
        state=self.layers(torch.cat((cls[:,None],name[:,None],known),1),src_key_padding_mask=F.pad(~visible,(2,0),value=False))[:,0]
        delta=self.out(state).float().tanh()
        return delta*(.35*q.float().norm(dim=1,keepdim=True)/DIMENSION**.5)


def correction(model,gallery,q,previous,words,scene):
    valid=(previous>=0)&(previous<gallery.size)
    seed=gallery.items[torch.where(valid,previous,0)]
    with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
        return model(q,seed,valid,words,scene)


def training(args,gallery):
    args.output.mkdir(parents=True,exist_ok=False)
    saved=json.loads((args.scratch/"preparation.json").read_text(encoding="utf-8"))
    tensors=[]
    for i in range(2):
        with np.load(args.scratch/f"view{i}.npz",allow_pickle=False) as data:
            if row_digest(data["donors"])!=saved["donor_ids_sha256"]:
                raise ValueError("Different donor rows appeared in the matched views.")
            files=("query","seed","title","scene","candidates")
            tensors.append([torch.as_tensor(data[k],device=gallery.device) for k in files])
    began=monotonic()
    record={}
    for arm in ARMS:
        torch.manual_seed(SEED)
        model=Adapter().to(gallery.device)
        opt=torch.optim.AdamW(model.parameters(),lr=.00050,weight_decay=.025)
        stats=[]
        for epoch in range(2):
            q,seed,word,scene,items=tensors[epoch if arm=="fresh_two_views" else 0]
            rng=torch.Generator(device=gallery.device).manual_seed(SEED+epoch)
            order=torch.randperm(len(q),generator=rng,device=gallery.device)
            total=torch.zeros((),device=gallery.device)
            steps=0
            model.train()
            for batch in order.split(args.batch):
                query=q[batch].float()
                pool=items[batch]
                tracks=pool.clamp_min(0)
                opt.zero_grad(set_to_none=True)
                add=correction(model,gallery,query,seed[batch],word[batch],scene[batch].long())
                logits=(gallery.items[tracks]@(query+add).half()[:,:,None]).squeeze(2).float()+gallery.bias[tracks]
                pos=pool[:,:POSITIVES]>=0
                logits=(logits/1.4).masked_fill(pool<0,-1e4)
                cross=-(logits.log_softmax(1)[:,:POSITIVES]*pos).sum(1)/pos.sum(1).clamp_min(1.)
                magnitude=add.norm(dim=1)/query.norm(dim=1).clamp_min(.1)
                loss=cross.mean()+.15*magnitude.square().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                total+=loss.detach()
                steps+=1
            objective=float(total/steps)
            if not np.isfinite(objective):
                raise ValueError("Nonfinite multi-positive loss on a matched training arm.")
            stats.append({"epoch":epoch+1,"optimizer_steps":steps,"objective":objective,"examples":len(q)})
            print(f"{arm} epoch {epoch+1}: {objective:.6f} | {monotonic()-began:.1f}s",flush=True)
        record[arm]=stats
        torch.save({"state":{name:v.cpu() for name,v in model.state_dict().items()},"arm":arm},args.output/f"{arm}.pt")
    if len({tuple(x["optimizer_steps"] for x in e) for e in record.values()})!=1:
        raise ValueError("The fresh-mask and one-mask controls must match optimization steps exactly.")
    saved["training"]=record
    saved["seconds_fit"]=monotonic()-began
    (args.output/"training.json").write_text(json.dumps(saved,indent=2)+"\n",encoding="utf-8")


@torch.inference_mode()
def predict(args,lib,gallery,models,rows,seeds,scene,titles,native):
    tools,_=lib.title_matrix(titles)
    word=np.where(tools>0,1+(tools-1)%(TITLE_VOCAB-1),0).astype(np.int32)
    if not np.array_equal((seeds>=0).sum(1),VISIBLE[scene]) or np.any((word>0).any(1)&~HAS_TITLE[scene]):
        raise ValueError("The serving mask reveals an unavailable title or wrong number of seed tracks.")
    visible=torch.as_tensor(seeds,device=gallery.device)
    q=torch.as_tensor(native,device=gallery.device)
    title=torch.as_tensor(word,device=gallery.device)
    modes=torch.as_tensor(scene,dtype=torch.long,device=gallery.device)
    result={"rows":rows,"eligible_catalog":np.array(gallery.size)}
    for arm in METHODS:
        queries=q
        if arm!="native":
            estimates=[]
            for lo in range(0,len(q),args.batch):
                cut=slice(lo,lo+args.batch)
                estimates.append(q[cut]+.5*correction(models[arm],gallery,q[cut],visible[cut],title[cut],modes[cut]))
            queries=torch.cat(estimates)
        ids,sc=retrieve(queries,gallery.items,gallery.bias,seeds,WIDTH,args.search_batch)
        if ids.min()<0 or ids.max()>=gallery.size or not np.isfinite(sc).all() or np.any((ids[:,:,None]==seeds[:,None,:]).any(2)):
            raise ValueError("The Transformer emitted ineligible or already visible tracks.")
        result[f"{arm}_ids"],result[f"{arm}_scores"]=ids,sc
    return result


def render(args,gallery):
    lib=import_archive(args.root)
    models={}
    for name in ARMS:
        saved=torch.load(args.output/f"{name}.pt",map_location="cpu",weights_only=True)
        if saved["arm"]!=name:
            raise ValueError("Checkpoint assigned to another view policy.")
        model=Adapter().to(gallery.device)
        model.load_state_dict(saved["state"])
        models[name]=model.eval()
    args.proposals.mkdir(parents=True,exist_ok=True)
    if args.test_heads:
        rows=np.arange(7000)
        source=panel_at(args.test_heads,rows)
        seeds,titles=replay_inputs(args.root,rows,test=True)
        scene=source["scenario"]
        titles=[name if HAS_TITLE[s] else None for name,s in zip(titles,scene,strict=True)]
        result=predict(args,lib,gallery,models,rows,seeds,scene,titles,load(args.root,"nn/out_v2/q_test.npy"))
        np.savez_compressed(args.proposals/"test.npz",**result)
        return
    full=load(args.root,"nn/out_v2/q_holdout.npy")
    with load(args.root,"proc/holdout.npz") as a:
        scenes=a["scenario"]
    for key,rows in PANELS.items():
        seeds,titles=replay_inputs(args.root,rows)
        result=predict(args,lib,gallery,models,rows,seeds,scenes[rows],titles,full[rows])
        np.savez_compressed(args.proposals/f"{key}.npz",**result)
        print(f"Rendered {len(rows):,} exact candidates for {key}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--scratch",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--proposals",type=Path)
    p.add_argument("--test-heads",type=Path)
    p.add_argument("--stage",choices=("prepare","train","render"),required=True)
    p.add_argument("--donors",type=int,default=200_000)
    p.add_argument("--batch",type=int,default=320)
    p.add_argument("--encode-batch",type=int,default=512)
    p.add_argument("--search-batch",type=int,default=256)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--min-free-gib",type=float,default=55.)
    args=p.parse_args()
    if not 100<=args.donors<=400_000 or min(args.batch,args.encode_batch,args.search_batch)<1:
        p.error("Use a supported donor count and positive batch sizes.")
    required={"prepare":(args.scratch,),"train":(args.scratch,args.output),"render":(args.output,args.proposals)}
    if any(value is None for value in required[args.stage]):
        p.error("Missing a required shared-memory directory for the requested stage.")
    device=guarded_device(args.threads,args.min_free_gib)
    if args.stage=="prepare":
        prepare(args,device)
    elif args.stage=="train":
        training(args,Gallery(args.root,device))
    else:
        render(args,Gallery(args.root,device))


if __name__=="__main__":
    main()
