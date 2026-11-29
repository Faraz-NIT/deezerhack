"""Fit paired query-only and nonlinear multimodal item/query adapters on raw playlists."""

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


WIDTH=64
COLLAB=24
AUDIO=16
META=4
ITEM_WIDTH=WIDTH+COLLAB+AUDIO+META
SIZE=8249131
ARMS=("query_only","joint")
SEED=782851
POS=12


def save_json(path,data):
    part=path.with_suffix(".part.json")
    part.write_text(json.dumps(data,indent=2)+"\n")
    part.replace(path)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def cpu_load(path):
    return np.load(path,mmap_mode="r",allow_pickle=False)


def cuda(value,dtype=None):
    return torch.as_tensor(np.asarray(value).copy(),device="cuda",dtype=dtype)


def unit(value):
    return F.normalize(value,dim=-1,eps=1e-7)


def pca(values,d):
    center=values.mean(0)
    x=(values-center).astype(np.float64)
    _,v=np.linalg.eigh(x.T@x/len(x))
    proj=v[:,-d:][:,::-1].astype(np.float32).copy()
    return center.astype(np.float32),proj


class Gallery:
    def __init__(self,args,pca_ids=None):
        start=monotonic()
        base=args.root/"nn/out_v2"
        proc=args.root/"proc"
        arr=cpu_load(base/"item_emb.npy")
        collab=cpu_load(proc/"collab_i8.npy")
        scale=cpu_load(proc/"collab_scale.npy")
        audio=cpu_load(proc/"audio_pca128.npy")
        acoustics=cpu_load(proc/"audio_has.npy")
        popularity=cpu_load(proc/"track_poprank.npy")
        with np.load(args.root/"feat/item_stats.npz") as stats:
            counts=stats["cnt"]
        recipe=args.out/"projection.npz"
        if pca_ids is not None:
            valid=pca_ids[scale[pca_ids]>0]
            center,P=pca(arr[pca_ids].astype(np.float32),WIDTH)
            cm,C=pca(collab[valid].astype(np.float32)*scale[valid,None],COLLAB)
            np.savez(recipe,center=center,P=P,cm=cm,C=C,pca_ids=pca_ids)
        with np.load(recipe) as z:
            center,P,cm,C=[cuda(z[k],torch.float32) for k in ("center","P","cm","C")]
        self.proj=P
        self.items=torch.empty((SIZE,512),device="cuda",dtype=torch.float16)
        self.bias=cuda(cpu_load(base/"item_bias.npy")[:SIZE],torch.float16)
        self.feat=torch.empty((SIZE,ITEM_WIDTH),dtype=torch.float16,device="cuda")
        for l in range(0,SIZE,32768):
            s=slice(l,min(l+32768,SIZE))
            self.items[s]=cuda(arr[s],torch.float16)
            a=unit((self.items[s].float()-center)@P)*WIDTH**.5
            cs=cuda(scale[s],torch.float32)
            c=unit((cuda(collab[s],torch.float32)*cs[:,None]-cm)@C)*COLLAB**.5
            c*=cs.gt(0)[:,None]
            has=cuda(acoustics[s]).bool()
            au=unit(cuda(audio[s,:AUDIO],torch.float32))*AUDIO**.5*has[:,None]
            fields=torch.stack([cuda(np.log1p(counts[s])/8,torch.float32),
                                cuda(np.log1p(np.maximum(popularity[s],0))/14,torch.float32),
                                cs.gt(0),has],1)
            self.feat[s]=torch.cat([a,c,au,fields],1).half()
        if not torch.isfinite(self.feat[::97]).all():
            raise ValueError("Nonfinite compact item representation")
        print("Prepared",tuple(self.feat.shape),"native, collaborative, audio and popularity features",round(monotonic()-start,1),flush=True)


def tower(inputs,hidden):
    layer=nn.Sequential(nn.Linear(inputs,hidden),nn.SiLU(),nn.Linear(hidden,WIDTH))
    nn.init.zeros_(layer[-1].weight)
    nn.init.zeros_(layer[-1].bias)
    return layer


class Model(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.q=tower(512+6,96 if arm=="query_only" else 64)
        if arm=="joint":
            self.i=tower(ITEM_WIDTH,round(((512+6+1+WIDTH)*(96-64)-WIDTH)/(ITEM_WIDTH+1+WIDTH)))

    def query(self,q,scene,proj):
        x=torch.cat((F.layer_norm(q.float(),(512,)),F.one_hot(scene.long(),6).float()),-1)
        q0=unit(q.float()@proj)*WIDTH**.5
        dq=self.q(x).float().tanh()
        return q0,dq

    def item_change(self,item):
        return self.i(item).float().tanh()

    def delta(self,q,scene,item,proj):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            q0,dq=self.query(q,scene,proj)
            base=item[:,:,:WIDTH]
            result=(base@dq.unsqueeze(2)).squeeze(2).float()
            if self.arm=="joint":
                di=self.item_change(item)
                result+=(di@(q0+dq).unsqueeze(2)).squeeze(2).float()
        return result/WIDTH**.5


def read_views(args):
    recorded=json.loads((args.packs/"preparation.json").read_text())
    views=[]
    for i in range(2):
        with np.load(args.packs/f"view{i}.npz") as z:
            ids=z["donors"]
            if i and not np.array_equal(ids,donors):
                raise ValueError("Donor sets changed between views")
            donors=ids
            views.append({k:z[k] for k in ("query","scene","candidates")})
    with np.load(args.root/"proc/holdout.npz") as z:
        if np.intersect1d(z["pl"],donors).size:
            raise ValueError("Donor overlapped a held-out playlist")
    if (len(donors)!=200000 or len(np.unique(donors))!=len(donors) or
        recorded["entire_heldout_aliases_excluded"]!=110000):
        raise ValueError("Unexpected donor coverage")
    order=np.random.default_rng(SEED).permutation(len(donors))
    check=np.sort(order[:4000])
    train=np.sort(order[4000:])
    obs=views[0]["candidates"][train,:3].ravel()
    possible=np.unique(obs[(obs>=0)&(obs<SIZE)])
    pca_ids=np.sort(np.random.default_rng(SEED+7).choice(possible,32768,replace=False))
    return recorded,donors,train,check,views,pca_ids


def losses(gallery,model,q,case,pool):
    idx=pool.clamp_min(0).long()
    native=(gallery.items[idx]@q.half().unsqueeze(2)).squeeze(2).float()+gallery.bias[idx]
    if model is None:
        logits=native
        regularize=native.new_zeros(())
    else:
        delta=model.delta(q,case,gallery.feat[idx],gallery.proj)
        logits=native+delta
        regularize=.002*delta.square().mean()
    prob=(logits/1.4).masked_fill(pool<0,-torch.inf).log_softmax(1)
    pos=pool[:,:POS]>=0
    loss=-(prob[:,:POS].masked_fill(~pos,0.).sum(1)/pos.sum(1).clamp_min(1))
    return loss,regularize


@torch.inference_mode()
def donor_loss(gallery,model,views,idx,batch):
    if model is not None: model.eval()
    scores=[]
    for data in views:
        valid=[]
        for sel in idx.split(batch):
            loss,_=losses(gallery,model,*(x[sel] for x in data))
            valid.append(loss)
        scores.append(float(torch.cat(valid).mean()))
    return scores


def run(args):
    start=monotonic()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(20*1024**3/torch.cuda.get_device_properties(0).total_memory)
    if torch.cuda.mem_get_info()[0]<14*1024**3:
        raise RuntimeError("Insufficient GPU space for the matched towers")
    recorded,donors,train,check,views,pca_ids=read_views(args)
    gallery=Gallery(args,pca_ids)
    slices=[tuple(cuda(v[k]) for k in ("query","scene","candidates")) for v in views]
    train,check=cuda(train),cuda(check)
    native=donor_loss(gallery,None,slices,check,args.batch)
    info={"sources":["frozen native item vectors","supplied collaborative quantized embedding and scale","first 16 audio principal coordinates","popularity and training support"],
          "native_donor_validation_nll":native,"donors":len(donors),"fit":len(train),"held_back":len(check),"heldout_aliases_excluded":110000,
          "teacher_replay":recorded["native_teacher_replay"],"raw_donor_note":recorded["independence_note"],
          "donor_readout_note":"The newly fitted towers exclude the 4,000 readout donors; the frozen teacher was trained on these permissible raw playlists.",
          "training_row_sha256":hashlib.sha256(donors[train.cpu().numpy()].tobytes()).hexdigest(),
          "donor_readout_sha256":hashlib.sha256(donors[check.cpu().numpy()].tobytes()).hexdigest(),
          "projection_sha256":sha(args.out/"projection.npz"),"arms":{}}
    for arm in ARMS:
        torch.manual_seed(SEED)
        model=Model(arm).cuda()
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0007,weight_decay=.025)
        best=np.inf;history=[]
        for epoch in range(args.epochs):
            t=monotonic()
            gen=torch.Generator(device="cuda").manual_seed(SEED+epoch)
            order=train[torch.randperm(len(train),generator=gen,device="cuda")]
            data=slices[epoch%2]
            model.train();total=torch.zeros((),device="cuda")
            for sel in order.split(args.batch):
                optimizer.zero_grad(set_to_none=True)
                value,reg=losses(gallery,model,*(x[sel] for x in data))
                obj=value.mean()+reg
                obj.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step()
                total+=value.sum().detach()
            hold=donor_loss(gallery,model,slices,check,args.batch)
            history.append(dict(epoch=epoch+1,training_nll=float(total/len(train)),readout_nll=hold,seconds=monotonic()-t))
            print(arm,history[-1],flush=True)
            if not np.isfinite(hold).all():
                raise ValueError("Nonfinite donor NLL")
            if np.mean(hold)<best:
                best=float(np.mean(hold))
                best_epoch=epoch+1
                torch.save({"arm":arm,"epoch":best_epoch,"state":{k:v.cpu() for k,v in model.state_dict().items()}},args.out/(arm+".pt"))
        info["arms"][arm]={"parameters":sum(x.numel() for x in model.parameters()),"best_epoch":best_epoch,"readout":best,
                           "weights_sha256":sha(args.out/(arm+".pt")),"history":history}
        save_json(args.out/"training.json",info)
        del model,optimizer
    info["seconds"]=monotonic()-start
    info["peak_gpu_reserved_gib"]=torch.cuda.max_memory_reserved()/1024**3
    save_json(args.out/"training.json",info)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--packs",type=Path,default=Path("/dev/shm/dz-fresh-r12-views-retry"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--batch",type=int,default=256)
    run(p.parse_args())
