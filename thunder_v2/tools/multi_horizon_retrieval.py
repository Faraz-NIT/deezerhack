"""Learn three ordered-future score heads on exact raw playlist prefixes."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

from adapt_neural_retrieval import retrieve
from evaluate_privileged_rank_distillation import DEV, RESERVE, VAL
from privileged_rank_distillation import guarded_device, row_digest, seed_matrix
from tail_ceiling import load


SOURCES = ["https://hexiangnan.github.io/papers/www20-future-rec.pdf", "https://arxiv.org/abs/2305.10824"]
METHODS = ("native", "all_future", "ordered", "shuffled")
ARMS = METHODS[1:]
SCENARIOS = np.array([1, 2, 3, 4])
PREFIX = np.array([0, 1, 5, 10, 10, 25])
FIT = np.r_[10_000:50_000, 80_000:110_000]
PANELS = {"development": DEV, "validation": VAL, "reserve": RESERVE}
SEED = 20273
WIDTH = 120
POSITIVES = 5
NEGATIVES = 128
HEADS = 3
DIM = 512


def ordered_future(sequence, visible, eligible):
    if len(sequence) <= len(visible) or not np.array_equal(sequence[:len(visible)], visible):
        raise ValueError("Visible tracks did not match the original ordered training prefix.")
    suffix = sequence[len(visible):]
    items, first = np.unique(suffix, return_index=True)
    allowed = (items >= 0) & (items < eligible) & ~np.isin(items, visible)
    items, first = items[allowed], first[allowed]
    band = np.searchsorted((5, 20), first, side="right")
    return tuple(items[band == j] for j in range(HEADS))


def exact_targets(root, rows, eligible):
    ptr, idx = (load(root, f"proc/train_{kind}.npy") for kind in ("indptr", "indices"))
    with load(root, "proc/holdout.npz") as source:
        data = {key: source[key] for key in ("pl", "scenario", "seed_ptr", "seed_idx", "hid_ptr", "hid_idx")}
    scene = data["scenario"][rows]
    if not np.isin(scene, SCENARIOS).all() or np.any(np.diff(data["seed_ptr"])[rows] != PREFIX[scene]):
        raise ValueError("Temporal targets require precisely the four ordered benchmark scenarios.")
    visible = seed_matrix(data["seed_ptr"], data["seed_idx"], rows)[:, :10]
    targets = []
    for i, row in enumerate(rows):
        raw = data["pl"][row]
        a, b = ptr[raw:raw+2]
        seeds = visible[i, :PREFIX[scene[i]]]
        future = ordered_future(idx[a:b], seeds, eligible)
        left, right = data["hid_ptr"][row:row+2]
        archived = data["hid_idx"][left:right]
        expected = np.setdiff1d(archived[archived < eligible], seeds)
        if not np.array_equal(np.sort(np.concatenate(future)), expected):
            raise ValueError(f"Raw ordered hidden suffix and official hidden IDs disagree on mask {row}.")
        targets.append(future)
    return visible, scene, targets


def sampled(visible, truth, native, eligible, rng, shuffle_rng):
    candidates = np.full((len(visible), HEADS*POSITIVES+NEGATIVES), -1, dtype=np.int64)
    bands = np.full((len(visible), HEADS*POSITIVES), -1, dtype=np.int64)
    for i, (seeds, groups, hard) in enumerate(zip(visible, truth, native, strict=True)):
        start = 0
        for code, pos in enumerate(groups):
            length = min(len(pos), POSITIVES)
            candidates[i, start:start+length] = rng.choice(pos,length,replace=False)
            bands[i, start:start+length] = code
            start += length
        exact = np.r_[seeds, *groups]
        accepted = hard[(hard >= 0) & (hard < eligible) & ~np.isin(hard, exact)]
        accepted = accepted[np.sort(np.unique(accepted,return_index=True)[1])]
        keep, tail = accepted[:NEGATIVES//2], accepted[NEGATIVES//2:]
        negative = np.r_[keep, rng.choice(tail,min(len(tail),NEGATIVES-len(keep)),replace=False)]
        if not start or not len(negative):
            raise ValueError("Missing positive continuation or active hard negatives in a retained fit mask.")
        offset = HEADS * POSITIVES
        candidates[i,offset:offset+len(negative)] = negative
    shuffled = bands.copy()
    for row in shuffled:
        use = row >= 0
        row[use] = shuffle_rng.permutation(row[use])
    return candidates, bands, shuffled


class Catalog:
    def __init__(self, root, device):
        self.size = pq.ParquetFile(root / "proc/track_text.parquet").metadata.num_rows
        self.device = device
        item = np.load(root / "nn/out_v2/item_emb.npy", mmap_mode="c", allow_pickle=False)[:self.size]
        bias = load(root,"nn/out_v2/item_bias.npy")[:self.size]
        if item.shape != (self.size,DIM) or len(bias)!=self.size:
            raise ValueError("Official track IDs and archived B+C embeddings do not align.")
        self.items = torch.as_tensor(item, device=device)
        self.bias = torch.as_tensor(bias.copy(), dtype=torch.float16, device=device)

    def features(self, visible):
        known = (visible >= 0) & (visible < self.size)
        return self.items[torch.where(known,visible,0)], known


class HorizonAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Linear(DIM,128)
        self.song = nn.Linear(DIM,128,bias=False)
        self.position = nn.Embedding(10,128)
        self.scenario = nn.Embedding(6,128)
        layer = nn.TransformerEncoderLayer(128,4,256,dropout=.10,batch_first=True,norm_first=True)
        self.encoder = nn.TransformerEncoder(layer,1,enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(128),nn.Linear(128,224),nn.SiLU(),nn.Linear(224,HEADS*DIM))
        nn.init.normal_(self.out[-1].weight,std=.004)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, q, seeds, visible, scenario):
        anchor = self.context(F.layer_norm(q.float(),(DIM,))) + self.scenario(scenario)
        context = self.song(F.normalize(seeds.float(),dim=2)*10.) + self.position(torch.arange(seeds.shape[1],device=q.device))[None]
        state = self.encoder(torch.cat((anchor[:,None], context),dim=1), src_key_padding_mask=F.pad(~visible,(1,0),value=False))
        delta = self.out(state[:,0]).reshape(-1,HEADS,DIM).float().tanh()
        return delta * (.35 * q.float().norm(dim=1,keepdim=True) / DIM ** .5)[:,:,None]


def likelihood(logits, bands, valid, arm):
    width = bands.shape[1]
    pool = logits.mean(1).masked_fill(~valid,-1e4).log_softmax(1)[:,:width]
    active = bands>=0
    complete = -(pool*active).sum(1).div(active.sum(1)).mean()
    if arm == "all_future":
        return complete, complete, complete.new_zeros(())
    local = logits.masked_fill(~valid[:,None],-1e4).log_softmax(2)[:,:,:width]
    correct = local.gather(1,bands.clamp_min(0)[:,None]).squeeze(1)
    horizon = -(correct*active).sum(1).div(active.sum(1)).mean()
    return .4*complete + .6*horizon, complete, horizon


def fit_model(args, catalog, model, arm, q, ids, scene, known, truth, native):
    started = monotonic()
    device = catalog.device
    opt = torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.025)
    rng = np.random.default_rng(SEED+1)
    shuffle = np.random.default_rng(SEED+2)
    history = []
    for epoch in range(args.epochs):
        sample, actual, control = sampled(known,truth,native,catalog.size,rng,shuffle)
        pool = torch.as_tensor(sample,device=device)
        labels = torch.as_tensor(control if arm=="shuffled" else actual,device=device)
        permutation = torch.Generator(device=device).manual_seed(SEED+epoch)
        totals = torch.zeros(3,device=device)
        steps = 0
        model.train()
        for batch in torch.randperm(len(q),generator=permutation,device=device).split(args.batch):
            query, current = q[batch], pool[batch]
            indices = current.clamp_min(0)
            visible, mask = catalog.features(ids[batch])
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
                delta = model(query,visible,mask,scene[batch])
            shifted=(query[:,None]+delta).half()
            scores=(shifted @ catalog.items[indices].transpose(1,2)).float() + catalog.bias[indices][:,None]
            objective, all_loss, future_loss = likelihood(scores/1.4,labels[batch],current>=0,arm)
            relative = delta.norm(dim=2)/query.norm(dim=1,keepdim=True).clamp_min(.1)
            loss=objective+.10*relative.square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            totals += torch.stack((loss.detach(),all_loss.detach(),future_loss.detach()))
            steps+=1
        metric=(totals.cpu()/steps).tolist()
        if not np.isfinite(metric).all():
            raise ValueError("Temporal training loss became nonfinite.")
        history.append({"steps":steps,"objective":metric[0],"pooled_nll":metric[1],"horizon_nll":metric[2],
                        "positive_targets_by_horizon":np.bincount(actual[actual>=0],minlength=HEADS).tolist(),
                        "permutation_changed":float(np.mean(control[actual>=0]!=actual[actual>=0]))})
        print(f"{arm} epoch {epoch+1}: pooled {metric[1]:.5f}, horizon {metric[2]:.5f} | {monotonic()-started:.1f}s",flush=True)
    return history


def train(args,catalog):
    args.output.mkdir(parents=True,exist_ok=False)
    began=monotonic()
    with load(args.root,"proc/holdout.npz") as masks:
        ordered=FIT[np.isin(masks["scenario"][FIT],SCENARIOS)]
    rows=np.sort(np.random.default_rng(SEED).choice(ordered,min(args.fit,len(ordered)),replace=False))
    visible, scenario, positive=exact_targets(args.root,rows,catalog.size)
    keeps=np.array([any(len(h) for h in row) for row in positive])
    if not keeps.any():
        raise ValueError("No metadata-eligible future track was found in the training prefixes.")
    rows,visible,scenario=rows[keeps],visible[keeps],scenario[keeps]
    truth=[labels for labels,keep in zip(positive,keeps,strict=True) if keep]
    native=load(args.root,"nn/out_v2/holdout_ix.npy")[rows]
    q=torch.as_tensor(load(args.root,"nn/out_v2/q_holdout.npy")[rows],device=catalog.device)
    ids=torch.as_tensor(visible,device=catalog.device)
    scene=torch.as_tensor(scenario,dtype=torch.long,device=catalog.device)
    print(f"Verified {len(rows):,} raw prefix/suffix masks, scenario counts {np.bincount(scenario,minlength=6).tolist()}",flush=True)
    history={}
    for arm in ARMS:
        torch.manual_seed(SEED)
        model=HorizonAdapter().to(catalog.device)
        history[arm]=fit_model(args,catalog,model,arm,q,ids,scene,visible,truth,native)
        torch.save({"state":{name:v.cpu() for name,v in model.state_dict().items()},"arm":arm,
                    "rows_sha256":row_digest(rows)},args.output/f"{arm}.pt")
    if len({tuple(record["steps"] for record in logs) for logs in history.values()})!=1:
        raise ValueError("The ARMS did not share optimizer steps.")
    report={"papers":SOURCES,"metadata_tracks":catalog.size,"scenarios":SCENARIOS.tolist(),"valid_fit_count":len(rows),
            "fit_scenarios":np.bincount(scenario,minlength=6).tolist(),"fit_windows":[[10000,50000],[80000,110000]],
            "fit_rows_sha256":row_digest(rows),"horizon_cutoffs":[5,20],"inference": "arithmetic average of all three residual heads",
            "training":history,"seconds":monotonic()-began}
    (args.output/"training.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


def native_search(q,catalog,seeds,batch):
    result=retrieve(q,catalog.items,catalog.bias,seeds,WIDTH,batch)
    ids, scores=result
    if ids.min()<0 or ids.max()>=catalog.size or not np.isfinite(scores).all() or np.any((ids[:,:,None]==seeds[:,None,:]).any(2)):
        raise ValueError("The exact horizon retrieval returned a visible or ineligible metadata ID.")
    return result


@torch.inference_mode()
def forecast(args,catalog,models,rows,seeds,scenario,q,want_diagnostics):
    result={"rows":rows,"eligible_catalog":np.array(catalog.size)}
    query=torch.as_tensor(q,device=catalog.device)
    result["native_ids"],result["native_scores"]=native_search(query,catalog,seeds,args.search_batch)
    use=np.flatnonzero(np.isin(scenario,SCENARIOS))
    current=seeds[use,:10]
    if np.any((current>=0).sum(1)!=PREFIX[scenario[use]]):
        raise ValueError("Query has the wrong number of real ordered seed tracks.")
    known=torch.as_tensor(current,device=catalog.device)
    scene=torch.as_tensor(scenario[use],dtype=torch.long,device=catalog.device)
    original=query[use]
    result["active_positions"]=use
    for arm, model in models.items():
        prediction=[]
        for lo in range(0,len(use),args.batch):
            window=slice(lo,lo+args.batch)
            features, valid=catalog.features(known[window])
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                prediction.append(model(original[window],features,valid,scene[window]))
        delta=torch.cat(prediction)
        adjusted,scores=native_search(original+delta.mean(1),catalog,current,args.search_batch)
        full_ids, values = result["native_ids"].copy(),result["native_scores"].copy()
        full_ids[use],values[use]=adjusted,scores
        result[f"{arm}_ids"],result[f"{arm}_scores"]=full_ids,values
        if want_diagnostics and arm in ("ordered","shuffled"):
            for index in range(HEADS):
                result[f"{arm}_head{index}_ids"],_=native_search(original+delta[:,index],catalog,current,args.search_batch)
        print(f"{arm} exact catalog aggregate rendered for {len(use):,} ordered masks",flush=True)
    return result


def render(args,catalog):
    models={}
    for arm in ARMS:
        saved=torch.load(args.output/f"{arm}.pt",map_location="cpu",weights_only=True)
        if saved["arm"]!=arm:
            raise ValueError("A checkpoint was assigned to the wrong target protocol.")
        model=HorizonAdapter().to(catalog.device)
        model.load_state_dict(saved["state"])
        models[arm]=model.eval()
    args.proposals.mkdir(parents=True,exist_ok=True)
    if args.test_heads:
        with np.load(args.test_heads,allow_pickle=False) as data:
            rows=data["rows"]
            if not np.array_equal(rows,np.arange(7000)):
                raise ValueError("The official scenario rows are not in test order.")
            seeds=seed_matrix(data["seed_ptr"],data["seed_idx"],rows)
            scene=data["scenario"]
        result=forecast(args,catalog,models,rows,seeds,scene,load(args.root,"nn/out_v2/q_test.npy"),False)
        np.savez_compressed(args.proposals/"test.npz",**result)
        return
    q=load(args.root,"nn/out_v2/q_holdout.npy")
    with load(args.root,"proc/holdout.npz") as data:
        seed_ptr, seed_idx, scene=(data[key] for key in ("seed_ptr","seed_idx","scenario"))
    for name,rows in PANELS.items():
        seeds=seed_matrix(seed_ptr,seed_idx,rows)
        result=forecast(args,catalog,models,rows,seeds,scene[rows],q[rows],name=="validation")
        np.savez_compressed(args.proposals/f"{name}.npz",**result)
        print(f"Saved {name}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--proposals",type=Path)
    p.add_argument("--test-heads",type=Path)
    p.add_argument("--render",action="store_true")
    p.add_argument("--fit",type=int,default=48_000)
    p.add_argument("--epochs",type=int,default=4)
    p.add_argument("--batch",type=int,default=256)
    p.add_argument("--search-batch",type=int,default=256)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--min-free-gib",type=float,default=55.)
    args=p.parse_args()
    if (args.render and args.proposals is None) or min(args.fit,args.batch,args.epochs,args.search_batch)<1:
        p.error("Invalid matching fit settings or missing proposal directory for replay.")
    catalog=Catalog(args.root,guarded_device(args.threads,args.min_free_gib))
    if args.render:
        render(args,catalog)
    else:
        train(args,catalog)


if __name__=="__main__":
    main()
