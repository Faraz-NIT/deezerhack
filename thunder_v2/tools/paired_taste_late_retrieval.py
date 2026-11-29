"""Train candidate-dependent playlist taste vectors from two masked views per donor."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from directional_sequence_control import export, read_panel, score, validate_lists
from evaluate_retrained_towers import parent, seed_matrix
from item_effect_rerank import rerank, truth
from paired_playlist_score import evaluate
from retrain_residual_towers import Gallery, ITEM_WIDTH, POS, SEED, SIZE, cpu_load, cuda, save_json, sha


DIM, HEADS, DEPTH = 32, 3, 1000
METHODS = ("late","mean","shuffled")
WEIGHTS = (0., .005, .0125, .025, .05)


class Taste(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.track = nn.Sequential(nn.Linear(ITEM_WIDTH,64),nn.SiLU(),nn.Linear(64,DIM))
        self.seed = nn.Linear(DIM,DIM,bias=False)
        self.gate = nn.Sequential(nn.Linear(2*DIM,24),nn.SiLU(),nn.Linear(24,1))
        self.bias = nn.Parameter(torch.tensor(.15))

    def items(self, features):
        return F.normalize(features[...,:DIM].float()*.12+self.track(features.float()),dim=-1)

    def profiles(self, features, mask):
        token = F.normalize(self.seed(self.items(features)),dim=-1)
        pooled = (token*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        reliability = self.gate(torch.cat((token,pooled[:,None].expand_as(token)),-1)).squeeze(-1).sigmoid()
        affinity = torch.bmm(token,token.transpose(1,2))
        utility = ((token*pooled[:,None]).sum(-1)+.15*reliability).masked_fill(~mask,-100.)
        batch = torch.arange(len(mask),device=mask.device)
        chosen = torch.zeros_like(mask)
        distance = torch.zeros_like(utility)
        centers=[]
        for h in range(HEADS):
            j=utility.argmax(1)
            centers.append(j)
            chosen=chosen.scatter(1,j[:,None],True)
            near=affinity[batch,j]
            distance=near if h==0 else torch.maximum(distance,near)
            utility=(-distance+.15*reliability).masked_fill(~mask|chosen,-100.)
        ix=torch.stack(centers,1)
        active=(torch.arange(HEADS,device=mask.device)[None,:]<mask.sum(1,keepdim=True))
        active[:,0]=True
        representative=token[batch[:,None],ix]
        assignment=torch.bmm(token,representative.transpose(1,2)).masked_fill(~active[:,None,:],-100.).argmax(-1)
        onehot=F.one_hot(assignment,HEADS).float()*mask[:,:,None]
        cluster=torch.bmm(onehot.transpose(1,2),token)/onehot.sum(1).clamp_min(1)[:,:,None]
        vec=F.normalize(.75*representative+.25*cluster,dim=-1)
        mass=(onehot*(.5+reliability[:,:,None])).sum(1)
        mass=(mass+.2)*active
        w=mass/mass.sum(1,keepdim=True)
        return vec,w,active

    def logits(self,row,items,bias):
        vec,w,active=row
        sim=torch.bmm(vec,items.transpose(1,2)).float()
        avg=(sim*w[:,:,None]).sum(1)
        if self.mode=="late":
            sim=sim.masked_fill(~active[:,:,None],-100.)
            avg=.70*sim.amax(1)+.30*avg
        return 14.*avg+self.bias.clamp(0.,.7)*bias


def visible(gallery,seed):
    mask=(seed>=0)&(seed<SIZE)
    keys=torch.where(mask,seed,0).long()
    return gallery.feat[keys],mask


def shared_loss(a,b,ids_a,ids_b):
    equal=(ids_a[:,:,None]==ids_b[:,None,:])&(ids_a[:,:,None]>=0)
    valid=equal.any(-1)
    ib=equal.long().argmax(-1)
    xa=(a/2.).masked_fill(~valid,-300.)
    xb=(torch.gather(b,1,ib)/2.).masked_fill(~valid,-300.)
    pa,pb=xa.softmax(1),xb.softmax(1)
    midpoint=.5*(pa+pb)
    kl=.5*((pa*(pa.clamp_min(1e-12).log()-midpoint.clamp_min(1e-12).log())).sum(1)+
           (pb*(pb.clamp_min(1e-12).log()-midpoint.clamp_min(1e-12).log())).sum(1))
    return kl,valid.sum(1)>=2


def training_view(net,gallery,seed,pool,random_ids,logq,logfreq):
    seed_features,mask=visible(gallery,seed)
    positive=pool[:,:POS]>=0
    all_ids=torch.cat((pool.clamp_min(0).long(),random_ids),dim=1)
    features=gallery.feat[all_ids]
    output=net.logits(net.profiles(seed_features,mask),net.items(features),logfreq[all_ids])
    hard=output[:,:pool.shape[1]].masked_fill(pool<0,-300.)
    loss_h=-hard.log_softmax(1)[:,:POS]
    collision=(random_ids[:,:,None]==pool[:,None,:POS]).any(2)
    terms=(output[:,pool.shape[1]:]-logq).masked_fill(collision,-torch.inf).logsumexp(1,keepdims=True)
    loss_g=F.softplus(terms-hard[:,:POS])
    # Build a training target only from the actual hidden positives in this mask.
    unit=F.normalize(features[:,:POS,:64].float(),dim=-1)
    valid_first=positive.long().argmax(1)
    batch=torch.arange(len(seed),device=seed.device)
    corr=(unit*unit[batch,valid_first][:,None]).sum(-1).masked_fill(~positive,2.)
    far=corr.argmin(1)
    second=(unit*unit[batch,far][:,None]).sum(-1)
    group=(second>corr)&positive
    n0=(positive&~group).sum(1,keepdim=True)
    n1=group.sum(1,keepdim=True)
    diverse=(n0[:,0]>=2)&(n1[:,0]>=2)&(corr[batch,far]<.35)
    ordinary=positive/positive.sum(1,keepdim=True).clamp_min(1)
    balanced=.5*((positive&~group)/n0.clamp_min(1)+group/n1.clamp_min(1))
    target=torch.where(diverse[:,None],balanced,ordinary)
    risk=(target*(.45*loss_h+.55*loss_g)).sum(1)
    return risk,hard[:,:POS],mask.any(1),diverse


def packs(args):
    views=[]
    for i in range(2):
        with np.load(args.packs/f"view{i}.npz") as z:
            ids=z["donors"]
            if i and not np.array_equal(ids,donors):
                raise ValueError("Two donor views are not aligned")
            donors=ids
            views.append(tuple(cuda(z[k]) for k in ("seed","candidates")))
    with np.load(args.root/"proc/holdout.npz") as z:
        if np.intersect1d(z["pl"],donors).size:
            raise ValueError("Donor overlaps held-out playlists")
    use=np.random.default_rng(SEED).permutation(len(donors))
    if len(donors)!=200000 or len(np.unique(donors))!=len(donors):
        raise ValueError("Unexpected donor set")
    return views,cuda(use[4000:]),cuda(use[:4000])


def fit(args,gallery,cnt):
    views,train,check=packs(args)
    counts=cuda(cnt)
    cdf=counts.long().cumsum(0)
    total=int(cdf[-1])
    logfreq=counts.log1p()
    def batch_loss(model,ix,gen):
        shape=(len(ix),32)
        uniform=torch.randint(SIZE,shape,device="cuda",generator=gen)
        pop=torch.searchsorted(cdf,torch.randint(total,shape,device="cuda",generator=gen),right=True)
        random=torch.cat((uniform,pop),dim=1)
        logq=(64*(.5/SIZE+.5*counts[random]/total)).log()
        parts=[training_view(model,gallery,s[ix],p[ix],random,logq,logfreq) for s,p in views]
        js,both=shared_loss(parts[0][1],parts[1][1],views[0][1][ix,:POS],views[1][1][ix,:POS])
        different=(views[0][0][ix]!=views[1][0][ix]).any(1)
        shared=both&different&parts[0][2]&parts[1][2]&(parts[0][3]|parts[1][3])
        weight=parts[0][2].float()+parts[1][2].float()
        denom=weight.sum().clamp_min(1.)
        risk=(parts[0][0]*parts[0][2]+parts[1][0]*parts[1][2]).sum()/denom
        js=(js*shared).sum()/shared.sum().clamp_min(1)
        div=(parts[0][3]&parts[0][2]).sum()+(parts[1][3]&parts[1][2]).sum()
        return risk+.25*js,torch.stack((div,shared.sum(),weight.sum(),different.sum()))
    models={}
    report={"fit_groups":len(train),"readout_groups":len(check),"all_evaluation_donors_excluded":True,
            "description":"Two independent donor masks, balanced mass across two frozen-geometry hidden clusters where both have at least two tracks, and shared-hidden-song JS on distinct eligible masks.",
            "literature":["https://arxiv.org/abs/2004.12832","https://arxiv.org/abs/2005.09347"],
            "models":{}}
    for method in ("late","mean"):
        torch.manual_seed(933201)
        model=Taste(method).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02)
        hist=[]
        for epoch in range(2):
            started=monotonic()
            gen=torch.Generator(device="cuda").manual_seed(67901+epoch)
            order=train[torch.randperm(len(train),device="cuda",generator=gen)]
            support=torch.zeros(4,device="cuda")
            model.train()
            for ix in order.split(256):
                opt.zero_grad(set_to_none=True)
                loss,summary=batch_loss(model,ix,gen)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                support+=summary
            model.eval()
            with torch.inference_mode():
                test_gen=torch.Generator(device="cuda").manual_seed(67903)
                readout=sum(batch_loss(model,ix,test_gen)[0]*len(ix) for ix in check.split(256))/len(check)
            hist.append({"epoch":epoch+1,"donor_objective":float(readout),"diverse_hidden_views":int(support[0]),
                         "matched_mask_consistency_groups":int(support[1]),"visible_views":int(support[2]),
                         "distinct_mask_groups":int(support[3]),"seconds":monotonic()-started})
            print(method,hist[-1],flush=True)
        out=args.out/(method+".pt")
        torch.save({"state":{k:v.cpu() for k,v in model.state_dict().items()},"mode":method},out)
        models[method]=model
        report["models"][method]={"history":hist,"sha256":sha(out),"parameters":sum(p.numel() for p in model.parameters())}
        save_json(args.out/"training.json",report)
    return models


@torch.inference_mode()
def catalog_matrices(models,gallery):
    result={}
    for k,model in models.items():
        matrix=torch.empty((SIZE,DIM),dtype=torch.float16,device="cuda")
        for begin in range(0,SIZE,65536):
            s=slice(begin,min(SIZE,begin+65536))
            matrix[s]=model.items(gallery.feat[s]).half()
        result[k]=matrix
    return result


def shuffled_seeds(f,seeds):
    alt=np.empty_like(seeds)
    for sc in range(6):
        ids=np.flatnonzero(f["scenario"]==sc)
        perm=np.random.default_rng(75129+sc).permutation(ids)
        alt[perm]=seeds[np.roll(perm,1)]
    return alt


@torch.inference_mode()
def profiles(net,gallery,seeds):
    x,m=visible(gallery,cuda(seeds))
    return net.profiles(x,m)


@torch.inference_mode()
def dense_signals(f,gallery,models,matrices,logfreq):
    seeds=seed_matrix(f)
    swapped=shuffled_seeds(f,seeds)
    result={k:np.zeros(f["ids"].shape,np.float32) for k in METHODS}
    for begin in range(0,len(seeds),128):
        s=slice(begin,min(begin+128,len(seeds)))
        ids=cuda(f["ids"][s].clip(min=0)).long()
        for method in METHODS:
            k="mean" if method=="mean" else "late"
            model=models[k]
            q=profiles(model,gallery,swapped[s] if method=="shuffled" else seeds[s])
            value=model.logits(q,matrices[k][ids].float(),logfreq[ids]).cpu().numpy()
            for j,n in enumerate(f["lengths"][s]):
                if not np.any((seeds[s][j]>=0)&(seeds[s][j]<SIZE)):
                    continue
                v=value[j,:n]
                low,mid,hi=np.quantile(v,(.10,.50,.90))
                result[method][begin+j,:n]=np.clip((v-mid)/max(hi-low,1e-5),-1.5,1.5)
    return result


@torch.inference_mode()
def exact_catalog(f,keep,gallery,models,matrices,logfreq):
    seeds=seed_matrix(f)
    swapped=shuffled_seeds(f,seeds)
    result={k:np.empty((len(keep),DEPTH),np.int32) for k in METHODS}
    for start in range(0,len(keep),64):
        ix=keep[start:start+64]
        observed=seeds[ix]
        for method in METHODS:
            k="mean" if method=="mean" else "late"
            model=models[k]
            v,w,active=profiles(model,gallery,swapped[ix] if method=="shuffled" else observed)
            best=torch.full((len(ix),DEPTH),-torch.inf,device="cuda")
            places=torch.full_like(best,-1,dtype=torch.long)
            for begin in range(0,SIZE,131072):
                end=min(begin+131072,SIZE)
                t=matrices[k][begin:end]
                if k=="mean":
                    scores=((v*w[:,:,None]).sum(1).half()@t.T).float()
                else:
                    sim=(v.reshape(-1,DIM).half()@t.T).view(len(ix),HEADS,-1).float()
                    scores=.7*sim.masked_fill(~active[:,:,None],-100.).amax(1)+.3*(sim*w[:,:,None]).sum(1)
                scores=14*scores+model.bias.clamp(0.,.7)*logfreq[begin:end]
                a,b=np.nonzero((observed>=begin)&(observed<end))
                scores[cuda(a).long(),cuda(observed[a,b]-begin).long()]=-torch.inf
                val,pos=scores.topk(DEPTH,dim=1)
                best,ranks=torch.cat((best,val),1).topk(DEPTH,dim=1)
                places=torch.gather(torch.cat((places,pos+begin),1),1,ranks)
            result[method][start:start+len(ix)]=places.int().cpu().numpy()
    return result


def catalog_metrics(f,ix,pred):
    ret={}
    for k,rows in pred.items():
        agg=[]
        for i,tracks in zip(ix,rows,strict=True):
            relevant=truth(f,i)
            if np.unique(tracks).size!=DEPTH or np.any((tracks<0)|(tracks>=SIZE)):
                raise ValueError("Illegal top-1000 group")
            a,b=f["seed_ptr"][i:i+2]
            if np.isin(tracks,f["seed_idx"][a:b]).any():
                raise ValueError("Catalog contains visible track")
            hit=np.isin(tracks,relevant)
            disc=1/np.log2(np.arange(2,52))
            agg.append([hit.sum()/len(relevant),hit[:50].sum()/len(relevant),hit[:50]@disc/disc[:min(50,len(relevant))].sum(),np.count_nonzero(hit&~np.isin(tracks,f["ids"][i]))])
        ret[k]=np.mean(agg,axis=0).tolist()
    return ret


def run(args):
    t=monotonic()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(18*1024**3/torch.cuda.get_device_properties(0).total_memory)
    gallery=Gallery(SimpleNamespace(root=args.root,out=args.projection))
    del gallery.items,gallery.bias
    torch.cuda.empty_cache()
    with np.load(args.root/"feat/item_stats.npz") as z: counts=z["cnt"][:SIZE]
    models=fit(args,gallery,counts)
    matrices=catalog_matrices(models,gallery)
    logfreq=cuda(counts).log1p()
    report={"train":sha(args.out/"training.json"),"catalog_size":SIZE,"retrieval_depth":DEPTH,
            "catalog_sample":"Uniform within each seeded scenario, 128 rows per scenario per disjoint window; title-only has no seeds and is excluded from the standalone statistic.",
            "catalog_statistics":["mean recall@1000","mean recall@50","mean ndcg@50","mean hidden hits outside dense parent head at 1000"],
            "native_residual":"All scenarios in complete panels; seedless cases retain native predictions.","selected_arm":"late"}
    for key,name in (("development","development_60000_65000"),("fixed","validation"),("reserve","reserve_65000_70000"),("test","test")):
        if key=="test" and not report["qualified"]:continue
        f=read_panel(parent(args,name))
        delta=dense_signals(f,gallery,models,matrices,logfreq)
        rows=f["rows"]
        slices=[(62000,63500),(63500,65000)] if key=="development" else [(int(rows[0]),int(rows[-1])+1)]
        if key=="development":
            sweep={k:{} for k in METHODS}
            for k in METHODS:
                for weight in WEIGHTS:
                    ranks=rerank(f,delta[k],weight)
                    sweep[k][weight]=[score(f,ranks,(rows>=a)&(rows<b))["overall"]["score"] for a,b in slices]
            chosen=max(WEIGHTS,key=lambda w:(sweep["late"][w][0],-w))
            amount=chosen or .0125
            confirmed=bool(chosen and sweep["late"][chosen][1]>max(sweep["late"][0.][1],sweep["mean"][chosen][1],sweep["shuffled"][chosen][1]))
            report.update(development=sweep,amount=chosen,diagnostic=amount,confirmed=confirmed)
            print("Selected",chosen,"confirmed",confirmed,{a:v[amount] for a,v in sweep.items()},flush=True)
        ranks={"native":f["final_ids"],**{k:rerank(f,v,amount) for k,v in delta.items()}}
        for v in ranks.values():validate_lists(f,v)
        out=args.out/(key+"_ranks.npz")
        np.savez_compressed(out,rows=rows,**ranks)
        if key!="test":
            report.setdefault("standalone",{})
            for a,b in slices:
                selected=[]
                for scene in range(1,6):
                    eligible=np.flatnonzero((rows>=a)&(rows<b)&(f["scenario"]==scene))
                    take=min(128,len(eligible))
                    selected.extend(np.random.default_rng(44019+scene+a).choice(eligible,take,replace=False))
                ix=np.sort(selected)
                pred=exact_catalog(f,ix,gallery,models,matrices,logfreq)
                dest=args.out/f"catalog_{a}_{b}.npz"
                np.savez_compressed(dest,rows=rows[ix],**pred)
                report["standalone"][str(a)]={"rows":len(ix),"metrics":catalog_metrics(f,ix,pred),"rank_sha256":sha(dest)}
                print("Exact full catalog",a,report["standalone"][str(a)],flush=True)
        if key in ("fixed","reserve"):
            rated={k:score(f,v)["overall"] for k,v in ranks.items()}
            expected=.2278138917706327 if key=="fixed" else .22501685257671422
            if abs(rated["native"]["score"]-expected)>1e-12:raise ValueError("Native checkpoint mismatch")
            report[key]={"scores":rated,"ranks_sha256":sha(out),"paired":evaluate(f,ranks["late"],500,36721)}
            print(key,{k:v["score"] for k,v in rated.items()},flush=True)
            if key=="reserve":
                report["qualified"]=bool(confirmed and all(report[p]["scores"]["late"]["score"]>max(v["score"] for k,v in report[p]["scores"].items() if k!="late") for p in ("fixed","reserve")))
        elif key=="test":
            report["submission_sha256"]=export(args.root,args.out/"submission.csv",f,ranks["late"])
        save_json(args.out/"metrics.json",report)
    report.update(seconds=monotonic()-t,peak_gib=torch.cuda.max_memory_reserved()/1024**3)
    save_json(args.out/"metrics.json",report)
    print("Finished",report["qualified"],report["seconds"],report["peak_gib"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--packs",type=Path,default=Path("/dev/shm/dz-fresh-r12-views-retry"))
    p.add_argument("--projection",type=Path,default=Path.home()/"dz/experiment_parallel/research_next/arch_towers/fit")
    p.add_argument("--parent",type=Path,default=Path("/dev/shm/deezer_native_sl001_round13_heads"))
    p.add_argument("--reserve",type=Path,default=Path("/dev/shm/deezer_native_aligned_reserve_r13/reserve_65000_70000.npz"))
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
