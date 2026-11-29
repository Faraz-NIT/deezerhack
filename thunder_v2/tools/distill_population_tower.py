"""Warm-start the multimodal tower with known-probability negatives and ranking distillation."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from time import monotonic

import numpy as np
import torch

from directional_sequence_control import export, read_panel, score, validate_lists
from evaluate_retrained_towers import parent
from item_effect_rerank import rerank, truth
from paired_playlist_score import evaluate
from retrain_residual_towers import Gallery, Model, POS, SEED, SIZE, cpu_load, cuda, read_views, save_json, sha


STUDIES = ("true_teacher", "shuffled_teacher", "continued_joint")
WEIGHTS = (0., .003, .0075, .015, .03)
ORIGINAL = .0125
TEMP = 2.
FEATURE_WEIGHT = (.40, .35, .25)


def sample_negatives(counts, cdf, batch, gen):
    # Stratified mixture with 32 draws per component; the balance density is known.
    shape=(batch,32)
    uniform=torch.randint(SIZE,shape,device="cuda",generator=gen)
    frequency=torch.searchsorted(cdf,torch.randint(int(cdf[-1]),shape,device="cuda",generator=gen),right=True)
    ids=torch.cat((uniform,frequency),dim=1)
    prob=.5/SIZE+.5*counts[ids]/cdf[-1]
    return ids, torch.log(64*prob)


def shuffle_teacher(logit, ids, valid, counts, gen):
    cut=(counts[ids]>=10).long()+(counts[ids]>=100).long()
    group=torch.where(valid,cut,3)
    target=group.argsort(dim=1,stable=True)
    source=(group+torch.rand(logit.shape,device=logit.device,generator=gen)*.9).argsort(1)
    return torch.empty_like(logit).scatter(1,target,torch.gather(logit,1,source))


def objective(gallery,model,q,scene,pool,counts,cdf,arm,gen,shuffle_gen):
    known=pool>=0
    positive=known[:,:POS]
    rare_mask=pool[:,:POS]
    neg,log_draw=sample_negatives(counts,cdf,len(pool),gen)
    ids=torch.cat((pool.clamp_min(0).long(),neg),dim=1)
    width=pool.shape[1]
    native=(gallery.items[ids]@q.half().unsqueeze(2)).squeeze(2).float()+gallery.bias[ids]
    delta=model.delta(q,scene,gallery.feat[ids],gallery.proj)
    output=native+delta
    student=output[:,:width]
    hard_logits=(student/1.4).masked_fill(~known,-torch.inf).log_softmax(1)
    hard=-(hard_logits[:,:POS].masked_fill(~positive,0).sum(1)/positive.sum(1).clamp_min(1))
    positive_logits=student[:,:POS]/1.4
    false_neg=(neg[:,:,None]==rare_mask[:,None,:]).any(-1)
    global_logz=(output[:,width:]/1.4-log_draw).masked_fill(false_neg,-torch.inf).logsumexp(1,keepdim=True)
    population=torch.nn.functional.softplus(global_logz-positive_logits)
    population=population.masked_fill(~positive,0.).sum(1)/positive.sum(1).clamp_min(1)
    freq=counts[ids[:,:width]]
    mass=torch.where(freq>=100,1.,torch.where(freq>=10,.40,.15)).log()
    teacher=native[:,:width]/TEMP
    if arm=="shuffled_teacher":
        teacher=shuffle_teacher(teacher,ids[:,:width],known,counts,shuffle_gen)
    target=(teacher+mass).masked_fill(~known,-1e7).softmax(1)
    projected=(student/TEMP+mass).masked_fill(~known,-1e7).log_softmax(1)
    kl=(target*(target.clamp_min(1e-20).log()-projected)).sum(1)*TEMP**2
    if arm=="continued_joint":
        loss=hard.mean()+.002*delta[:,:width].square().mean()
    else:
        a,b,c=FEATURE_WEIGHT
        loss=(a*hard+b*population+c*kl).mean()+.002*delta.square().mean()
    common=known & (freq>=100)
    common_rms=delta[:,:width].masked_fill(~common,0.).square().sum()/common.sum().clamp_min(1)
    return loss,torch.stack((hard.mean(),population.mean(),kl.mean(),common_rms.sqrt()))


def start_model(args):
    net=Model("joint")
    net.load_state_dict(torch.load(args.fit/"joint.pt",map_location="cpu",weights_only=True)["state"])
    return net.cuda()


def fit_all(args,gallery,counts):
    recorded,donor,train,check,views,_=read_views(args)
    train,check=cuda(train),cuda(check)
    batches=[tuple(cuda(v[k]) for k in ("query","scene","candidates")) for v in views]
    cdf=counts.long().cumsum(0)
    record={"literature":["https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/",
                          "https://arxiv.org/abs/1809.07428"],"initial_checkpoint_sha256":sha(args.fit/"joint.pt"),
            "projection_sha256":sha(args.fit/"projection.npz"), "fit_groups":len(train),"readout_groups":len(check),
            "excluded_evaluation_aliases":recorded["entire_heldout_aliases_excluded"],
            "epochs":2,"batch":256,"lr":.00025,"loss_weights":FEATURE_WEIGHT,"temperature":TEMP,
            "sampled_negatives":"32 uniform + 32 occurrence-weighted donor catalog negatives; exact mixture-density correction in independent sampled partition only",
            "teacher":"Native soft scores over mined pool, weighted .15/.40/1.0 for donor-count strata 0–9/10–99/100+.",
            "readout_keys":["hard_nll","corrected_catalog_nll","true_common_weighted_teacher_kl","common_residual_rms"],
            "training":{}}
    def readout(net):
        total=0.;n=0
        gen=torch.Generator(device="cuda").manual_seed(18223)
        perm=torch.Generator(device="cuda").manual_seed(8283)
        with torch.inference_mode():
            for data in batches:
                for ix in check.split(256):
                    _,v=objective(gallery,net,*(k[ix] for k in data),counts,cdf,"true_teacher",gen,perm)
                    total+=len(ix)*v
                    n+=len(ix)
        return (total/n).cpu().tolist()
    models={"original_joint":start_model(args).eval()}
    record["original_readout"]=readout(models["original_joint"])
    for arm in STUDIES:
        model=start_model(args)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.00025,weight_decay=.025)
        history=[]
        for epoch in range(2):
            begin=monotonic()
            ordergen=torch.Generator(device="cuda").manual_seed(SEED+933+epoch)
            gen=torch.Generator(device="cuda").manual_seed(24331+epoch)
            perm=torch.Generator(device="cuda").manual_seed(7783+epoch)
            order=train[torch.randperm(len(train),device="cuda",generator=ordergen)]
            model.train()
            for ix in order.split(256):
                optimizer.zero_grad(set_to_none=True)
                loss,_=objective(gallery,model,*(k[ix] for k in batches[epoch]),counts,cdf,arm,gen,perm)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step()
            model.eval()
            stats=readout(model)
            if not np.isfinite(stats).all():
                raise ValueError("Nonfinite tower readout")
            history.append({"epoch":epoch+1,"seconds":monotonic()-begin,"readout":stats})
            print(arm,history[-1],flush=True)
        out=args.out/(arm+".pt")
        torch.save({"state":{k:v.cpu() for k,v in model.state_dict().items()},"epoch":2},out)
        models[arm]=model
        record["training"][arm]={"history":history,"sha256":sha(out)}
        save_json(args.out/"training.json",record)
    return models


def normalized(values,lens):
    result=np.zeros_like(values)
    for i,n in enumerate(lens):
        v=values[i,:n]
        lo,mid,hi=np.quantile(v,(.1,.5,.9))
        result[i,:n]=np.clip((v-mid)/max(1e-6,hi-lo),-1.5,1.5)
    return result


@torch.inference_mode()
def signals(f,query,gallery,models):
    values={k:np.empty(f["ids"].shape,np.float32) for k in models}
    for begin in range(0,len(f["rows"]),96):
        s=slice(begin,min(len(f["rows"]),begin+96))
        ids=cuda(f["ids"][s].clip(min=0)).long()
        q=cuda(query[f["rows"][s]])
        scene=cuda(f["scenario"][s])
        item=gallery.feat[ids]
        for k,net in models.items():
            values[k][s]=net.delta(q,scene,item,gallery.proj).cpu().numpy()
    old=values["original_joint"]
    direct={k:normalized(v,f["lengths"]) for k,v in values.items()}
    changes={k:normalized(values[k]-old,f["lengths"]) for k in STUDIES}
    return direct,changes


def per_band(f,ids,counts):
    bands=np.zeros((4,3),np.int64)
    for i,row in enumerate(ids):
        hidden=truth(f,i)
        hits=row[np.isin(row,hidden)]
        available=hidden[(hidden>=0)&(hidden<SIZE)]
        for j,items in enumerate((row,hits,available)):
            bands[:,j]+=np.bincount(np.searchsorted([1,10,100],counts[items],side="right"),minlength=4)
    return bands.tolist()


def run(args):
    start=monotonic()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(18*1024**3/torch.cuda.get_device_properties(0).total_memory)
    gallery=Gallery(SimpleNamespace(root=args.root,out=args.fit))
    with np.load(args.root/"feat/item_stats.npz") as z:
        frequency=z["cnt"][:SIZE]
    models=fit_all(args,gallery,cuda(frequency))
    q=cpu_load(args.root/"nn/out_v2/q_holdout.npy")
    report={"base_weight":ORIGINAL,"selection":[62000,63500],"confirmation":[63500,65000],
            "fixed":[0,10000],"reserve_rows":[65000,70000],"true_model":"true_teacher","incremental_weights":WEIGHTS,
            "origin":"Shared project development and fixed panels have informed earlier architecture decisions; no training donors overlap any saved holdout alias.",
            "training_sha256":sha(args.out/"training.json")}
    for key,name in (("development","development_60000_65000"),("fixed","validation"),("reserve","reserve_65000_70000"),("test","test")):
        if key=="test" and not report["qualified"]:
            continue
        f=read_panel(parent(args,name))
        query=cpu_load(args.root/"nn/out_v2/q_test.npy") if key=="test" else q
        direct,changes=signals(f,query,gallery,models)
        old=direct["original_joint"]
        def rank(arm,w):
            return rerank(f,old+(w/ORIGINAL)*changes[arm],ORIGINAL) if w else rerank(f,old,ORIGINAL)
        raw={k:rerank(f,v,ORIGINAL) for k,v in direct.items()}
        if key=="development":
            masks=((f["rows"]>=62000)&(f["rows"]<63500),f["rows"]>=63500)
            metric=lambda r:[score(f,r,m)["overall"]["score"] for m in masks]
            base=metric(f["final_ids"])
            curve={arm:{w:metric(rank(arm,w)) for w in WEIGHTS} for arm in STUDIES}
            pick=max(WEIGHTS,key=lambda w:(curve["true_teacher"][w][0],-w))
            direct_metrics={k:metric(r) for k,r in raw.items()}
            # Compare prespecified direct replacement with the incremental-strength grid on selection alone.
            direct_wins=direct_metrics["true_teacher"][0]>curve["true_teacher"][pick][0]
            mode="direct" if direct_wins else "increment"
            weight=pick if pick or direct_wins else .0075
            confirm={k:(direct_metrics[k][1] if direct_wins else curve[k][pick][1]) for k in STUDIES}
            confirmed=bool((direct_wins or pick>0) and confirm["true_teacher"]>max(
                base[1],direct_metrics["original_joint"][1],confirm["shuffled_teacher"],confirm["continued_joint"]))
            report.update(development={"native":base,"direct":direct_metrics,"incremental":curve},
                          selected={"mode":mode,"increment_weight":None if direct_wins else pick},
                          matched_diagnostic_weight=weight,confirmed=confirmed)
            print("Locked",report["selected"],"confirmation",confirmed,"values",confirm,flush=True)
            save_json(args.out/"metrics.json",report)
        ranks={arm:raw[arm] if mode=="direct" else rank(arm,weight) for arm in STUDIES}
        ranks.update(native=f["final_ids"],original_joint=raw["original_joint"])
        for x in ranks.values():
            validate_lists(f,x)
        out=args.out/(key+"_ranks.npz")
        np.savez_compressed(out,rows=f["rows"],**ranks)
        if key in ("fixed","reserve"):
            rated={k:score(f,v)["overall"] for k,v in ranks.items()}
            if key=="fixed":
                if abs(rated["native"]["score"]-.2278138917706327)>1e-12 or abs(rated["original_joint"]["score"]-.2279275731935193)>1e-12:
                    raise ValueError("Original checkpoint replay mismatch")
            report[key]={"scores":rated,"direct":{k:score(f,v)["overall"] for k,v in raw.items()},
                         "bands":"0,1-9,10-99,100+ ; emitted/hits/official-hidden", "frequency":{k:per_band(f,v,frequency) for k,v in ranks.items()},
                         "paired_to_native":evaluate(f,ranks["true_teacher"],500,99313),
                         "paired_to_joint":evaluate(dict(f,final_ids=ranks["original_joint"]),ranks["true_teacher"],500,22013),
                         "ranks_sha256":sha(out)}
            print(key,{k:v["score"] for k,v in rated.items()},flush=True)
            if key=="reserve":
                report["qualified"]=bool(confirmed and all(report[p]["scores"]["true_teacher"]["score"]>
                    max(v["score"] for k,v in report[p]["scores"].items() if k!="true_teacher") for p in ("fixed","reserve")))
        elif key=="test":
            report["submission_sha256"]=export(args.root,args.out/"submission.csv",f,ranks["true_teacher"])
        save_json(args.out/"metrics.json",report)
    report["seconds"]=monotonic()-start
    report["gpu_peak_gib"]=torch.cuda.max_memory_reserved()/1024**3
    save_json(args.out/"metrics.json",report)
    print("Complete",report["qualified"],report["seconds"],report["gpu_peak_gib"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--packs",type=Path,default=Path("/dev/shm/dz-fresh-r12-views-retry"))
    p.add_argument("--fit",type=Path,default=Path.home()/"dz/experiment_parallel/research_next/arch_towers/fit")
    p.add_argument("--parent",type=Path,default=Path("/dev/shm/deezer_native_sl001_round13_heads"))
    p.add_argument("--reserve",type=Path,default=Path("/dev/shm/deezer_native_aligned_reserve_r13/reserve_65000_70000.npz"))
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
