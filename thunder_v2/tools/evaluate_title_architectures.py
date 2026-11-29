"""Compare frozen retrained title encoders on the native ensemble's exact rankings."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from bag_wider_interest import select_rows
from directional_sequence_control import export, read_panel, score, validate_lists
from item_effect_rerank import rerank
from paired_playlist_score import evaluate
from train_title_architectures import ARMS, TitleSongModel


METHODS=(*ARMS,"mean_real")
STRENGTHS=(0.,.0125,.04,.12)
SCOPES={"title_only":(0,), "short_seeds":(0,1), "all_titles":(0,1,4,5)}


class Bank:
    def __init__(self,args):
        with np.load(args.models/"inputs.npz") as z:
            self.token=torch.as_tensor(z["tokens"],device="cuda")
            self.train_title=z["train_title"]
            self.test_title=z["test_title"]
            self.vocab=z["vocab"]
        with np.load(args.basis) as z:
            if not np.array_equal(z["track_ids"],self.vocab):
                raise ValueError("Unexpected spectral vocabulary order")
            graph=F.normalize(torch.as_tensor(z["basis"],device="cuda"),dim=-1)
        self.mapping=np.full(len(np.load(args.root/"proc/track_artist.npy",mmap_mode="r")),-1,np.int32)
        self.mapping[self.vocab]=np.arange(len(self.vocab))
        with np.load(args.root/"proc/holdout.npz") as z:
            self.holdout=z["pl"]
        self.encoders={}
        self.items={}
        for arm in ARMS:
            checkpoint=torch.load(args.models/(arm+".pt"),map_location="cpu",weights_only=True)
            if checkpoint["arm"]!=arm:
                raise ValueError("Mislabeled title model")
            model=TitleSongModel(arm,checkpoint["spectral_dim"],len(self.vocab)).cuda().eval()
            model.load_state_dict(checkpoint["state"])
            self.encoders[arm]=model
            pieces=[model.items(ids,graph) for ids in torch.arange(len(self.vocab),device="cuda").split(8192)]
            self.items[arm]=torch.cat(pieces)

    def evidence(self,panel,official=False,probe=False):
        scenario=panel["scenario"]
        rows=panel["rows"]
        names=self.test_title[rows] if official else self.train_title[self.holdout[rows]]
        active=np.flatnonzero(np.isin(scenario,SCOPES["all_titles"]))
        changes={a:np.zeros(panel["ids"].shape,np.float32) for a in ARMS}
        diagnostics={a:{"queries":0,"hidden":0,"hits":0,"macro_recall_sum":0.,
                        "hits_outside_candidate_pool":0} for a in ARMS}
        for begin in range(0,len(active),96):
            picks=active[begin:begin+96]
            token=self.token[torch.as_tensor(names[picks],device="cuda").long()].long()
            exists=token[:,:,0].any(1).cpu().numpy().astype(bool)
            ids=panel["ids"][picks]
            local=self.mapping[ids.clip(min=0)]
            ix=torch.as_tensor(local.clip(min=0),device="cuda").long()
            for name in ARMS:
                q=self.encoders[name].text(token)
                item=self.items[name]
                scores=(item[ix]*q[:,None,:]).sum(2).cpu().numpy()
                for j,row in enumerate(picks):
                    valid=(ids[j]>=0)&(local[j]>=0)
                    if not exists[j] or valid.sum()<5:
                        continue
                    v=scores[j,valid]
                    low,mid,high=np.quantile(v,[.1,.5,.9])
                    changes[name][row,valid]=np.clip((v-mid)/max(high-low,1e-5),-1.5,1.5)
                if probe and begin<1024:
                    count=min(1024-begin,len(picks))
                    full=q[:count]@item.T
                    for j,row in enumerate(picks[:count]):
                        sp=panel["seed_ptr"][row:row+2]
                        seed=self.mapping[panel["seed_idx"][sp[0]:sp[1]]]
                        full[j,torch.as_tensor(seed[seed>=0],device="cuda").long()]=-torch.inf
                    tops=self.vocab[full.topk(50,dim=1).indices.cpu().numpy()]
                    d=diagnostics[name]
                    for j,row in enumerate(picks[:count]):
                        if not exists[j]:
                            continue
                        lo,hi=panel["hid_ptr"][row:row+2]
                        truth=np.unique(panel["hid_idx"][lo:hi])
                        hits=np.isin(tops[j],truth)
                        pool=ids[j]
                        if panel["near_weights"][row]:
                            pool=np.r_[pool,panel["near_ids"][row]]
                        d["queries"]+=1
                        d["hidden"]+=len(truth)
                        d["hits"]+=int(hits.sum())
                        d["macro_recall_sum"]+=float(hits.mean()*50/len(truth))
                        d["hits_outside_candidate_pool"]+=int((hits&~np.isin(tops[j],pool)).sum())
        changes["mean_real"]=np.mean([changes[a] for a in ARMS if a!="permuted_titles"],axis=0)
        for d in diagnostics.values():
            d["macro_recall_at_50"]=d.pop("macro_recall_sum")/max(d["queries"],1)
        return changes,diagnostics


def rankings(panel, all_changes, arm, scope, strength):
    changes=all_changes[arm]*np.isin(panel["scenario"],SCOPES[scope])[:,None]
    return rerank(panel,changes,strength)


@torch.inference_mode()
def run(args):
    args.output.mkdir(parents=True,exist_ok=False)
    bank=Bank(args)
    dev=select_rows(read_panel(args.panels/"development_60000_65000.npz"),62000,65000)
    changes,_=bank.evidence(dev)
    first=dev["rows"]<63500
    def halves(top):
        return [score(dev,top,side)["overall"]["score"] for side in (first,~first)]
    base_dev=halves(dev["final_ids"])
    grid={}
    options=[("parent","all_titles",0.)]
    grid[options[0]]=base_dev
    for arm in METHODS:
        for scope in SCOPES:
            for w in STRENGTHS[1:]:
                key=(arm,scope,w)
                grid[key]=halves(rankings(dev,changes,*key))
                options.append(key)
    chosen=max(options,key=lambda k:(grid[k][0],-k[2]))
    confirmed=chosen[0] not in ("parent","permuted_titles") and grid[chosen][1]>base_dev[1]
    report={"development":{str(k):v for k,v in grid.items()},"selected":chosen,"confirmed":confirmed}
    print("development",chosen,grid[chosen],base_dev,flush=True)
    fixed=read_panel(args.panels/"validation.npz")
    checks=[fixed["final_ids"]]
    base=score(fixed,checks[0])["overall"]
    if abs(base["score"]-.2278138917706327)>1e-12:
        raise ValueError("Native parent mismatch")
    delta,report["standalone_title_probe"]=bank.evidence(fixed,probe=True)
    mode,w=(chosen[1],chosen[2]) if chosen[2] else ("all_titles",.04)
    names=["parent",*METHODS]
    for arm in METHODS:
        top=rankings(fixed,delta,arm,mode,w)
        validate_lists(fixed,top)
        checks.append(top)
    report["fixed"]={n:score(fixed,top)["overall"] for n,top in zip(names,checks,strict=True)}
    report["diagnostic"]=[mode,w]
    ids=checks[names.index(chosen[0])]
    report["paired"]=evaluate(fixed,ids,600,2937)
    report["promoted"]=confirmed and report["fixed"][chosen[0]]["score"]>base["score"]
    np.savez_compressed(args.output/"fixed.npz",rows=fixed["rows"],parent=checks[0],top50=ids)
    if chosen[2] and chosen[0]!="permuted_titles":
        reserve=read_panel(args.reserve)
        rd,_=bank.evidence(reserve)
        rt=rankings(reserve,rd,*chosen)
        validate_lists(reserve,rt)
        report["reserve"]=evaluate(reserve,rt,400,7307)
    if report["promoted"]:
        test=read_panel(args.panels/"test.npz")
        td,_=bank.evidence(test,official=True)
        test_top=rankings(test,td,*chosen)
        validate_lists(test,test_top)
        if np.any(test_top>=8_249_131):
            raise ValueError("Test candidate ineligible")
        report["csv_sha256"]=export(args.root,args.output/"submission.csv",test,test_top)
    (args.output/"metrics.json").write_text(json.dumps(report,indent=2))
    print("fixed",report["fixed"],"promoted",report["promoted"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    for field in ("models","basis","panels","reserve","output"):
        p.add_argument("--"+field,type=Path,required=True)
    run(p.parse_args())
