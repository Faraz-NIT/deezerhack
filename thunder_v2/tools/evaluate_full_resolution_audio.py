"""Prepare compact EC2 audio scope and compare genuine cold-track candidates."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import xgboost as xgb

from evaluate_privileged_rank_distillation import DEV, RESERVE, VAL, paired_bootstrap, panel_at, score_rows, validated_parent
from full_resolution_audio_map import SOURCES, VIEWS, catalog_hash, unit
from near_duplicate_retrieval import rank_candidates
from replay_v3t3 import read_song_ids, valid_id, write_csv
from tail_ceiling import load, summarize


PANELS = {"development": (DEV, "development_60000_65000"), "validation": (VAL, "validation"),
          "reserve": (RESERVE, "reserve_65000_70000"), "test": (np.arange(7000), "test")}
ARMS = ("native_pca", *VIEWS)
COLD_WIDTH = 32
FIT_END, SELECT_END = 2000, 3500
STRENGTHS = (0., .05, .12, .20, .35, .55, .75)


def scope_panel(args, key):
    rows, name = PANELS[key]
    return panel_at(args.reference / f"{name}.npz", rows)


def outside_tracks(sources, excluded, cold, budget):
    members = [pool[np.flatnonzero((pool >= 0) & (pool < len(cold)))] for pool in sources]
    members = [pool[cold[pool]] for pool in members]
    if not any(len(pool) for pool in members):
        return []
    lane = np.full((max(map(len, members)), len(members)), -1, dtype=np.int32)
    for column, pool in enumerate(members):
        lane[:len(pool), column] = pool
    seen = set(map(int, excluded))
    selected = []
    for position in lane.ravel():
        track = int(position)
        if track >= 0 and track not in seen:
            seen.add(track)
            selected.append(track)
            if len(selected) == budget:
                break
    return selected


def make_scope(args):
    size = pq.ParquetFile(args.root / "proc/track_text.parquet").metadata.num_rows
    has = load(args.root, "proc/audio_has.npy")[:size]
    cold = has & (load(args.root, "proc/collab_scale.npy")[:size] <= 0)
    args.scope.mkdir(parents=True, exist_ok=False)
    wanted = np.zeros(size, dtype=bool)
    record = {}
    for key in PANELS:
        panel = scope_panel(args, key)
        side = "test" if key == "test" else "holdout"
        source = [load(args.root, path) for path in (f"nn/out_v2/{side}_ix.npy", f"nn/out_mm/{side}_ix.npy",
                                                    f"nn/out_mm/tail_{side}_ix.npy", f"feat/v3_{side}_cand.npy")]
        choices = np.full((len(panel["rows"]), COLD_WIDTH), -1, dtype=np.int32)
        for i, row in enumerate(panel["rows"]):
            lo, hi = panel["seed_ptr"][i:i+2]
            seed = panel["seed_idx"][lo:hi]
            if not len(seed):
                continue
            original = np.r_[panel["ids"][i], panel["near_ids"][i], seed]
            selected = outside_tracks([table[row] for table in source], original, cold, COLD_WIDTH)
            choices[i, :len(selected)] = selected
        for values in (panel["ids"], panel["near_ids"], panel["seed_idx"], choices):
            supported = values[(values >= 0) & (values < size)]
            wanted[supported] = True
        record[key] = {"rows": len(panel["rows"]), "genuine_cold_outside_seats": int((choices >= 0).sum()),
                       "queries_with_cold_outsiders": int((choices >= 0).any(1).sum())}
        np.savez_compressed(args.scope / f"{key}.npz", rows=panel["rows"], outside=choices)
    digest = catalog_hash(args.root / "proc/track_ids.parquet", size)
    ids = np.flatnonzero(wanted).astype(np.int32)
    growth = None
    if args.prior_scope:
        with np.load(args.prior_scope, allow_pickle=False) as old:
            if old["catalog_hash"].item() != digest or int(old["cap"]) != size:
                raise ValueError("The older compact scope uses a different official track order.")
            growth = {"old_size": len(old["ids"]), "added_vs_old": int(np.count_nonzero(~np.isin(ids, old["ids"]))) }
    np.savez_compressed(args.scope / "scope.npz", ids=ids, cap=size, catalog_hash=digest)
    summary = {"compact_ids": len(ids), "audio_present": int(has[ids].sum()), "missing_collab_and_audio": int(cold[ids].sum()),
               "catalog_hash": digest, "catalog_size": size, "panels": record, "scope_change": growth}
    (args.scope / "scope.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


class Features:
    def __init__(self, args):
        self.args = args
        with np.load(args.scope / "scope.npz", allow_pickle=False) as scope:
            self.allowed = scope["ids"]
            self.digest = scope["catalog_hash"].item()
            self.cap = int(scope["cap"])
        with np.load(args.compact, allow_pickle=False) as bundle:
            if int(bundle["cap"]) != self.cap or bundle["catalog_hash"].item() != self.digest:
                raise ValueError("EC2 compact vectors and Thunder shortlist catalog differ.")
            projected = bundle["ids"]
            basis, mean = bundle["collab_basis"], bundle["collab_mean"]
            self.projection = {name: bundle[name] for name in VIEWS}
        if np.any(np.diff(projected) <= 0) or not np.isin(projected, self.allowed).all():
            raise ValueError("EC2 export contains extra, unsorted, or duplicate audio track IDs.")
        self.slot = np.full(self.cap, -1, dtype=np.int32)
        self.slot[projected] = np.arange(len(projected), dtype=np.int32)
        self.common = np.full(self.cap, -1, dtype=np.int32)
        self.common[self.allowed] = np.arange(len(self.allowed), dtype=np.int32)
        self.has = load(args.root, "proc/audio_has.npy")
        self.cscale = load(args.root, "proc/collab_scale.npy")
        cold = self.has[self.allowed] & (self.cscale[self.allowed] <= 0)
        if not np.array_equal(projected, self.allowed[cold]):
            raise ValueError("The projected export must cover every requested audio-present, collaborative-missing ID.")
        self.pca = load(args.root, "proc/audio_pca128.npy")
        self.artist, self.album = (load(args.root, f"proc/track_{k}.npy") for k in ("artist", "album"))
        with load(args.root, "feat/item_stats.npz") as archive:
            self.count = archive["cnt"]
        raw_collab = load(args.root, "proc/collab_i8.npy")
        self.actual = np.zeros((len(self.allowed), basis.shape[1]), dtype=np.int8)
        for lo in range(0, len(self.allowed), 8192):
            window = slice(lo,lo+8192)
            ids = self.allowed[window]
            y = unit(raw_collab[ids].astype(np.float32))
            q = np.rint(127 * unit((y-mean)@basis)).astype(np.int8)
            q[self.cscale[ids] <= 0] = 0
            self.actual[window] = q

    @staticmethod
    def similarity(x, y):
        if not len(y):
            return np.full(len(x), np.nan, dtype=np.float32)
        values = unit(x) @ unit(y).T
        return .65*values.mean(1) + .35*values.max(1)

    def query_row(self, panel, row, outside):
        n = panel["lengths"][row]
        original = panel["ids"][row,:n]
        score = panel["scores"][row,:n]
        outside = outside[outside>=0]
        ids = np.r_[original,outside]
        lo, hi = panel["seed_ptr"][row:row+2]
        seen = panel["seed_idx"][lo:hi]
        seen = seen[seen < self.cap]
        if (np.any((ids<0)|(ids>=self.cap)) or len(np.unique(ids))!=len(ids) or np.isin(ids,seen).any()
                or np.any(self.common[ids]<0) or np.any(self.common[seen]<0)):
            raise ValueError("A shortlist or seed lies outside the verified compact catalog scope.")
        warm = self.cscale[ids]>0
        cold = self.has[ids]&~warm
        if np.any(~cold[n:]) or np.isin(outside,panel["near_ids"][row]).any():
            raise ValueError("A candidate outside the existing slate is not genuinely collaborative-missing.")
        app = self.has[ids]
        aseeds, cseeds = seen[self.has[seen]], seen[self.cscale[seen]>0]
        audio = self.similarity(self.pca[ids],self.pca[aseeds])
        audio[~app] = np.nan
        latent_ref = self.actual[self.common[cseeds]]
        observed = self.similarity(self.actual[self.common[ids]],latent_ref)
        observed[~warm] = np.nan
        feature = np.empty((len(ids),16),dtype=np.float32)
        prior = np.full(len(ids),score[min(n-1,69)],dtype=np.float64)
        prior[:n]=score
        spread = max(score[0]-score[49],1e-4)
        feature[:,0]=(prior-score[49])/spread
        feature[:,1]=np.r_[np.log1p(np.arange(n)),np.full(len(outside),np.nan)]
        feature[:,2]=np.log1p(self.count[ids])
        feature[:,3]=app
        feature[:,4]=warm
        feature[:,5]=audio
        feature[:,6]=observed
        feature[:,7]=np.arange(len(ids))>=n
        feature[:,8]=panel["scenario"][row]
        feature[:,9]=np.isin(ids,panel["final_ids"][row])
        feature[:,10]=panel["near_weights"][row]
        for k, matrix in ((11,self.artist),(12,self.album)):
            seed_names=matrix[seen]
            feature[:,k]=np.isin(matrix[ids],seed_names[seed_names>=0])
        feature[:,13]=len(aseeds)
        feature[:,14]=len(cseeds)
        feature[:,15]=np.nan
        signals={"native_pca":np.where(warm,observed,audio)}
        for name in VIEWS:
            value=signals["native_pca"].copy()
            if len(cseeds) and cold.any():
                value[cold]=self.similarity(self.projection[name][self.slot[ids[cold]]],latent_ref)
            signals[name]=value
        return ids,prior,spread,feature,signals,bool(len(aseeds) or len(cseeds))

    def panel(self, name):
        panel = scope_panel(self.args, name)
        if any(np.any(panel[k]>=self.cap) for k in ("ids","near_ids","final_ids")):
            raise ValueError("Parent contains a recommendation outside official track metadata.")
        with np.load(self.args.scope / f"{name}.npz",allow_pickle=False) as sample:
            rows,outside=sample["rows"],sample["outside"]
        if not np.array_equal(rows,panel["rows"]):
            raise ValueError("EC2 audio compact scope is aligned to another benchmark panel.")
        prepared = [self.query_row(panel,i,outside[i]) for i in range(len(rows))]
        return panel,outside,prepared


def view(slate,arm):
    matrix=slate[3].copy()
    matrix[:,15]=slate[4][arm]
    return matrix


def calibration(args,panel,prepared):
    x,y,g=[],[],[]
    for i in range(FIT_END):
        slate=prepared[i]
        if not slate[-1]:
            continue
        a,b=panel["hid_ptr"][i:i+2]
        relevant=np.isin(slate[0],panel["hid_idx"][a:b])
        for arm in ARMS:
            x.append(view(slate,arm))
            y.append(relevant)
            g.append(len(relevant))
    matrix=xgb.QuantileDMatrix(np.concatenate(x),label=np.concatenate(y),group=np.array(g),max_bin=64,nthread=args.threads)
    settings={"objective":"rank:ndcg","tree_method":"hist","max_bin":64,"eta":.08,"max_depth":4,
              "min_child_weight":70,"reg_lambda":8,"nthread":args.threads,"lambdarank_pair_method":"topk","lambdarank_num_pair_per_sample":25}
    result=xgb.train(settings,matrix,num_boost_round=40)
    result.save_model(args.output/"cold_calibration.ubj")
    return result


def merge(panel,prepared,arm,booster,weights,start=0):
    output=np.repeat(panel["final_ids"][None],len(weights),axis=0)
    for lo in range(start,len(prepared),256):
        rows=list(range(lo,min(lo+256,len(prepared))))
        prediction=booster.inplace_predict(np.concatenate([view(prepared[i],arm) for i in rows]))
        cursor=0
        for i in rows:
            ids,prior,scale,_,_,active=prepared[i]
            score=prediction[cursor:cursor+len(ids)]
            cursor+=len(ids)
            if not active:
                continue
            spread=max(np.diff(np.percentile(score,[10,90]))[0],.10)
            correction=((score-np.median(score[:50]))/spread).clip(-2.5,2.5)
            for j,weight in enumerate(weights):
                if not weight:
                    continue
                adjusted=prior+weight*scale*correction
                order=np.argsort(-adjusted,kind="stable")
                track,value=ids[order],adjusted[order]
                sparse=panel["near_weights"][i]
                if sparse:
                    present=panel["near_ids"][i]>=0
                    track=rank_candidates(track,value,panel["near_ids"][i,present],panel["near_scores"][i,present],[sparse])[0]
                output[j,i]=track[:50]
    return output


def cold_report(data,panel,outside,prepared,orders):
    columns=("eligible_hidden","eligible_no_train_support","cold_pool_hits","matched_top10","admissions","admitted_hits","admitted_zero_support_hits")
    report={name:np.zeros((6,len(columns)),dtype=np.int64) for name in ARMS}
    for i,raw in enumerate(outside):
        cold=raw[raw>=0]
        lo,hi=panel["hid_ptr"][i:i+2]
        target=np.unique(panel["hid_idx"][lo:hi])
        eligible=target[data.has[target]&(data.cscale[target]<=0)&(target<data.cap)]
        slate=prepared[i]
        for arm in ARMS:
            values=slate[4][arm][-len(cold):] if len(cold) else np.empty(0,dtype=np.float32)
            score_order=np.argsort(-np.where(np.isfinite(values),values,-np.inf),kind="stable")
            scored=cold[score_order[np.isfinite(values[score_order])]][:10]
            new=orders[arm][i,np.isin(orders[arm][i],cold)]
            hits=new[np.isin(new,eligible)]
            report[arm][panel["scenario"][i]] += [len(eligible),np.count_nonzero(data.count[eligible]==0),
                                                   np.isin(cold,eligible).sum(),np.isin(scored,eligible).sum(),len(new),len(hits),
                                                   np.count_nonzero(data.count[hits]==0)]
    return {"columns":columns,"by_scenario":{k:v.tolist() for k,v in report.items()},"totals":{k:v.sum(0).tolist() for k,v in report.items()}}


def compare(args,data):
    start=monotonic()
    args.output.mkdir(parents=True,exist_ok=False)
    dev,_,packed=data.panel("development")
    _,zero=validated_parent(dev)
    model=calibration(args,dev,packed)
    split=(slice(FIT_END,SELECT_END),slice(SELECT_END,None))

    def hold(value):
        return [summarize(value[p],dev["scenario"][p])["overall"] for p in split]

    base=hold(zero)
    check={}
    for arm in ARMS:
        values=merge(dev,packed,arm,model,STRENGTHS,start=FIT_END)
        check[arm]={s:hold(score_rows(dev,t)) for s,t in zip(STRENGTHS,values,strict=True)}
    arm,weight=max(((a,s) for a in ARMS for s in STRENGTHS),key=lambda t:(check[t[0]][t[1]][0]["score"],-t[1]))
    confirmed=bool(weight and check[arm][weight][1]["score"]>base[1]["score"])
    level=weight or .35
    print(f"Frozen choice {arm}/{weight}, confirmation {confirmed}, matched fixed strength {level}",flush=True)
    val,cold,batch=data.panel("validation")
    incumbent,expected=validated_parent(val)
    final={"parent":incumbent}
    raw={"parent":expected}
    for name in ARMS:
        picks=merge(val,batch,name,model,(level,))[0]
        final[name],raw[name]=picks,score_rows(val,picks)
    result={k:summarize(v,val["scenario"]) for k,v in raw.items()}
    if abs(result["parent"]["overall"]["score"]-args.expected)>1e-12:
        raise ValueError("Metadata-clean parent score failed exact replay.")
    promoted=bool(confirmed and result[arm]["overall"]["score"]>args.expected)
    detail={"papers":SOURCES,"parent":args.expected,"metadata_count":data.cap,"catalog_hash":data.digest,"selected":[arm,weight],
            "confirmed":confirmed,"promoted":promoted,"matched_strength":level,"development":check,"validation":result,
            "cold":cold_report(data,val,cold,batch,final),"fit_rows":[60000,62000],"selection_rows":[62000,63500],
            "confirmation_rows":[63500,65000],"fixed_rows":[0,10000],"reserve_rows_diagnostic_only":[65000,70000],
            "bootstrap_95_ci":paired_bootstrap(raw,val["scenario"],tuple((x,"parent") for x in ARMS)+(("raw","pca"),("raw","shuffled"),("raw","native_pca"))),
            "seconds":monotonic()-start}
    reserve,_,batch=data.panel("reserve")
    _,base=validated_parent(reserve)
    detail["reserve"]={"parent":summarize(base,reserve["scenario"])}
    for name in ARMS:
        picks=merge(reserve,batch,name,model,(level,))[0]
        detail["reserve"][name]=summarize(score_rows(reserve,picks),reserve["scenario"])
    np.savez_compressed(args.output/"validation_top50.npz",rows=val["rows"],selected=final[arm if promoted else "parent"],**final)
    (args.output/"metrics.json").write_text(json.dumps(detail,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v["overall"] for k,v in result.items()}),flush=True)


def export(args,data):
    path=args.output/"metrics.json"
    metrics=json.loads(path.read_text(encoding="utf-8"))
    if not metrics["promoted"] or metrics["catalog_hash"]!=data.digest:
        raise ValueError("Official export requires a confirmed metadata-clean improvement.")
    panel,_,packed=data.panel("test")
    validated_parent(panel)
    arm,weight=metrics["selected"]
    model=xgb.Booster(model_file=str(args.output/"cold_calibration.ubj"),params={"nthread":args.threads})
    picks=merge(panel,packed,arm,model,(weight,))[0]
    score_rows(panel,picks)
    ids,index=np.unique(picks,return_inverse=True)
    if ids.min()<0 or ids.max()>=data.cap:
        raise ValueError("An exported track ID is outside metadata.")
    songs=read_song_ids(pq.ParquetFile(args.root/"proc/track_ids.parquet"),ids)
    playlist=panel["playlist_ids"].tolist()
    if len(set(playlist))!=7000 or not all(map(valid_id,songs)) or not all(map(valid_id,playlist)):
        raise ValueError("Official roster or song identifiers do not match.")
    metrics["submission_sha256"]=write_csv(args.submission,playlist,songs,index.reshape(7000,50),())
    path.write_text(json.dumps(metrics,indent=2)+"\n",encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--scope",type=Path,required=True)
    p.add_argument("--prior-scope",type=Path)
    p.add_argument("--compact",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--expected",type=float)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--assemble-scope",action="store_true")
    mode.add_argument("--submission",type=Path)
    args=p.parse_args()
    if args.assemble_scope:
        make_scope(args)
        return
    if any(value is None for value in (args.compact,args.output,args.expected)):
        p.error("Supply the compact EC2 vectors, result destination, and exact expected parent score.")
    data=Features(args)
    if args.submission:
        export(args,data)
    else:
        compare(args,data)


if __name__=="__main__":
    main()
