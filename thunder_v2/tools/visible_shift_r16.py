"""Measure visible official/fixed shift and reweight frozen R16 validation outcomes."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from threadpoolctl import threadpool_limits

from compare_masked_inputs import FIELDS, SCENARIOS, values
from tail_ceiling import DISCOUNT, IDEAL, WEIGHTS, score


LIMIT = 8_249_131
SEEDS = np.array((0, 1, 5, 10, 10, 25))
TITLED = np.array((True, True, False, False, True, True))
SEED = 836524
FOLDS = 5
CLIPS = ((.25, 4.), (.5, 2.), (.1, 10.))
PROFILE_FIELDS = ("title_exists", "title_ascii_fraction", "title_digit_fraction", "title_symbol_fraction",
                  "seed_train_zero_fraction", "seed_metadata_fraction", "seed_log_poprank_mean",
                  "seed_log_poprank_min", "seed_log_poprank_max")
CONF_FIELDS = tuple(f"{name}_{field}" for name in ("native", "multimodal") for field in (
    "max_logit", "top10_logit", "top50_logit", "top100_logit", "gap1_10", "gap10_50", "gap50_100",
    "best50_log_train_count", "best50_artist_diversity", "query_vector_norm")) + ("top50_tower_overlap",)
NAMES = (*FIELDS, *PROFILE_FIELDS, *CONF_FIELDS)
FULL = slice(None)
SOURCES = {"visible_input_only":slice(0,len(FIELDS)+len(PROFILE_FIELDS)),
           "retrieval_confidence_only":slice(len(FIELDS)+len(PROFILE_FIELDS),None), "all_visible":FULL}


def sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def read_npz(path, names):
    with np.load(path, allow_pickle=False) as file:
        return {name:file[name] for name in names}


def mmap(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def lookups(root):
    proc = root / "proc"
    pop = read_npz(root / "feat/item_stats.npz", ("cnt",))["cnt"]
    return (pop, mmap(proc / "track_artist.npy"), mmap(proc / "track_album.npy"), mmap(proc / "collab_i8.npy"),
            mmap(proc / "collab_scale.npy")>0, mmap(proc / "audio_has.npy"), mmap(proc / "track_poprank.npy"))


def feature_matrices(root, panel, rows, titles, frequency, tables, side):
    track_count, artist, *_, poprank = tables
    content = values(root, panel, rows, titles, frequency, tables[:-1])
    extra = np.full((len(rows),len(PROFILE_FIELDS)+len(CONF_FIELDS)), np.nan, dtype=np.float64)
    stores = [tuple(mmap(root / "nn" / name / f"{side}_{k}.npy") for k in ("ix", "sc")) +
              (mmap(root / "nn" / name / f"q_{side}.npy"),) for name in ("out_v2", "out_mm")]
    for i, row in enumerate(rows):
        scene = int(panel["scenario"][row])
        p, q = panel["seed_ptr"][row:row+2]
        seeds = panel["seed_idx"][p:q]
        if len(seeds) != SEEDS[scene]:
            raise ValueError("The saved visible counts do not satisfy original scenario definitions.")
        if TITLED[scene]:
            text = titles[row] or ""
            length = max(1, len(text))
            extra[i,:4] = (bool(text),sum(c.isascii() for c in text)/length,sum(c.isdecimal() for c in text)/length,
                           sum(not c.isalnum() and not c.isspace() for c in text)/length)
        if len(seeds):
            logs = np.log1p(np.maximum(poprank[seeds].astype(np.float64),0))
            extra[i,4:9] = ((track_count[seeds] == 0).mean(),(seeds < LIMIT).mean(),logs.mean(),logs.min(),logs.max())
        preferred = []
        for a,(ranked,scored,embed) in enumerate(stores):
            songs, strength = ranked[row], scored[row]
            keep = (songs>=0) & (songs<LIMIT) & ~np.isin(songs,seeds) & np.isfinite(strength)
            songs, strength = songs[keep], strength[keep]
            if len(songs)<100 or np.any(np.diff(strength[:100])>1e-5):
                raise ValueError("Frozen tower confidence needs a complete descending shared top 100.")
            s1,s10,s50,s100 = strength[[0,9,49,99]]
            preferred.append(songs[:50])
            offset = len(PROFILE_FIELDS)+10*a
            seen_artists = artist[songs[:50]]
            extra[i,offset:offset+10] = (s1,s10,s50,s100,s1-s10,s10-s50,s50-s100,
                                         np.log1p(track_count[songs[:50]]).mean(),
                                         len(np.unique(seen_artists[seen_artists>=0]))/50,
                                         np.linalg.norm(embed[row].astype(np.float32)))
        extra[i,-1] = np.intersect1d(*preferred).size/50
    return np.column_stack((content,extra))


def balance(y):
    return (len(y)/(2*np.bincount(y)))[y]


def logit(p):
    p=np.clip(p,1e-4,1-1e-4)
    return np.log(p/(1-p)).reshape(-1,1)


def cohort_weights(labels, scenes):
    counts = np.zeros((2,6),dtype=np.float64)
    np.add.at(counts,(labels,scenes),1.)
    return 1./counts[labels,scenes]


def crossfit(fixed, official, reserve, fixed_sc, official_sc, reserve_sc, fields):
    x = np.concatenate((fixed,official))[:,fields]
    y = np.r_[np.zeros(len(fixed),dtype=np.int32),np.ones(len(official),dtype=np.int32)]
    scene = np.r_[fixed_sc,official_sc]
    out = np.full(len(x), np.nan)
    reserve_estimated = np.full((FOLDS,len(reserve)), np.nan)
    record = {}
    for s,name in enumerate(SCENARIOS):
        here = np.flatnonzero(scene == s)
        outbox = np.flatnonzero(reserve_sc == s)
        store = x[here]
        target = y[here]
        cols = np.isfinite(store[target==0]).any(0) & np.isfinite(store[target==1]).any(0)
        store = store[:,cols]
        external = reserve[outbox][:,fields][:,cols]
        aucs = []
        outer = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED+s)
        for i,(tr,va) in enumerate(outer.split(store,target)):
            est, calib = next(StratifiedShuffleSplit(n_splits=1,test_size=.22,random_state=SEED+13*s+i).split(store[tr],target[tr]))
            a,b = tr[est], tr[calib]
            clf = HistGradientBoostingClassifier(max_iter=70,learning_rate=.06,max_leaf_nodes=7,max_depth=3,min_samples_leaf=32,
                                                 l2_regularization=5.,early_stopping=False,random_state=SEED)
            clf.fit(store[a],target[a],sample_weight=balance(target[a]))
            map_score = LogisticRegression(C=1.,random_state=SEED).fit(logit(clf.predict_proba(store[b])[:,1]),target[b],sample_weight=balance(target[b]))
            actual = map_score.predict_proba(logit(clf.predict_proba(store[va])[:,1]))[:,1]
            out[here[va]]=actual
            aucs.append(float(roc_auc_score(target[va],actual)))
            reserve_estimated[i,outbox]=map_score.predict_proba(logit(clf.predict_proba(external)[:,1]))[:,1]
        record[name] = {"fixed":int((target==0).sum()),"official":int((target==1).sum()),
                        "auc":float(roc_auc_score(target,out[here])),"fold_aucs":aucs,
                        "balanced_brier":float(brier_score_loss(target,out[here],sample_weight=balance(target))),
                        "features":np.asarray(NAMES)[fields][cols].tolist()}
    if not np.isfinite(out).all() or not np.isfinite(reserve_estimated).all():
        raise ValueError("One or more domain predictions were never assigned on disjoint folds.")
    base = cohort_weights(y,scene)
    record["pooled"] = {"equal_scenario_domain_auc":float(roc_auc_score(y,out,sample_weight=base)),
                        "official_scenario_mix_auc":float(roc_auc_score(y,out,sample_weight=base*WEIGHTS[scene])),
                        "equal_scenario_mean_within_scenario_auc":float(np.mean([record[k]["auc"] for k in SCENARIOS])),
                        "official_mix_mean_within_scenario_auc":float(WEIGHTS@np.array([record[k]["auc"] for k in SCENARIOS]))}
    return out[:len(fixed)],reserve_estimated.mean(0),record


def drift(fixed, official, fixed_sc, official_sc):
    output = {}
    for i, name in enumerate(SCENARIOS):
        a,b = fixed[fixed_sc==i],official[official_sc==i]
        score = []
        for j,key in enumerate(NAMES):
            p,q = a[np.isfinite(a[:,j]),j],b[np.isfinite(b[:,j]),j]
            if not len(p) or not len(q):
                continue
            spread = np.sqrt((p.var()+q.var())/2)
            if spread>1e-10:
                score.append({"field":key,"fixed_mean":float(p.mean()),"official_mean":float(q.mean()),
                              "standardized_difference":float((q.mean()-p.mean())/spread)})
        output[name]=sorted(score,key=lambda row:abs(row["standardized_difference"]),reverse=True)[:10]
    return output


def split_check(root, hold, test_scenes, hold_titles, test_titles):
    ptr = mmap(root / "proc/train_indptr.npy")
    lengths=np.diff(ptr)
    r=np.random.default_rng(20261128)
    aliases=r.choice(np.flatnonzero(lengths>=6),110000,replace=False)
    requested=r.choice(6,110000,p=WEIGHTS)
    ordered=np.array_equal(aliases,hold["pl"])
    fallback=lengths[aliases]<=SEEDS[requested]
    expected=np.where(fallback,np.where(lengths[aliases]>10,4,np.where(lengths[aliases]>5,2,1)),requested)

    def scopes(scene,titles):
        return {key:{"n":int(np.count_nonzero(scene==i)),"missing_or_blank_expected_titles":int(sum(not titles[j] for j in np.flatnonzero(scene==i)))
                    if TITLED[i] else None} for i,key in enumerate(SCENARIOS)}

    return {"source":"thunder_v2/dz/code/split.py and proc caches", "full_holdout_aliases":len(hold["pl"]),
            "alias_roster_reproduces_source_rng":bool(ordered),"scenario_fallback_reproduces_saved_scenarios":bool(ordered and np.array_equal(expected,hold["scenario"])),
            "fixed_fallback_count":int(fallback[:10000].sum()) if ordered else None,
            "all_fallback_count":int(fallback.sum()) if ordered else None,
            "minimum_raw_train_length_for_local_sampling":6,"fixed_raw_playlist_lengths_p10_p50_p90":np.quantile(lengths[hold["pl"][:10000]],(.1,.5,.9)).tolist(),
            "fixed":scopes(hold["scenario"][:10000],hold_titles[:10000]),"official":scopes(test_scenes,test_titles),
            "official_has_exact_scenario_roster":bool(np.array_equal(np.bincount(test_scenes,minlength=6),np.rint(WEIGHTS*7000).astype(int))),
            "interpretation":"Local masks select raw training playlists of length at least six and substitute a shorter scenario if needed. Official has fixed scenario quotas; its original complete lengths are unavailable."}


def local_outcomes(holdout_path, rows, panel, rank_path):
    archived=read_npz(rank_path,("rows","late"))
    if not np.array_equal(rows,archived["rows"]):
        raise ValueError("Frozen R16 ranks and the labeled local query rows disagree in order.")
    h=read_npz(holdout_path,("hid_ptr","hid_idx"))
    sizes=np.zeros(len(rows),dtype=np.int32)
    obs=np.empty((len(rows),2),dtype=np.float64)
    for i,row in enumerate(rows):
        x,y=h["hid_ptr"][row:row+2]
        truth=np.unique(h["hid_idx"][x:y])
        ranks=archived["late"][i]
        a,b=panel["seed_ptr"][row:row+2]
        if len(np.unique(ranks))!=50 or ranks.min()<0 or ranks.max()>=LIMIT or not len(truth) or np.isin(ranks,panel["seed_idx"][a:b]).any():
            raise ValueError("R16 rank audit encountered invalid seeds, metadata eligibility, or labels.")
        actual=np.isin(ranks,truth)
        sizes[i]=len(truth)
        obs[i] = (actual@DISCOUNT/IDEAL[min(50,len(truth))],actual.mean()*50/len(truth))
    return obs,sizes


def ess(w):
    return float(w.sum()**2/(w@w))


def reweight(values, sizes, scenes, probability, rank_hash):
    logratio=logit(probability).ravel()
    raw=np.exp(logratio)
    uniform=np.ones(len(raw))
    scenarios={name: scenes==i for i,name in enumerate(SCENARIOS)}

    def measure(weights):
        per_scene={name:score(np.average(values[here],axis=0,weights=weights[here])) for name,here in scenarios.items()}
        result=score(WEIGHTS@np.asarray([(per_scene[name]["ndcg"],per_scene[name]["recall"]) for name in SCENARIOS]))
        mixed=np.empty(len(weights))
        for i,here in enumerate(scenarios.values()):
            mixed[here]=WEIGHTS[i]*weights[here]/weights[here].sum()
        bands={label:{"rows":int(group.sum()),"official_mix_reweighted_share":float(mixed[group].sum()),
                      **score(np.average(values[group],axis=0,weights=mixed[group]))}
               for label,group in (("short_hidden_at_most_10",sizes<=10),("hidden_over_50",sizes>50),("hidden_over_100",sizes>100)) if group.any()}
        return {"overall":result,"scenarios":per_scene,"hidden_length_bands_local_truth_only":bands,"mix_weight_ess":ess(mixed)}

    base=measure(uniform)
    variants={}
    for lo,hi in CLIPS:
        clipped=raw.clip(lo,hi)
        weights=clipped.copy()
        for here in scenarios.values():
            weights[here]/=weights[here].mean()
        result=measure(weights)
        result["delta_vs_uniform"]={k:result["overall"][k]-base["overall"][k] for k in result["overall"]}
        result["weight_diagnostics"]={name:{"ess":ess(weights[here]),"ess_fraction":ess(weights[here])/here.sum(),
                                                  "clip_fraction":float(np.mean(raw[here]!=clipped[here])),
                                                  "odds_p05_p50_p95":np.quantile(raw[here],(.05,.5,.95)).tolist()}
                                              for name,here in scenarios.items()}
        variants[f"{lo:g}:{hi:g}"]=result
    return {"ranks_sha256":rank_hash,"uniform_within_scenario":base,"clipped_within_scenario":variants,
            "raw_odds_row_ess":ess(raw),"queries":len(raw)}


def main(args):
    started=monotonic()
    proc=args.root / "proc"
    h=read_npz(proc / "holdout.npz",("pl","scenario","seed_ptr","seed_idx"))
    test=read_npz(args.official,("rows","scenario","seed_ptr","seed_idx"))
    raw_titles=pq.read_table(proc / "train_meta.parquet",columns=["title"])["title"].to_pylist()
    test_titles=pq.read_table(proc / "test_meta.parquet",columns=["title"])["title"].to_pylist()
    if not np.array_equal(test["rows"],np.arange(7000)) or len(test_titles)!=7000 or len(np.unique(h["pl"]))!=110000:
        raise ValueError("The observable query and training alias pools changed.")
    test_ptr=mmap(proc / "test_indptr.npy")
    test_idx=mmap(proc / "test_indices.npy")
    if not np.array_equal(test_ptr,test["seed_ptr"]) or not np.array_equal(test_idx,test["seed_idx"]):
        raise ValueError("The official observed seeds differ from the proc challenge input.")
    if not np.array_equal(TITLED[test["scenario"]],np.asarray([t is not None for t in test_titles])):
        raise ValueError("The official title-availability masks are inconsistent.")
    allowed=np.ones(len(raw_titles),dtype=bool)
    allowed[h["pl"]]=False
    count=Counter(raw_titles[i] for i in np.flatnonzero(allowed))
    hold_titles=[raw_titles[i] for i in h["pl"]]
    fixed_rows, reserve_rows=np.arange(10000),np.arange(65000,70000)
    fixed_sc, official_sc, reserve_sc=h["scenario"][fixed_rows],test["scenario"],h["scenario"][reserve_rows]
    catalog=lookups(args.root)
    fixed=feature_matrices(args.root,h,fixed_rows,hold_titles,count,catalog,"holdout")
    official=feature_matrices(args.root,test,test["rows"],test_titles,count,catalog,"test")
    reserve=feature_matrices(args.root,h,reserve_rows,hold_titles,count,catalog,"holdout")
    result={"method_source":"https://www.jmlr.org/papers/v8/sugiyama07a.html","domain_role":"0=fixed; 1=official, only visible features",
            "local_truth":"Only fixed/reserve hidden label arrays decoded solely to score frozen R16.",
            "model":"Five disjoint held-out domain folds per scenario, balanced class priors and inner held-out sigmoid calibration; reserve predictions average the same five models.",
            "ratio_method":"Within-scenario fitted odds with balanced class priors, clipped and normalized to mean one within each validation scenario. Overall harmonic score uses official scenario proportions.",
            "interpretation":"Reweighted local metrics are sensitivity checks conditional on observables and the covariate-shift assumption. Official outcomes and original hidden lengths are unavailable.",
            "seed":SEED,"folds":FOLDS,"feature_names":NAMES,"split":split_check(args.root,h,official_sc,hold_titles,test_titles),
            "largest_standardized_visible_differences":drift(fixed,official,fixed_sc,official_sc),"domain":{}}
    for name,fields in SOURCES.items():
        fixed_p,reserve_p,audit=crossfit(fixed,official,reserve,fixed_sc,official_sc,reserve_sc,fields)
        result["domain"][name]=audit
        print(name,audit["pooled"],flush=True)
    expected=json.loads((args.ranks / "metrics.json").read_text())
    for role,rows,sc,predicted in (("fixed",fixed_rows,fixed_sc,fixed_p),("reserve",reserve_rows,reserve_sc,reserve_p)):
        path=args.ranks / f"{role}_ranks.npz"
        outcomes,sizes=local_outcomes(proc / "holdout.npz",rows,h,path)
        measured=reweight(outcomes,sizes,sc,predicted,sha(path))
        original=measured["uniform_within_scenario"]["overall"]
        if any(abs(original[key]-expected[role]["scores"]["late"][key])>1e-12 for key in original):
            raise ValueError(f"The published R16 {role} metrics did not reproduce.")
        result[role]=measured
        print(role,original,measured["clipped_within_scenario"]["0.25:4"]["overall"],flush=True)
    result["seconds"]=monotonic()-started
    args.output.parent.mkdir(parents=True,exist_ok=True)
    dst=args.output.with_suffix(".partial.json")
    dst.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    dst.replace(args.output)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    for field in ("official","ranks","output"):
        p.add_argument("--"+field,type=Path,required=True)
    with threadpool_limits(limits=2):
        main(p.parse_args())
