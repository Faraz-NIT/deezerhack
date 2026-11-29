"""Benchmark closed-form Bayesian Sets on frozen playlist-completion candidates."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np

from entity_collaboration_ranker import DEV, FIT, VAL, Catalog, Panel, distinct, evaluate, position_score, ranking, train
from export_interest_union import load_near
from tail_ceiling import DISCOUNT, IDEAL, summarize


MODELS = ("overlap_idf", "bayesian_sets")
TREES = (36, 72)
WEIGHTS = (.05, .12, .25, .45)
FEATURES = 11


def align(panels, catalog):
    q = sum(len(p.frozen) for p in panels)
    width = max(p.frozen.shape[1] for p in panels)
    candidate = np.full((q, width), -1, dtype=np.int32)
    lengths = np.concatenate([p.lengths for p in panels])
    panel_offsets = np.r_[0, np.cumsum([len(p.frozen) for p in panels])]
    for panel, lo, hi in zip(panels, panel_offsets[:-1], panel_offsets[1:], strict=True):
        candidate[lo:hi, :panel.frozen.shape[1]] = panel.frozen
    tiles = [distinct(seeds) for p in panels for seeds in p.seeds]
    counts = np.array([len(seed) for seed in tiles], dtype=np.int32)
    seeds = np.concatenate(tiles).astype(np.int32, copy=False)
    ptr = np.r_[0, counts.cumsum()].astype(np.int64)
    if (not q or counts.max(initial=0) > 255 or np.any(seeds >= len(catalog.track_count))
            or np.any(candidate >= len(catalog.track_count))):
        raise ValueError("Frozen heads or exact visible-track sets contain invalid item indices.")
    return candidate, lengths, panel_offsets, counts, seeds, ptr


def native(catalog, candidates, seeds, seed_ptr, args):
    function = ctypes.CDLL(str(args.library.resolve())).bayesian_playlist_sets
    nd = lambda dt: np.ctypeslib.ndpointer(dtype=dt, flags="C_CONTIGUOUS")
    function.argtypes = [ctypes.c_int]*5 + [ctypes.c_double] + [nd(dt) for dt in (
        np.int64, np.int32, np.uint8, np.int64, np.int32, np.int32, np.float32, np.float64, np.int64)]
    function.restype = ctypes.c_int
    calculated = np.full((*candidates.shape, FEATURES), np.nan, dtype=np.float32)
    constants = np.zeros(len(candidates), dtype=np.float64)
    audit = np.zeros(5, dtype=np.int64)
    rc = function(len(catalog.track_count), len(catalog.keep), len(candidates), candidates.shape[1], args.threads,
                  args.concentration, catalog.play_ptr, catalog.play_idx, catalog.keep, seed_ptr, seeds, candidates,
                  calculated, constants, audit)
    expected = int(np.count_nonzero((np.diff(catalog.play_ptr) > 0) & (catalog.keep != 0)))
    if rc or audit[1] != expected:
        raise ValueError(f"Bayesian Sets expected {expected} nonempty train-only playlists, received {audit[1]}.")
    if np.any(~np.isfinite(calculated[candidates >= 0])):
        raise ValueError("Bayesian Sets did not produce finite scores for the exact candidate pool.")
    return calculated, constants, audit


def features(panels, args):
    start = monotonic()
    catalog = Catalog(args.root)
    candidates, lengths, panels_at, counts, seed_ids, seed_ptr = align(panels, catalog)
    values, query_constants, audit = native(catalog, candidates, seed_ids, seed_ptr, args)
    keep = np.arange(candidates.shape[1])[None, :] < lengths[:, None]
    base = values[keep]
    supported = (counts > 0) & np.any(np.isfinite(values[:,:,1]) & (values[:,:,1] > 0), axis=1)
    if not np.allclose(base[:,10], base[:,7]+np.repeat(query_constants,lengths), rtol=1e-5, atol=.008):
        raise ValueError("The exact factor does not match its candidate-specific and query-constant terms.")
    del values
    common = []
    for p in panels:
        for i in range(len(p.lengths)):
            ids, scores = p.head(i)
            pos = np.arange(len(ids))
            seen_art, seen_album = [table[p.seeds[i]] for table in catalog.entity]
            known = [np.isin(table[ids], present[present>=0]) for table,present in zip(catalog.entity, (seen_art,seen_album), strict=True)]
            original = (scores-scores[0]) / max(float(scores[0]-scores[49]),1e-6)
            common.append(np.column_stack((original, np.log1p(pos), 1/(pos+1), np.log1p(catalog.poprank[ids]),
                                           *known, np.full(len(ids),len(p.seeds[i])),
                                           np.full(len(ids),p.raw["scenario"][i]))))
    evidence = np.log1p(base[:,:7])
    ratio = base[:,4] / np.maximum(base[:,0],1.)
    shared = base[:,3] / np.maximum(base[:,1],1.)
    control = np.column_stack((np.concatenate(common), evidence, ratio, shared)).astype(np.float32)
    bayes = np.column_stack((control, base[:,7:], base[:,7]/np.maximum(np.sqrt(base[:,0]),1.))).astype(np.float32)
    extents = np.r_[0,np.cumsum(lengths)]
    frames = [(control[extents[l]:extents[h]], bayes[extents[l]:extents[h]])
              for l,h in zip(panels_at[:-1],panels_at[1:],strict=True)]
    gate = [supported[l:h] for l,h in zip(panels_at[:-1],panels_at[1:],strict=True)]
    direct = [base[extents[l]:extents[h]][:,[5,7]] for l,h in zip(panels_at[:-1],panels_at[1:],strict=True)]
    names = ("training_observed_tracks", "nonempty_train_playlists", "binary_memberships", "distinct_scored_tracks", "distinct_seed_sizes")
    diag = dict(zip(names,audit.tolist(),strict=True))
    diag["scorable_queries"] = [int(g.sum()) for g in gate]
    diag["total_catalog_tracks"] = len(catalog.track_count)
    print(f"Computed exact whole-set and matched overlap features for {len(base):,} candidates in {monotonic()-start:.1f}s", flush=True)
    return frames, gate, direct, diag


def compare_raw(panel, raw, gate, near):
    ptr = np.r_[0,np.cumsum(panel.lengths)]
    metrics = np.empty((2,len(panel.frozen),2),dtype=np.float64)
    for i,h in enumerate(panel.hidden):
        for j in range(2):
            order = ranking(near,panel,i,raw[ptr[i]:ptr[i+1],j],1.) if gate[i] else panel.raw["final_ids"][i]
            hits = np.isin(order,h)
            metrics[j,i] = (hits@DISCOUNT/IDEAL[min(len(h),50)],hits.sum()/len(h))
    return {k:summarize(m,panel.raw["scenario"]) for k,m in zip(("raw_idf_overlap","exact_bayesian_sets"),metrics,strict=True)}


def key(case):
    arm,trees,weight = case
    return f"{MODELS[arm]}_{trees}_{weight:.2f}"


def run(args):
    start = monotonic()
    args.output.mkdir(parents=True,exist_ok=True)
    panels = [Panel(args.heads/name,rows) for name,rows in (("development_60000_65000.npz",FIT),
                                                           ("development_70000_80000.npz",DEV),("validation.npz",VAL))]
    views, gate, raw, diag = features(panels,args)
    models = train(panels[0],views[0],args,model_names=MODELS,rounds=max(TREES))
    near = load_near(args.root)
    options = [(arm,trees,blend) for arm in range(2) for trees in TREES for blend in WEIGHTS]
    sample,_ = evaluate(panels[1],views[1],models,options,near,eligible=gate[1])
    scenario = panels[1].raw["scenario"]
    half = len(DEV)//2
    name = lambda item: "parent" if item == "parent" else key(item)
    development = {name(case):{"selection":summarize(obs[:half],scenario[:half])["overall"],
                               "confirmation":summarize(obs[half:],scenario[half:])["overall"]} for case,obs in sample.items()}
    choice = [max((case for case in options if case[0]==i),key=lambda opt:(development[key(opt)]["selection"]["score"],-opt[2],-opt[1])) for i in range(2)]
    matched = (0,*choice[1][1:])
    def beats(case, opponents):
        return all(development[key(case)][part]["score"] > max(development[name(other)][part]["score"] for other in opponents)
                   for part in ("selection","confirmation"))
    promote_cf = beats(choice[1],("parent",matched))
    promote_idf = beats(choice[0],("parent",))
    fixed = tuple(dict.fromkeys((*choice,matched)))
    scored,ranked = evaluate(panels[2],views[2],models,fixed,near,capture=True,eligible=gate[2])
    evaluated = {name(case):summarize(obs,panels[2].raw["scenario"]) for case,obs in scored.items()}
    baseline = evaluated["parent"]["overall"]["score"]
    if abs(baseline-args.reference)>1e-10:
        raise ValueError(f"Expected frozen baseline {args.reference:.12f}, found {baseline:.12f}.")
    score = lambda calc: evaluated[key(calc)]["overall"]["score"]
    report = {"input_heads":str(args.heads),"fit":[60000,65000],"selection":[70000,75000],"confirmation":[75000,80000],
              "validation_rows":[0,10000],"concentration":args.concentration,"coverage":diag,"development":development,
              "validation":evaluated,"raw_scores":compare_raw(panels[2],raw[2],gate[2],near),
              "selected":key(choice[1]),"matched_control":key(matched),"overlap_selected":key(choice[0]),
              "bayesian_qualified":bool(promote_cf and score(choice[1])>max(baseline,score(matched),score(choice[0]))),
              "overlap_qualified":bool(promote_idf and score(choice[0])>baseline),"seconds":monotonic()-start}
    np.savez_compressed(args.output/"validation_top50.npz",rows=VAL,parent=ranked["parent"],
                        names=np.asarray([key(case) for case in fixed]),predictions=np.stack([ranked[case] for case in fixed]))
    (args.output/"metrics.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({case:obs["overall"] for case,obs in evaluated.items()}),flush=True)


def successor(panel, prediction, weight, gate, near):
    values = dict(panel.raw)
    values["ids"] = panel.frozen.copy()
    values["scores"] = panel.scores.copy()
    values["final_ids"] = panel.raw["final_ids"].copy()
    ptr = np.r_[0,np.cumsum(panel.lengths)]
    for i in range(len(panel.lengths)):
        if not np.array_equal(ranking(near,panel,i),panel.raw["final_ids"][i]):
            raise ValueError(f"The frozen source ranking does not replay on row {panel.raw['rows'][i]}.")
        if not gate[i]:
            continue
        ids, scores = panel.head(i)
        updates = prediction[ptr[i]:ptr[i+1]]
        blended = (1-weight)*position_score(scores) + weight*position_score(updates)
        order = np.argsort(-blended,kind="stable")
        newer_ids, newer_scores = ids[order], blended[order]
        nears, votes, near_weight = panel.sparse(i)
        values["ids"][i,:len(ids)] = newer_ids
        values["scores"][i,:len(ids)] = newer_scores
        values["final_ids"][i] = near.rank_candidates(newer_ids,newer_scores,nears,votes,[near_weight])[0] if near_weight else newer_ids[:50]
    return values


def export(args):
    import pyarrow.parquet as pq
    import xgboost as xgb

    from replay_v3t3 import load_seed_arrays, valid_id
    from scenario_union import write_submission

    report = json.loads((args.output/"metrics.json").read_text(encoding="utf-8"))
    choices = [(0,report["overlap_selected"])] if report["overlap_qualified"] else []
    if report["bayesian_qualified"]:
        choices.append((1,report["selected"]))
    if not choices:
        raise ValueError("No improvement qualified on both independent halves and the fixed partition.")
    if any(p.exists() for p in (args.submission,args.recipe,args.successor)):
        raise FileExistsError("Use new output paths for the promoted model.")
    if args.concentration != report["concentration"] or str(args.heads) != report["input_heads"]:
        raise ValueError("Requested recipe or parent differs from the held-out experiment.")
    arm,choice = max(choices,key=lambda item:report["validation"][item[1]]["overall"]["score"])
    rounds,weight = choice.rsplit("_",2)[1:]
    rounds,weight = int(rounds),float(weight)
    panels = [("development_60000_65000.npz",FIT,True),("development_70000_80000.npz",DEV,True),
              ("validation.npz",VAL,True),("test.npz",np.arange(7000),False)]
    if (args.heads/"reserve_65000_70000.npz").is_file():
        panels.append(("reserve_65000_70000.npz",np.arange(65_000,70_000),True))
    inputs = [Panel(args.heads/name,rows,labelled=is_labelled) for name,rows,is_labelled in panels]
    frames,gate,_,_ = features(inputs,args)
    weight_file = args.output/f"{MODELS[arm]}.ubj"
    model = xgb.Booster(model_file=str(weight_file),params={"nthread":args.threads,"device":"cpu"})
    near = load_near(args.root)
    converted = []
    for p,eligible,panel in zip(frames,gate,inputs,strict=True):
        score = model.inplace_predict(p[arm],iteration_range=(0,rounds))
        converted.append(successor(panel,score,weight,eligible,near))
    with np.load(args.output/"validation_top50.npz",allow_pickle=False) as saved:
        index = saved["names"].tolist().index(choice)
        if not np.array_equal(converted[2]["final_ids"],saved["predictions"][index]):
            raise ValueError("The successor did not reproduce the independently verified validation ranking.")
    test = converted[3]
    proc = args.root/"proc"
    catalog = pq.ParquetFile(proc/"track_ids.parquet")
    offsets,seeds = load_seed_arrays(proc,catalog.metadata.num_rows)
    playlist = pq.read_table(proc/"test_meta.parquet",columns=["playlist_id"])["playlist_id"].to_pylist()
    if (playlist != test["playlist_ids"].tolist() or not all(map(valid_id,playlist))
            or not np.array_equal(offsets,test["seed_ptr"]) or not np.array_equal(seeds,test["seed_idx"])):
        raise ValueError("The promoted ranking does not align with the exact test playlists and observed tracks.")
    store = SimpleNamespace(masks={"seed_ptr":offsets,"seed_idx":seeds})
    digest = write_submission(args.root,args.submission,store,catalog,playlist,test["final_ids"])
    test["submission_sha256"] = np.asarray(digest)
    args.successor.mkdir(parents=True,exist_ok=False)
    recorded = {}
    for (filename,rows,_),values in zip(panels,converted,strict=True):
        path = args.successor/filename
        pending = path.with_suffix(".pending")
        with pending.open("wb") as stream:
            np.savez_compressed(stream,**values)
        pending.replace(path)
        recorded[filename] = {"rows":len(rows),"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
    (args.successor/"manifest.json").write_text(json.dumps(recorded,indent=2)+"\n",encoding="utf-8")
    recipe = {"parent_heads":str(args.heads),"selected":choice,"tree_limit":rounds,"blend":weight,
              "concentration":args.concentration,"fit":report["fit"],"selection":report["selection"],
              "confirmation":report["confirmation"],"validation":report["validation"][choice]["overall"],
              "parent":report["validation"]["parent"]["overall"],"model_sha256":hashlib.sha256(weight_file.read_bytes()).hexdigest(),
              "submission_sha256":digest,"successor_heads":str(args.successor)}
    args.recipe.parent.mkdir(parents=True,exist_ok=True)
    args.recipe.write_text(json.dumps(recipe,indent=2)+"\n",encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.home()/"dz")
    parser.add_argument("--heads",type=Path,required=True)
    parser.add_argument("--reference",type=float,required=True)
    parser.add_argument("--library",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--concentration",type=float,default=20.)
    parser.add_argument("--threads",type=int,choices=(1,2),default=2)
    parser.add_argument("--submission",type=Path)
    parser.add_argument("--recipe",type=Path)
    parser.add_argument("--successor",type=Path)
    args = parser.parse_args()
    if not np.isfinite(args.concentration) or args.concentration <= 0:
        parser.error("Use positive finite Beta concentration.")
    arguments = [args.submission,args.recipe,args.successor]
    if any(arguments) and not all(arguments):
        parser.error("Specify submission, recipe and successor head paths together.")
    if args.submission:
        export(args)
    else:
        run(args)


if __name__=="__main__":
    main()
