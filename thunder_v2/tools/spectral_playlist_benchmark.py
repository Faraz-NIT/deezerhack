"""Measure exact, spectral, and combined graph scores against frozen Deezer heads."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq

from entity_collaboration_ranker import DEV, VAL, Panel
from export_interest_union import load_near
from graph_union_benchmark import score_top
from spectral_playlist_graph import SOURCES
from tail_ceiling import load, summarize


AMOUNTS = (0., .01, .025, .05, .10, .20)
BUDGET = 100
ARMS = (*SOURCES, "deep_native")


def read(path, panel, limit):
    with np.load(path,allow_pickle=False) as cache:
        data = {k:cache[k] for k in cache.files}
    if (not np.array_equal(data["rows"],panel.raw["rows"]) or not np.array_equal(data["heads"],panel.frozen)
            or tuple(data["source_names"])!=SOURCES or np.any(data["ids"]>=limit)
            or np.any(~np.isfinite(data["projection"])) or np.any(~np.isfinite(data["votes"]))):
        raise ValueError("Spectral candidate evidence does not align with the official parent catalog and fold.")
    return data


def coverage(panel, data, native, selector, limit):
    tracks = data["ids"]
    selected = data["support"]>0
    eligible = selected & selector
    all_slots = np.zeros(4,dtype=np.int64)
    total = np.zeros(4,dtype=np.int64)
    hits = np.zeros(4,dtype=np.int64)
    outside_neural = np.zeros(3,dtype=np.int64)
    n = 0
    budget = 0
    for i in np.flatnonzero(selector):
        existing,_ = panel.head(i)
        near,_,_ = panel.sparse(i)
        blocked = np.r_[existing,near,panel.seeds[i]]
        donor = [v[(v>=0)&(v<limit)&~np.isin(v,blocked)][:BUDGET] for v in (*tracks[:,i],native[i])]
        all_slots += [len(ids) for ids in donor]
        total += [int(np.isin(ids,panel.hidden[i]).sum()) for ids in donor]
        if not eligible[i]:
            continue
        k = min(len(a) for a in donor)
        if k:
            n += 1
            budget += k
            hits += [int(np.isin(ids[:k],panel.hidden[i]).sum()) for ids in donor]
            outside_neural += [int((~np.isin(variant[:k],donor[-1][:k])).sum()) for variant in donor[:-1]]
    names = (*SOURCES,"deep_native")
    return {"queries":int(selector.sum()), "has_seed_in_graph":int(eligible.sum()),"matched_queries":n,
            "matched_slots_per_arm":budget,"matched_hidden_hits":dict(zip(names,hits.tolist(),strict=True)),
            "full_oracle_slots":dict(zip(names,all_slots.tolist(),strict=True)),"full_oracle_hits":dict(zip(names,total.tolist(),strict=True)),
            "matched_graph_items_outside_native":dict(zip(SOURCES,outside_neural.tolist(),strict=True))}


def transformed(material):
    magnitude = np.abs(material)
    return np.sign(material)*np.sqrt(magnitude/max(float(magnitude.max()),1e-8))


def shifted_head(ids, base, correction, amount):
    scale = max(float(base[0]-base[49]),1e-8)
    raw = base+amount*scale*correction
    order = np.argsort(-raw,kind="stable")
    return ids[order],raw[order]


def native_projection(root, panel, *, test=False):
    tower = "nn/out_v2"
    items = load(root,f"{tower}/item_emb.npy")
    queries = load(root,f"{tower}/q_{'test' if test else 'holdout'}.npy")
    bias = load(root,f"{tower}/item_bias.npy")
    result = np.zeros(panel.frozen.shape,dtype=np.float32)
    for i,row in enumerate(panel.raw["rows"]):
        items_row,_ = panel.head(i)
        native = np.einsum("ij,j->i",items[items_row].astype(np.float32),queries[row].astype(np.float32))+bias[items_row]
        result[i,:len(items_row)] = transformed(native-native.min())
    return result


def benchmark(panel, data, native, near, options, capture=None):
    values = {choice:np.empty((len(panel.frozen),2),dtype=np.float64) for choice in options}
    changes = {choice:np.zeros(len(panel.frozen),dtype=bool) for choice in options}
    for i,truth in enumerate(panel.hidden):
        ids,base = panel.head(i)
        old = panel.raw["final_ids"][i]
        sparse,votes,weight = panel.sparse(i)
        replay = near.rank_candidates(ids,base,sparse,votes,[weight])[0] if weight else ids[:50]
        if not np.array_equal(replay,old):
            raise ValueError(f"Frozen ensemble did not replay on playlist {panel.raw['rows'][i]}.")
        projected = transformed(data["projection"][:,i,:len(ids)])
        transform = np.vstack((projected,native[i,:len(ids)]))
        for choice in options:
            ranked = old
            if choice!="parent":
                source,weighting = choice
                if weighting and np.any(transform[source]):
                    head,raw = shifted_head(ids,base,transform[source],weighting)
                    ranked = near.rank_candidates(head,raw,sparse,votes,[weight])[0] if weight else head[:50]
            values[choice][i] = score_top(truth,ranked)[0]
            changes[choice][i] = not np.array_equal(ranked,old)
            if capture is not None:
                capture[choice][i] = ranked
    return values,changes


def key(choice):
    return choice if choice=="parent" else f"{ARMS[choice[0]]}_{choice[1]:.3f}"


def run(args):
    start = monotonic()
    args.output.mkdir(parents=True,exist_ok=True)
    definitions = (("development_70000_80000.npz",DEV),("validation.npz",VAL))
    panels = [Panel(args.heads/name,rows) for name,rows in definitions]
    limit = pq.ParquetFile(args.root/"proc/track_text.parquet").metadata.num_rows
    inputs = [read(args.graph/name,panel,limit) for (name,_),panel in zip(definitions,panels,strict=True)]
    with np.load(args.native,allow_pickle=False) as saved:
        row_id,ids = saved["rows"],saved["ids"]
    lookup = {int(r):i for i,r in enumerate(row_id)}
    native = [ids[[lookup[int(r)] for r in rows]] for _,rows in definitions]
    near = load_near(args.root)
    scores = [native_projection(args.root,panel) for panel in panels]
    print(f"Prepared matched native head evidence on both folds in {monotonic()-start:.1f}s",flush=True)
    options = tuple((i,w) for i in range(len(ARMS)) for w in AMOUNTS)
    numerical,changes = benchmark(panels[0],inputs[0],scores[0],near,("parent",*options))
    sc = panels[0].raw["scenario"]
    half = len(sc)//2
    dev = {key(choice):{part:{"metrics":summarize(data[s],sc[s])["overall"],"changed":int(changes[choice][s].sum())}
                        for part,s in (("selection",slice(None,half)),("confirmation",slice(half,None)))}
           for choice,data in numerical.items()}
    selections = tuple(max((c for c in options if c[0]==i),key=lambda c:(dev[key(c)]["selection"]["metrics"]["score"],-c[1]))
                       for i in range(len(ARMS)))
    nonzero = tuple(max((c for c in options if c[0]==i and c[1]>0),key=lambda c:(dev[key(c)]["selection"]["metrics"]["score"],-c[1]))
                    for i in range(len(ARMS)))
    joint = max(("parent",*selections),key=lambda case:(dev[key(case)]["selection"]["metrics"]["score"],
                                                      case=="parent",-(case[1] if case!="parent" else 0.)))
    matched = () if joint=="parent" else tuple((i,joint[1]) for i in range(len(ARMS)) if i!=joint[0])
    contenders = tuple(dict.fromkeys(("parent",*selections,*nonzero,*matched)))
    ranks = {case:np.empty((len(VAL),50),dtype=np.int32) for case in contenders}
    measurements,activity = benchmark(panels[1],inputs[1],scores[1],near,contenders,capture=ranks)
    test = {key(case):{"metrics":summarize(data,panels[1].raw["scenario"]),"changed":int(activity[case].sum())} for case,data in measurements.items()}
    if abs(test["parent"]["metrics"]["overall"]["score"]-args.reference)>1e-10:
        raise ValueError("The spectral comparison uses a different frozen parent.")
    for result in ranks.values():
        if (np.any((result<0)|(result>=limit)) or np.any(np.diff(np.sort(result,axis=1),axis=1)==0)
                or any(np.isin(ids,seen).any() for ids,seen in zip(result,panels[1].seeds,strict=True))):
            raise ValueError("A graph ranking repeats a track, visible seed, or out-of-metadata ID.")
    stages = {"selection":coverage(panels[0],inputs[0],native[0],np.arange(2*half)<half,limit),
              "confirmation":coverage(panels[0],inputs[0],native[0],np.arange(2*half)>=half,limit),
              "validation":coverage(panels[1],inputs[1],native[1],np.ones(len(VAL),dtype=bool),limit)}
    candidate = key(joint)
    opponents = tuple(dict.fromkeys(key(c) for c in ("parent",*selections,*matched) if c!=joint))
    eligible = joint!="parent" and all(dev[candidate][part]["metrics"]["score"]>dev["parent"][part]["metrics"]["score"]
                                      for part in ("selection","confirmation"))
    promoted = bool(eligible and test[candidate]["metrics"]["overall"]["score"]>test["parent"]["metrics"]["overall"]["score"])
    wins_controls = bool(promoted and all(dev[candidate][part]["metrics"]["score"]>max(dev[x][part]["metrics"]["score"] for x in opponents)
                                         for part in ("selection","confirmation"))
                        and test[candidate]["metrics"]["overall"]["score"]>max(test[x]["metrics"]["overall"]["score"] for x in opponents))
    report = {"training_graph":dict(zip(inputs[0]["audit_names"],inputs[0]["audit"].tolist(),strict=True)),
              "singular":inputs[0]["singular"].tolist(),"alpha":float(inputs[0]["alpha"]),"development":dev,"validation":test,
              "independent_choices":[key(case) for case in selections],"matched_controls":[key(case) for case in matched],
              "nonzero_diagnostics":[key(case) for case in nonzero],"novel_coverage":stages,"promoted":promoted,
              "joint_selected":candidate,"beats_controls_on_every_panel":wins_controls,
              "seconds":monotonic()-start}
    (args.output/"metrics.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    np.savez_compressed(args.output/"validation_top50.npz",rows=VAL,parent=ranks["parent"],
                        names=np.asarray([key(case) for case in contenders[1:]]),
                        predictions=np.stack([ranks[case] for case in contenders[1:]]))
    print(json.dumps({"validation":{case:res["metrics"]["overall"] for case,res in test.items()},"coverage":stages,
                      "promoted":promoted}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.home()/"dz")
    parser.add_argument("--heads",type=Path,required=True)
    parser.add_argument("--graph",type=Path,required=True)
    parser.add_argument("--native",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--reference",type=float,required=True)
    run(parser.parse_args())


if __name__=="__main__":
    main()
