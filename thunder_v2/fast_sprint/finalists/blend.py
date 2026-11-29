"""Compare rank fusion of the strongest released slates with a separate membership decision."""
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as arrow_csv
import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(HERE.parent / "tail")]
import ensemble_release_ranks as releases
import exchange
from tail_ceiling import WEIGHTS, summarize


NAMES = ("R16", "joint", "native", "equal", "support")
WEIGHT = {
    "support": (0, 0, 0, 0, 1),
    "anchor": (2, 1, 1, 1, 3),
    "family": (1, 3, 1, 3, 1),
    "joint_heavy": (1, 4, 1, 1, 1),
}
RECIPES = [(selection, ordering) for selection in WEIGHT for ordering in WEIGHT]
STATIC = RECIPES.index(("family", "family"))
SUPPORT = RECIPES.index(("support", "support"))
OUT = HERE / "run"
SUPPORT_CSV = releases.SUBMISSIONS / "submission_experimental_support_consensus.csv"


def cross_fitted_support(masks):
    rows, r16, source = exchange.slates("development_a")
    options, examples = [], [[], []]
    for i, row in enumerate(rows):
        seeds = masks["seed_idx"][slice(*masks["seed_ptr"][row:row+2])]
        gold = set(masks["hid_idx"][slice(*masks["hid_ptr"][row:row+2])])
        candidates = exchange.contestants(r16[i], [s[i] for s in source], set(seeds))
        options.append(candidates)
        examples[row % 2].extend((song, bucket, int(song in gold)) for song, _, bucket in candidates)
    tables = [exchange.train(ex) for ex in examples]
    support = r16.copy()
    for i, row in enumerate(rows):
        change = exchange.predict(options[i], tables[1-row%2])[1]
        if change is not None:
            position, song = change
            support[i, position] = song
    return rows, support


def load_sample(part, masks):
    archive = "development" if part in ("selection", "confirmation") else part
    rows, ranks = releases.archived_panel(archive)
    if part == "selection":
        take, support = cross_fitted_support(masks)
    else:
        with np.load(HERE.parent / "tail/run" / (part+"_ranks.npz")) as z:
            take, support = z["rows"], z["support_only"]
    idx = np.searchsorted(rows, take)
    np.testing.assert_array_equal(rows[idx], take)
    ranks = ranks[idx].copy()
    ranks[:, -1] = support
    return take, ranks


def prepare(rows, ranks, ptr, seeds):
    ids, points = releases.candidate_union(ranks, rows, ptr, seeds)
    # All rankings are truncated at 50. Give omitted songs the reciprocal-rank
    # contribution of rank 55, then subtract this common offset before voting.
    ranks_table = np.arange(51)
    value = np.rint(10_000_000 * (1/(30+51-ranks_table) - 1/85)).astype(np.int32)
    value[0] = 0
    scores = {}
    members = {}
    for name, weights in WEIGHT.items():
        scores[name] = np.einsum("nmc,m->nc", value[points], np.array(weights, np.int32))
        indices = ordering(scores[name], points)[:, :50]
        keep = np.zeros(ids.shape, dtype=bool)
        np.put_along_axis(keep, indices, True, axis=1)
        members[name] = keep
    return ids, points, scores, members


def ordering(score, points):
    # Every valid track has a distinct rank in at least one source. Ties are
    # independent of the numeric track-ID encoding and stable across machines.
    return np.lexsort(tuple(-points[:,k] for k in (3,2,1,0,4)) + (-score,), axis=1)


def fuse(prepared, choice):
    ids, points, scores, members = prepared
    membership, order = RECIPES[choice]
    priority = np.where(members[membership], scores[order], -1)
    idx = ordering(priority, points)[:, :50]
    assert np.take_along_axis(members[membership], idx, axis=1).all()
    return np.take_along_axis(ids, idx, axis=1)


def observations(top, targets):
    matches = np.stack([np.isin(x, gold) for x, gold in zip(top, targets, strict=True)])
    return releases.per_playlist(matches, np.array([len(gold) for gold in targets]))


def select(masks):
    rows, ranks = load_sample("selection", masks)
    view = prepare(rows, ranks, masks["seed_ptr"], masks["seed_idx"])
    gold = releases.target_lists(masks, rows)
    scene = masks["scenario"][rows]
    folds = [rows%2 == i for i in range(2)]
    stats = np.stack([observations(fuse(view, j), gold) for j in range(len(RECIPES))])
    def split_scores(mask):
        means = np.stack([stats[:, mask & (scene==s)].mean(axis=1) for s in range(6)])
        scores = lambda x: 2*x[...,0]*x[...,1]/x.sum(axis=-1)
        return scores(np.einsum("s,srm->rm", WEIGHTS, means)), scores(means)
    global_scores, local_scores = (np.stack(v) for v in zip(*(split_scores(f) for f in folds)))
    avg_delta = global_scores-global_scores[:, SUPPORT:SUPPORT+1]
    scenario_delta = local_scores-local_scores[:,:,SUPPORT:SUPPORT+1]
    global_choice = int(avg_delta.min(axis=0).argmax())
    shrunk = .75*avg_delta[:,None,:] + .25*scenario_delta
    scenario_choice = shrunk.min(axis=0).argmax(axis=1).tolist()
    report = dict(model_order=NAMES, weights=WEIGHT, recipes=RECIPES, reference=SUPPORT, family_balanced=STATIC,
                  global_choice=global_choice, scenario_choice=scenario_choice,
                  development_rows=[int(rows[0]),int(rows[-1])+1], fold_gains_vs_crossfit_support=avg_delta.tolist(),
                  membership_score="reciprocal ranks, constant 30, missing rank 55",
                  selection="Maximize smaller of even and odd playlist gains. Scenario choice shrinks each estimated gain 75% to pooled gain. Support predictions use opposite-fold fitting.")
    (OUT / "selection.json").write_text(json.dumps(report, indent=2))
    return global_choice, scenario_choice


def alternatives(view, sources, global_choice, scenario_choice, sc):
    choices = {STATIC, global_choice, *scenario_choice}
    ranked = {j:fuse(view, j) for j in choices}
    assert np.array_equal(fuse(view, SUPPORT), sources[:,4])
    conditional = ranked[global_choice].copy()
    for s, j in enumerate(scenario_choice):
        conditional[sc==s] = ranked[j][sc==s]
    return dict(family_balanced=ranked[STATIC], development_global=ranked[global_choice], development_scenario=conditional)


def evaluate(part, masks, global_choice, scenario_choice):
    rows, sources = load_sample(part, masks)
    sc = masks["scenario"][rows]
    view = prepare(rows, sources, masks["seed_ptr"], masks["seed_idx"])
    systems = alternatives(view, sources, global_choice, scenario_choice, sc)
    targets = releases.target_lists(masks, rows)
    base = {name: observations(sources[:,i], targets) for i,name in enumerate(NAMES)}
    info = {"component_scores": {k:summarize(v,sc)["overall"] for k,v in base.items()}}
    for name, ranked in systems.items():
        obs = observations(ranked, targets)
        summary = summarize(obs, sc)["overall"]
        for label in ("R16", "support"):
            original = base[label]
            i = NAMES.index(label)
            summary[label] = dict(delta=summary["score"]-info["component_scores"][label]["score"],
                                  paired95=releases.paired_interval(original,obs,sc),
                                  net_hits=int(np.rint((obs[:,1]-original[:,1]) * np.array([len(t) for t in targets])).sum()),
                                  changed=int(np.any(ranked!=sources[:,i],axis=1).sum()))
        info[name] = summary
    np.savez_compressed(OUT/(part+"_ranks.npz"),rows=rows,**systems)
    print(part, {k:v["score"] for k,v in info.items() if k!="component_scores"}, flush=True)
    return info


def official(report, global_choice, scenario_choice):
    proc = ROOT/"dz/proc"
    indices, names = releases.catalog_lookup(ROOT/"dz/replay/release_ensemble_track_ids.parquet")
    table = pq.read_table(proc/"test_meta.parquet")
    playlists = table["playlist_id"].combine_chunks()
    files = [releases.SUBMISSIONS/f for f in releases.FILES[:4]]
    for path, sha in zip(files, releases.CSV_HASHES[:4], strict=True):
        assert releases.digest(path)==sha
    raw = [releases.csv_ranks(f,playlists,indices,names) for f in files]
    test_rows = np.arange(len(playlists))
    for i,p,k in ((0,releases.TASTE/"test_ranks.npz","late"),(1,ROOT/"checkpoints/retrained-towers-experiment/official_test_ranks.npz","top50"),(2,releases.TASTE/"test_ranks.npz","native")):
        np.testing.assert_array_equal(raw[i],releases.read_ranks(p,k,test_rows))
    support = releases.read_ranks(HERE.parent/"tail/run/test_ranks.npz", "support_only", test_rows)
    audit = json.loads((HERE.parent/"tail/run/experimental_csv_audit.json").read_text())
    assert releases.digest(SUPPORT_CSV)==audit["sha256"]
    assert releases.digest(HERE.parent/"tail/run/test_ranks.npz")==audit["rank_sha256"]
    strings = arrow_csv.read_csv(SUPPORT_CSV)["track_id"].combine_chunks()
    unique, first = np.unique(support.ravel(),return_index=True)
    extra = ~np.isin(unique,indices)
    if extra.any():
        join = np.argsort(np.r_[indices,unique[extra]])
        indices = np.r_[indices,unique[extra]][join]
        names = pc.take(pa.concat_arrays([names, pc.cast(pc.take(strings,pa.array(first[extra])),names.type)]),pa.array(join))
    assert pc.count_distinct(names).as_py()==len(names)
    np.testing.assert_array_equal(releases.csv_ranks(SUPPORT_CSV,playlists,indices,names),support)
    sources = np.stack([*raw,support],axis=1)
    ptr, seeds = np.load(proc/"test_indptr.npy"), np.load(proc/"test_indices.npy")
    count = np.diff(ptr)
    has_title = np.array([bool(v) for v in table["title"].to_pylist()])
    sc = np.select([count==0,count==1,count==5,(count==10)&~has_title,(count==10)&has_title,count==25],range(6),default=-1)
    np.testing.assert_array_equal(np.bincount(sc),[702,682,710,722,3500,684])
    out = alternatives(prepare(test_rows,sources,ptr,seeds),sources,global_choice,scenario_choice,sc)
    info = {}
    for key, arr in out.items():
        adds = np.array([len(set(b)-set(a)) for a,b in zip(raw[0],arr,strict=True)])
        info[key] = dict(changed_order=int(np.any(arr!=raw[0],axis=1).sum()),
                         changed_membership=int((adds>0).sum()),replacements=int(adds.sum()))
    np.savez_compressed(OUT/"test_ranks.npz",rows=test_rows,**out)
    # Export the development-selected global blend as the experimental comparison.
    # A global fallback to the unblended control leaves the predeclared fixed blend as the export.
    key = "development_global" if global_choice != SUPPORT else "family_balanced"
    rank = out[key]
    dest = releases.SUBMISSIONS/"submission_experimental_finalist_blend.csv"
    draft = OUT/"submission.pending.csv"
    unique, inv = np.unique(rank,return_inverse=True)
    checksum = releases.write_csv(draft, playlists.to_pylist(), releases.original_ids(unique,indices,names).to_pylist(),inv.reshape(rank.shape),())
    np.testing.assert_array_equal(releases.csv_ranks(draft,playlists,indices,names),rank)
    assert rank.shape==(7000,50) and rank.min()>=0 and rank.max()<releases.LIMIT
    assert not (np.diff(np.sort(rank,axis=1),axis=1)==0).any()
    assert not any(np.isin(top,seeds[ptr[i]:ptr[i+1]]).any() for i,top in enumerate(rank))
    draft.replace(dest)
    report["official"] = dict(exported=key,has_350000_unique_within_playlist_predictions=True,
                              sha256=checksum,csv=dest.name,comparison_to_r16=info)


def main():
    OUT.mkdir(exist_ok=True)
    path = ROOT/"dz/proc/holdout.npz"
    assert releases.digest(path)==releases.HOLDOUT_SHA
    with np.load(path) as z:
        masks = {k:z[k] for k in ("seed_ptr","seed_idx","hid_ptr","hid_idx","scenario","pl")}
    assert len(np.unique(masks["pl"]))==len(masks["pl"])
    chosen, scenario = select(masks)
    print("Frozen blends", RECIPES[chosen],[RECIPES[k] for k in scenario],flush=True)
    report = {}
    for k in ("confirmation","fixed","reserve"):
        report[k] = evaluate(k,masks,chosen,scenario)
        (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    official(report,chosen,scenario)
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
