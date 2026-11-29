"""Test whether playlist favorites improve votes from an unchanged donor pool."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import xgboost as xgb

from donor_playlist_neighbors import WIDTH
from entity_collaboration_ranker import DEV, FIT, VAL, Catalog, Panel, ranking
from export_interest_union import load_near
from graph_union_benchmark import score_top
from tail_ceiling import load, summarize


ARMS = ("ordinary", "learned_no_metadata", "learned_no_favorites", "learned_shuffled_favorites", "learned_favorites")
WEIGHTS = (.04, .10, .20, .35)
TRAIN_COLUMNS = ("nb_tracks", "nb_distinct_artists", "nb_distinct_albums", "nb_favorites")


def metadata(root, catalog):
    table = pq.read_table(root/"proc/train_meta.parquet", columns=list(TRAIN_COLUMNS))
    if len(table) != len(catalog.keep):
        raise ValueError("Donor playlist metadata and raw playlist item rows differ.")
    values = [np.asarray(table[field], dtype=np.float32) for field in TRAIN_COLUMNS]
    if any(np.any(~np.isfinite(column) | (column < 0)) for column in values):
        raise ValueError("Donor metadata contains negative or missing values.")
    length = np.diff(catalog.play_ptr)
    occupied = length > 0
    average = np.zeros(len(length), dtype=np.float32)
    count = np.log1p(catalog.track_count)
    average[occupied] = np.add.reduceat(count[catalog.play_idx], catalog.play_ptr[:-1][occupied])/length[occupied]
    denominator = np.maximum(values[0], 1.)
    return np.column_stack((np.log1p(length), average, np.minimum(values[1]/denominator, 1.),
                            np.minimum(values[2]/denominator, 1.), np.log1p(values[3]))).astype(np.float32)


def shuffle_favorites(scenario, length, popularity, cosine, position, favorites):
    """Permute observed values within context bins while preserving their histogram."""
    strata = np.c_[scenario, np.digitize(length, np.log1p([10,25,50,100,200,500])),
                    np.digitize(popularity,[2,3,4,5,6,7,8]), np.digitize(cosine,[.60,.75,.85,.94]),
                    np.digitize(position,[4,12,28])]
    order = np.lexsort(strata.T)
    split = np.flatnonzero(np.any(np.diff(strata[order], axis=0) != 0, axis=1))+1
    rng = np.random.default_rng(1907)
    shuffled = favorites.copy()
    for cells in np.split(order, split):
        shuffled[cells] = favorites[rng.permutation(cells)]
    return shuffled


def features(panel, donor_ids, cosine, donor_metadata):
    donor = donor_metadata[donor_ids]
    position = np.broadcast_to(np.arange(WIDTH), donor_ids.shape)
    scenarios = np.broadcast_to(panel.raw["scenario"][:, None], donor_ids.shape)
    contexts = np.stack((cosine, cosine-cosine[:, :1], np.log1p(position), scenarios), axis=2)
    full = np.concatenate((contexts, donor), axis=2).astype(np.float32,copy=False)
    mat = full.reshape(-1, full.shape[-1])
    favorite = mat[:, -1]
    fake = shuffle_favorites(scenarios.ravel(), donor[:, :, 0].ravel(), donor[:, :, 1].ravel(),
                             cosine.ravel(), position.ravel(), favorite)
    shuffled = np.column_stack((mat[:, :-1], fake))
    base = np.exp((cosine-cosine[:, :1])/.06 - .5*donor[:, :, 0]).astype(np.float32)
    return base, (mat[:, :6].copy(), mat[:, :-1].copy(), shuffled, mat), float(np.mean(favorite != fake))


def appearances(catalog, donor_ids, slate):
    order = np.argsort(slate, kind="stable")
    sorted_ids = slate[order]
    memberships = np.zeros((len(donor_ids),len(slate)),dtype=bool)
    for i, donor in enumerate(donor_ids):
        tracks = catalog.play_idx[catalog.play_ptr[donor]:catalog.play_ptr[donor+1]]
        ranks = np.searchsorted(sorted_ids,tracks).clip(max=len(sorted_ids)-1)
        found = sorted_ids[ranks] == tracks
        memberships[i,order[ranks[found]]] = True
    return memberships


def fit(args, panel, donor_ids, catalog, matrix):
    exposures = np.empty((len(donor_ids),WIDTH),dtype=np.int32)
    hits = np.empty_like(exposures)
    for i,(donors,hidden) in enumerate(zip(donor_ids,panel.hidden,strict=True)):
        slate, _ = panel.head(i)
        membership = appearances(catalog,donors,slate)
        exposures[i] = membership.sum(axis=1)
        hits[i] = membership[:,np.isin(slate,hidden)].sum(axis=1)
    mask = exposures.ravel() > 0
    support = exposures.ravel()[mask].astype(np.float32)
    target = hits.ravel()[mask]/support
    params = dict(objective="reg:logistic",eta=.07,max_depth=4,min_child_weight=80,
                  reg_lambda=8,nthread=args.threads,tree_method="hist",max_bin=64,seed=2581)
    models = []
    for name, frame in zip(ARMS[1:],matrix,strict=True):
        data = xgb.QuantileDMatrix(frame[mask],label=target,weight=np.minimum(support,20),max_bin=64,nthread=args.threads)
        model = xgb.train(params,data,num_boost_round=52)
        model.save_model(args.output/f"{name}.ubj")
        models.append(model)
    return models, {"scored_donors": int(mask.sum()), "matched_items": int(exposures.sum()), "positive_items": int(hits.sum())}


def donor_weights(ordinary, matrix, models):
    weighted = [ordinary]
    for frame, model in zip(matrix,models,strict=True):
        prediction = model.inplace_predict(frame).reshape(ordinary.shape)
        weighted.append(ordinary*np.power(prediction+.01,.70))
    stacked = np.stack(weighted,axis=1)
    return stacked/np.maximum(stacked.sum(axis=2,keepdims=True),1e-12)


def compare(panel, donor_ids, catalog, weights, options, near, *, capture=None):
    metrics = {case: np.empty((len(donor_ids),2),dtype=np.float64) for case in ("parent",*options)}
    coverage = 0
    for i,(donors,hidden) in enumerate(zip(donor_ids,panel.hidden,strict=True)):
        slate, _ = panel.head(i)
        truth = np.unique(hidden)
        baseline = panel.raw["final_ids"][i]
        if not np.array_equal(ranking(near,panel,i),baseline):
            raise ValueError(f"The exact parent ranking failed to replay on row {panel.raw['rows'][i]}.")
        evidence = weights[i] @ appearances(catalog,donors,slate)
        active = np.any(evidence>0)
        coverage += active
        scores = np.log1p(40*evidence)
        predicted = {case: ranking(near,panel,i,scores[case[0]],case[1]) if active else baseline for case in options}
        for case, tracks in {"parent":baseline,**predicted}.items():
            if capture is not None:
                capture[case][i] = tracks
            metrics[case][i] = score_top(truth,tracks)[0]
    return metrics,float(coverage/len(donor_ids))


def key(case):
    return case if case == "parent" else f"{ARMS[case[0]]}_{case[1]:.2f}"


def run(args):
    start = monotonic()
    args.output.mkdir(parents=True,exist_ok=True)
    catalog = Catalog(args.root)
    limit = pq.ParquetFile(args.root/"proc/track_text.parquet").metadata.num_rows
    panels = [Panel(args.heads/name,rows) for name,rows in (("development_60000_65000.npz",FIT),
                                                         ("development_70000_80000.npz",DEV),("validation.npz",VAL))]
    if any(np.any(panel.frozen>=limit) or np.any(panel.raw["near_ids"]>=limit) or np.any(panel.raw["final_ids"]>=limit)
           for panel in panels):
        raise ValueError("The parent must already use the challenge track metadata catalog.")
    with np.load(args.donors,allow_pickle=False) as cache:
        if not np.array_equal(cache["rows"],np.r_[FIT,DEV,VAL]) or bool(cache["official"]):
            raise ValueError("Donors must be gathered from the fixed training-only gallery on all three disjoint panels.")
        donor_ids, cosine = cache["donors"],cache["cosine"]
    if (donor_ids.shape != (len(FIT)+len(DEV)+len(VAL),WIDTH) or cosine.shape != donor_ids.shape
            or np.any(donor_ids<0) or np.any(donor_ids>=len(catalog.keep)) or np.any(~catalog.keep[donor_ids].astype(bool))):
        raise ValueError("The donor cache contains missing, misaligned, or held-out donors.")
    ss = np.r_[0,np.cumsum([len(FIT),len(DEV),len(VAL)])]
    folds = [slice(a,b) for a,b in zip(ss[:-1],ss[1:],strict=True)]
    donor_metadata = metadata(args.root,catalog)
    views = [features(panel,donor_ids[s],cosine[s],donor_metadata) for panel,s in zip(panels,folds,strict=True)]
    models, audit = fit(args,panels[0],donor_ids[folds[0]],catalog,views[0][1])
    near = load_near(args.root)
    options = [(i,w) for i in range(len(ARMS)) for w in WEIGHTS]
    weights = [donor_weights(ordinary,matrix,models) for ordinary,matrix,_ in views[1:]]
    development, coverage = compare(panels[1],donor_ids[folds[1]],catalog,weights[0],options,near)
    scenarios = panels[1].raw["scenario"]
    half = len(DEV)//2
    development = {key(case): {"selection": summarize(performance[:half],scenarios[:half])["overall"],
                               "confirmation": summarize(performance[half:],scenarios[half:])["overall"]}
                   for case,performance in development.items()}
    elected = [max((case for case in options if case[0]==i),key=lambda case:(development[key(case)]["selection"]["score"],-case[1]))
               for i in range(len(ARMS))]
    selected = elected[-1]
    matched = [(i,selected[1]) for i in range(len(ARMS)-1)]
    contenders = tuple(dict.fromkeys((*elected,*matched)))
    spectra = {case: np.empty((len(VAL),50),dtype=np.int32) for case in ("parent",*contenders)}
    fixed, fixed_coverage = compare(panels[2],donor_ids[folds[2]],catalog,weights[1],contenders,near,capture=spectra)
    result = {key(case):summarize(performance,panels[2].raw["scenario"]) for case,performance in fixed.items()}
    if abs(result["parent"]["overall"]["score"]-args.reference)>1e-10:
        raise ValueError("Supplied metadata-only reference score differs from the exact parent replay.")
    opponents = ("parent",*elected[:-1],*matched)
    improved = all(development[key(selected)][panel]["score"] > max(development[key(case)][panel]["score"] for case in opponents)
                   for panel in ("selection","confirmation"))
    promoted = bool(improved and result[key(selected)]["overall"]["score"] > max(result[key(case)]["overall"]["score"] for case in opponents))
    for label in spectra.values():
        if (np.any((label<0)|(label>=limit)) or np.any(np.diff(np.sort(label,axis=1),axis=1)==0)
                or any(np.isin(tracks,seen).any() for tracks,seen in zip(label,panels[2].seeds,strict=True))):
            raise ValueError("Rank-50 predictions must be eligible, distinct, and exclude visible seeds.")
    np.savez_compressed(args.output/"validation_top50.npz",rows=VAL,parent=spectra["parent"],
                        names=np.asarray([key(case) for case in contenders]),predictions=np.stack([spectra[case] for case in contenders]))
    report = {"donor_width":WIDTH,"fit_audit":audit,"favorite_shuffle_change_rates":[value[-1] for value in views],
              "query_coverage":[coverage,fixed_coverage],"development":development,"validation":result,
              "selection_rows":[70_000,75_000],"confirmation_rows":[75_000,80_000],"fit_rows":[60_000,65_000],
              "validation_rows":[0,10_000],"selected":key(selected),"matched_controls":[key(case) for case in matched],
              "independent_choices":[key(case) for case in elected],"promoted":promoted,"seconds":monotonic()-start}
    (args.output/"metrics.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"validation":{case:performance["overall"] for case,performance in result.items()},"promoted":promoted}),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.home()/"dz")
    parser.add_argument("--heads",type=Path,required=True)
    parser.add_argument("--donors",type=Path,required=True)
    parser.add_argument("--reference",type=float,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--threads",type=int,choices=(1,2),default=2)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
