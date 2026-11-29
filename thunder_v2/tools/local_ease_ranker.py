"""Compare theme-conditioned and global EASE scores on the same frozen Deezer candidates."""

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np
from scipy import linalg, sparse

from entity_collaboration_ranker import ARCHIVE_SCORE, DEV, FIT, VAL, Catalog, Panel, evaluate, ranking, train
from export_interest_union import load_near
from tail_ceiling import load, summarize


MODELS = ("global_ease", "local_ease")
TREES = (36, 72)
WEIGHTS = (.06, .12, .24, .42)


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-7)


def themes(values, kept, count):
    rng = np.random.default_rng(5752)
    sample_rows = rng.choice(kept, min(len(kept), 65_536), replace=False)
    sample = normalize(values[sample_rows].astype(np.float32))
    centroids = sample[rng.choice(len(sample), count, replace=False)].copy()
    for _ in range(10):
        label = (sample @ centroids.T).argmax(axis=1)
        total = np.zeros_like(centroids)
        np.add.at(total, label, sample)
        empty = np.bincount(label, minlength=count) == 0
        if empty.any():
            total[empty] = sample[rng.choice(len(sample), int(empty.sum()), replace=False)]
        centroids = normalize(total)
    assignments = np.full(len(values), -1, dtype=np.int16)
    for begin in range(0, len(kept), 16_384):
        rows = kept[begin:begin+16_384]
        assignments[rows] = (normalize(values[rows].astype(np.float32)) @ centroids.T).argmax(axis=1)
    if len(np.unique(assignments[kept])) != count:
        raise ValueError("A local expert has no training playlists.")
    return centroids, assignments


def interactions(catalog, width):
    offsets = catalog.play_ptr
    keep_row = catalog.keep.astype(bool)
    keep_track = np.repeat(keep_row, np.diff(offsets))
    tracks = catalog.play_idx
    counts = np.bincount(tracks[keep_track], minlength=len(catalog.track_count))
    eligible = np.flatnonzero(counts > 0)
    vocab = eligible[np.lexsort((eligible, -counts[eligible]))[:width]].astype(np.int32)
    if len(vocab) != width:
        raise ValueError("The selected vocabulary is larger than the observed training tracks.")
    mapping = np.full(len(counts), -1, dtype=np.int32)
    mapping[vocab] = np.arange(width)
    columns = mapping[tracks]
    allowed = keep_track & (columns >= 0)
    rows = np.repeat(np.arange(len(keep_row), dtype=np.int32), np.diff(offsets))[allowed]
    matrix = sparse.coo_matrix((np.ones(len(rows), dtype=np.float32), (rows, columns[allowed])),
                                shape=(len(keep_row), width), dtype=np.float32).tocsr()
    matrix.data.fill(1.)
    if np.any(np.asarray(matrix.sum(axis=1)).ravel()[~keep_row]):
        raise ValueError("A held-out playlist appears in the EASE interactions.")
    return matrix, mapping, vocab


def solve(matrix, n, full_n, ridge, device):
    gram = (matrix.T @ matrix).toarray(order="F")
    gram *= (full_n/n)
    gram.reshape(-1, order="F")[::len(gram)+1] += ridge
    identity = np.eye(len(gram), dtype=np.float32, order="F") if device == "cpu" else None
    if device == "cpu":
        result = linalg.cho_solve(linalg.cho_factor(gram, lower=True, overwrite_a=True, check_finite=False),
                                  identity, overwrite_b=True, check_finite=False)
    else:
        import torch

        with torch.no_grad():
            X = torch.as_tensor(gram, device=device)
            factor = torch.linalg.cholesky(X)
            result = torch.cholesky_inverse(factor).cpu().numpy()
        del X, factor
    diagonal = np.diag(result).copy()
    if np.any(~np.isfinite(diagonal)) or np.any(diagonal <= 0):
        raise ValueError("Regularized Gram inverse has an invalid diagonal.")
    result /= -diagonal[None, :]
    np.fill_diagonal(result, 0.)
    return result


def projected(vocab_ids, seeds, weights):
    values = np.full(len(vocab_ids), np.nan, dtype=np.float32)
    have = vocab_ids >= 0
    if len(seeds) and np.any(have):
        values[have] = weights[np.ix_(seeds, vocab_ids[have])].sum(axis=0)
    return values


def training_data(args, catalog):
    keep = np.flatnonzero(catalog.keep)
    if args.prepared is None:
        matrix, mapping, vocabulary = interactions(catalog, args.vocabulary)
        prefix = load(args.root, "nn/out_v2/p_train_pref10.npy")
        if prefix.ndim != 2 or len(prefix) != matrix.shape[0]:
            raise ValueError("Frozen prefix vectors do not align with raw playlist memberships.")
        centroids, assignments = themes(prefix, keep, args.themes)
    else:
        state = args.prepared / "theme_cache.npz"
        with np.load(state, allow_pickle=False) as saved:
            centroids, assignments = saved["centroids"], saved["assignments"]
            vocabulary = saved["vocabulary"]
        mapping = np.full(len(catalog.track_count), -1, dtype=np.int32)
        mapping[vocabulary] = np.arange(len(vocabulary))
        matrix = sparse.load_npz(args.prepared / "train_binary_memberships.npz").tocsr()
        if (matrix.shape != (len(catalog.keep), args.vocabulary) or centroids.ndim != 2 or len(centroids) != args.themes
                or len(vocabulary) != args.vocabulary or not np.array_equal(np.flatnonzero(assignments >= 0), keep)
                or np.any(np.asarray(matrix.sum(axis=1)).ravel()[catalog.keep == 0])):
            raise ValueError("The EASE checkpoint has a different vocabulary, expert count, or train-only mask.")
    return matrix, mapping, vocabulary, centroids, assignments


def prepare(args):
    start = monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    catalog = Catalog(args.root)
    matrix, _, vocab, centers, membership = training_data(args, catalog)
    for filename, writer in (("train_binary_memberships.npz", lambda stream: sparse.save_npz(stream, matrix, compressed=True)),
                             ("theme_cache.npz", lambda stream: np.savez_compressed(stream, centroids=centers,
                                                                                    assignments=membership, vocabulary=vocab))):
        destination = args.output / filename
        pending = destination.with_suffix(".pending")
        with pending.open("wb") as stream:
            writer(stream)
        pending.replace(destination)
    print(f"Prepared shared vocabulary and {matrix.nnz:,} binary train-only memberships in {monotonic()-start:.1f}s", flush=True)


def build(args, panels, query_file, *, cached=None):
    start = monotonic()
    catalog = Catalog(args.root)
    matrix, mapping, vocabulary, centroids, assignments = training_data(args, catalog)
    keep = np.flatnonzero(catalog.keep)
    queries = load(args.root, query_file)
    if queries.ndim != 2 or queries.shape[1] != centroids.shape[1]:
        raise ValueError("The frozen observed-query vectors do not match local expert centroids.")
    counts = np.bincount(assignments[keep], minlength=args.themes)
    if len(counts) != args.themes or counts.min() < 2500:
        raise ValueError("Local expert has too few train-only playlists or has wrong count.")
    positions = np.concatenate([p.raw["rows"] for p in panels])
    route = normalize(queries[positions].astype(np.float32)) @ centroids.T
    best = np.argsort(-route, axis=1, kind="stable")[:, :2]
    confidence = np.take_along_axis(route, best, axis=1)
    mix = np.exp((confidence-confidence[:, :1])/.15)
    mix /= mix.sum(axis=1, keepdims=True)
    bound = [p.head(i) for p in panels for i in range(len(p.lengths))]
    seeds = [s for p in panels for s in p.seeds]
    available = [np.unique(x[x >= 0]) for x in (mapping[seed] for seed in seeds)]
    scoring = [mapping[ids] for ids, _ in bound]
    eligible = np.array([len(a) > 0 and np.any(b >= 0) for a,b in zip(available, scoring, strict=True)])
    points = np.r_[0, np.cumsum([len(x) for x in scoring])]
    global_weights = solve(matrix, len(keep), len(keep), args.ridge, args.device) if cached is None else cached[0]
    print(f"Fit global EASE with {matrix.nnz:,} train-only memberships in {monotonic()-start:.1f}s", flush=True)
    global_score = np.concatenate([projected(c, s, global_weights) for c,s in zip(scoring, available, strict=True)])
    del global_weights
    local_score = np.zeros(len(global_score), dtype=np.float32)
    local_max = np.full_like(local_score, -np.inf)
    for cluster in range(args.themes):
        train_rows = np.flatnonzero(assignments == cluster)
        local = solve(matrix[train_rows], len(train_rows), len(keep), args.ridge, args.device) if cached is None else cached[cluster+1]
        active, slot = np.nonzero(best == cluster)
        for query, position in zip(active, slot, strict=True):
            a, b = points[query:query+2]
            adjusted = projected(scoring[query], available[query], local)
            local_score[a:b] += np.nan_to_num(adjusted, nan=0.) * mix[query, position]
            np.maximum(local_max[a:b], np.nan_to_num(adjusted, nan=-np.inf), out=local_max[a:b])
        del local
        print(f"Scored local expert {cluster+1}/{args.themes} ({len(train_rows):,} allowed playlists) in {monotonic()-start:.1f}s", flush=True)
    unscored = ~np.isfinite(global_score)
    local_score[unscored] = np.nan
    local_max[unscored] = np.nan
    control = []
    for row, ((ids, margin), seed) in enumerate(zip(bound,seeds,strict=True)):
        count = len(available[row])
        pos = np.arange(len(ids))
        original = (margin-margin[0])/max(float(margin[0]-margin[49]),1e-6)
        artist_seed, album_seed = [entity[seed] for entity in catalog.entity]
        same_artist, same_album = [np.isin(entity[ids], seen[seen>=0]) for entity,seen in zip(catalog.entity,(artist_seed,album_seed),strict=True)]
        variables = (original, np.log1p(pos), 1/(pos+1), np.log1p(catalog.track_count[ids]),
                     same_artist, same_album, np.full(len(pos), count), np.full(len(pos), len(seed)),
                     np.full(len(pos), confidence[row,0]), np.full(len(pos), confidence[row,0]-confidence[row,1]))
        control.append(np.column_stack(variables))
    baseline = np.column_stack((np.concatenate(control), global_score)).astype(np.float32)
    challenger = np.column_stack((baseline, local_score, local_score-global_score, local_max)).astype(np.float32)
    extents = np.r_[0, np.cumsum([len(p.lengths) for p in panels])]
    views = [(baseline[points[lo]:points[hi]], challenger[points[lo]:points[hi]]) for lo,hi in zip(extents[:-1],extents[1:],strict=True)]
    gate = [eligible[lo:hi] for lo,hi in zip(extents[:-1],extents[1:],strict=True)]
    diag = {"train_only_playlist_count": int(len(keep)), "binary_memberships": int(matrix.nnz),
            "local_train_counts": counts.tolist(), "queries_with_scores": [int(x.sum()) for x in gate]}
    return views, gate, diag, (centroids, assignments, vocabulary)


def key(case):
    arm, n, w = case
    return f"{MODELS[arm]}_{n}_{w:.2f}"


def train_experts(args):
    """Fit the independent raw-membership experts before ranking heads are published."""
    start = monotonic()
    catalog = Catalog(args.root)
    csr, _, _, _, membership = training_data(args, catalog)
    total = int(catalog.keep.sum())
    result = [solve(csr, total, total, args.ridge, args.device)]
    print(f"Fitted parent-independent global EASE in {monotonic()-start:.1f}s", flush=True)
    for expert in range(args.themes):
        chosen = np.flatnonzero(membership == expert)
        result.append(solve(csr[chosen], len(chosen), total, args.ridge, args.device))
        print(f"Fitted parent-independent local expert {expert+1}/{args.themes} in {monotonic()-start:.1f}s", flush=True)
    if args.device == "cuda":
        import torch

        torch.cuda.empty_cache()
    return result


def run(args):
    start = monotonic()
    if args.device == "cuda":
        import torch

        torch.set_num_threads(args.threads)
        torch.set_float32_matmul_precision("highest")
        if torch.cuda.mem_get_info()[0] < 52*1024**3:
            raise RuntimeError("Keep 52 GiB free on the shared A100 before local EASE fitting.")
    args.output.mkdir(parents=True, exist_ok=True)
    files = [(args.heads/name, rows) for name,rows in (("development_60000_65000.npz",FIT),
                                                       ("development_70000_80000.npz",DEV),("validation.npz",VAL))]
    cached = train_experts(args) if args.wait_heads and not all(path.is_file() for path, _ in files) else None
    if cached is not None and not all(path.is_file() for path, _ in files):
        print("Coefficients fitted; waiting for the atomically published frozen head files.", flush=True)
        while not all(path.is_file() for path, _ in files):
            sleep(5)
    panels = [Panel(path, rows) for path,rows in files]
    views, gate, diag, state = build(args, panels, "nn/out_v2/q_holdout.npy", cached=cached)
    del cached
    np.savez_compressed(args.output/"local_experts.npz", centroids=state[0], assignments=state[1], vocabulary=state[2])
    models = train(panels[0], views[0], args, model_names=MODELS, rounds=max(TREES))
    options = [(arm,count,weight) for arm in range(2) for count in TREES for weight in WEIGHTS]
    near = load_near(args.root)
    data, _ = evaluate(panels[1],views[1],models,options,near,eligible=gate[1])
    scenario = panels[1].raw["scenario"]
    half = len(DEV)//2
    name = lambda option: str(option) if option == "parent" else key(option)
    dev = {name(option): {"selection":summarize(obs[:half],scenario[:half])["overall"],
                          "confirmation":summarize(obs[half:],scenario[half:])["overall"]} for option,obs in data.items()}
    winner = [max((x for x in options if x[0]==a),key=lambda x:(dev[key(x)]["selection"]["score"],-x[2],-x[1])) for a in range(2)]
    matched = (0,*winner[1][1:])
    qualified = all(dev[key(winner[1])][fold]["score"]>max(dev["parent"][fold]["score"],dev[key(matched)][fold]["score"])
                    for fold in ("selection","confirmation"))
    global_pass = all(dev[key(winner[0])][fold]["score"]>dev["parent"][fold]["score"] for fold in ("selection","confirmation"))
    fixed = tuple(dict.fromkeys((*winner,matched)))
    metrics,ranks = evaluate(panels[2],views[2],models,fixed,near,capture=True,eligible=gate[2])
    sc = panels[2].raw["scenario"]
    validation = {name(option):summarize(obs,sc) for option,obs in metrics.items()}
    original = validation["parent"]["overall"]["score"]
    if abs(original-args.reference)>1e-10:
        raise ValueError(f"Expected {args.reference:.12f}, replayed {original:.12f}.")
    final = lambda option: validation[key(option)]["overall"]["score"]
    report = {"training":diag,"vocabulary":args.vocabulary,"themes":args.themes,"ridge":args.ridge,
              "model_device":args.device,"fit":[60000,65000],"selection":[70000,75000],"confirmation":[75000,80000],
              "validation_rows":[0,10000],"development":dev,"validation":validation,"selected":key(winner[1]),
              "matched_control":key(matched),"global_selected":key(winner[0]),
              "eligible_local":bool(qualified and final(winner[1])>max(original,final(matched),final(winner[0]))),
              "eligible_global":bool(global_pass and final(winner[0])>original),"seconds":monotonic()-start}
    np.savez_compressed(args.output/"validation_top50.npz",rows=VAL,parent=ranks["parent"],
                        names=np.asarray([key(option) for option in fixed]),predictions=np.stack([ranks[x] for x in fixed]))
    (args.output/"metrics.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({name:r["overall"] for name,r in validation.items()}),flush=True)


def export(args):
    import pyarrow.parquet as pq
    import xgboost as xgb

    from replay_v3t3 import load_seed_arrays, valid_id
    from scenario_union import write_submission

    report = json.loads((args.output/"metrics.json").read_text(encoding="utf-8"))
    options = [(0,report["global_selected"])] if report["eligible_global"] else []
    if report["eligible_local"]:
        options.append((1,report["selected"]))
    if not options:
        raise ValueError("No EASE arm qualified on independent folds and fixed validation.")
    if args.submission.exists() or args.recipe.exists():
        raise FileExistsError("Export to new submission and recipe paths.")
    arm, choice = max(options,key=lambda x: report["validation"][x[1]]["overall"]["score"])
    if (args.vocabulary,args.themes,args.ridge)!=(report["vocabulary"],report["themes"],report["ridge"]):
        raise ValueError("The EASE export settings differ from the validated experiment.")
    tree,weight = choice.rsplit("_",2)[1:]
    tree,weight = int(tree),float(weight)
    panel = Panel(args.heads/"test.npz",np.arange(7000),labelled=False)
    if args.device == "cuda":
        import torch

        torch.set_num_threads(args.threads)
        torch.set_float32_matmul_precision("highest")
        if torch.cuda.mem_get_info()[0] < 52*1024**3:
            raise RuntimeError("Keep 52 GiB free on the shared A100 before EASE test generation.")
    view,gate,_,_ = build(args,[panel],"nn/out_v2/q_test.npy")
    path = args.output/f"{MODELS[arm]}.ubj"
    model = xgb.Booster(model_file=str(path),params={"device":"cpu","nthread":args.threads})
    scores = model.inplace_predict(view[0][arm],iteration_range=(0,tree))
    ptr = np.r_[0,np.cumsum(panel.lengths)]
    near = load_near(args.root)
    ranked = np.empty((len(panel.frozen),50),dtype=np.int32)
    for i in range(len(ranked)):
        ordinary = ranking(near,panel,i)
        if not np.array_equal(ordinary,panel.raw["final_ids"][i]):
            raise ValueError(f"Frozen test head failed to replay at row {i}.")
        ranked[i] = ranking(near,panel,i,scores[ptr[i]:ptr[i+1]],weight) if gate[0][i] else ordinary
    proc = args.root/"proc"
    catalog = pq.ParquetFile(proc/"track_ids.parquet")
    offsets,seeds = load_seed_arrays(proc,catalog.metadata.num_rows)
    playlists = pq.read_table(proc/"test_meta.parquet",columns=["playlist_id"])["playlist_id"].to_pylist()
    if (playlists!=panel.raw["playlist_ids"].tolist() or not all(map(valid_id,playlists))
            or not np.array_equal(offsets,panel.raw["seed_ptr"]) or not np.array_equal(seeds,panel.raw["seed_idx"])):
        raise ValueError("Official IDs or visible tracks differ from the frozen test head.")
    owner = SimpleNamespace(masks={"seed_ptr":offsets,"seed_idx":seeds})
    digest = write_submission(args.root,args.submission,owner,catalog,playlists,ranked)
    recipe = {"selected":choice,"trees":tree,"weight":weight,"native_weight":1-weight,
              "vocabulary":args.vocabulary,"themes":args.themes,"ridge":args.ridge,
              "fit":report["fit"],"selection":report["selection"],"confirmation":report["confirmation"],
              "validation":report["validation"][choice]["overall"],"parent":report["validation"]["parent"]["overall"],
              "model_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"submission_sha256":digest}
    args.recipe.parent.mkdir(parents=True,exist_ok=True)
    args.recipe.write_text(json.dumps(recipe,indent=2)+"\n",encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.home()/"dz")
    parser.add_argument("--heads",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--reference",type=float,default=ARCHIVE_SCORE)
    parser.add_argument("--vocabulary",type=int,default=8000)
    parser.add_argument("--themes",type=int,default=8)
    parser.add_argument("--ridge",type=float,default=4000.)
    parser.add_argument("--threads",type=int,choices=(1,2),default=2)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--prepared",type=Path)
    parser.add_argument("--prepare-only",action="store_true")
    parser.add_argument("--wait-heads",action="store_true",help="Fit experts first if the shared head files are not yet published.")
    parser.add_argument("--submission",type=Path)
    parser.add_argument("--recipe",type=Path)
    args = parser.parse_args()
    if not 500<=args.vocabulary<=10000 or not 2<=args.themes<=10 or args.ridge<=0:
        parser.error("Use 500–10,000 items, 2–10 experts, and positive regularization.")
    if args.prepare_only and args.prepared:
        parser.error("Prepare-only must use raw train-only memberships.")
    if not args.prepare_only and args.heads is None:
        parser.error("Comparative evaluation requires exact frozen head files.")
    if bool(args.submission)!=bool(args.recipe):
        parser.error("Specify both --submission and --recipe.")
    if args.prepare_only:
        prepare(args)
    elif args.submission:
        export(args)
    else:
        run(args)


if __name__=="__main__":
    main()
