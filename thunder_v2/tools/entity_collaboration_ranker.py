"""Test train-only artist and album co-list evidence on immutable candidate heads."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import xgboost as xgb

from export_interest_union import load_near
from tail_ceiling import DISCOUNT, IDEAL, load, summarize


FIT = np.arange(60_000, 65_000)
DEV = np.arange(70_000, 80_000)
VAL = np.arange(10_000)
ARCHIVE_SCORE = .22753985597808288
CAP = 768
TREES = (36, 72)
BLENDS = (.05, .12, .25, .45)
MODELS = ("popularity_same_entity", "artist_album_cf")


class Panel:
    def __init__(self, path, expected, *, labelled=True):
        with np.load(path, allow_pickle=False) as a:
            self.raw = {key: a[key] for key in a.files}
        if not np.array_equal(self.raw["rows"], expected):
            raise ValueError(f"Wrong frozen query order in {path}.")
        self.lengths = self.raw["lengths"]
        self.seeds = [self.raw["seed_idx"][lo:hi] for lo, hi in zip(self.raw["seed_ptr"][:-1], self.raw["seed_ptr"][1:], strict=True)]
        if labelled:
            self.hidden = [np.unique(self.raw["hid_idx"][lo:hi]) for lo, hi in zip(self.raw["hid_ptr"][:-1], self.raw["hid_ptr"][1:], strict=True)]
        self.frozen = self.raw["ids"]
        self.scores = self.raw["scores"]
        if self.frozen.shape != self.scores.shape or len(self.frozen) != len(expected) or len(self.seeds) != len(expected) or np.any(self.lengths < 50):
            raise ValueError("The saved proposal heads do not align with the playlist rows.")

    def head(self, row):
        stop = self.lengths[row]
        return self.frozen[row, :stop], self.scores[row, :stop]

    def sparse(self, row):
        return self.raw["near_ids"][row], self.raw["near_scores"][row], float(self.raw["near_weights"][row])


class Catalog:
    def __init__(self, root):
        self.entity = [np.asarray(load(root, f"proc/track_{kind}.npy"), dtype=np.int32, order="C")
                       for kind in ("artist", "album")]
        self.poprank = load(root, "proc/track_poprank.npy")
        with load(root, "feat/item_stats.npz") as a:
            self.track_count = a["cnt"].astype(np.float32)
        if any(len(table) != len(self.track_count) for table in [*self.entity, self.poprank]):
            raise ValueError("The item and entity catalog mappings differ.")
        self.play_ptr = np.asarray(load(root, "proc/train_indptr.npy"), dtype=np.int64, order="C")
        self.play_idx = np.asarray(load(root, "proc/train_indices.npy"), dtype=np.int32, order="C")
        with load(root, "proc/holdout.npz") as a:
            off = a["pl"]
        if (self.play_ptr[0] or self.play_ptr[-1] != len(self.play_idx) or len(self.play_idx) >= np.iinfo(np.int32).max
                or np.any(np.diff(self.play_ptr) < 0) or np.any(self.play_idx < 0) or np.any(self.play_idx >= len(self.track_count))
                or np.any(off < 0) or np.any(off >= len(self.play_ptr)-1)):
            raise ValueError("Malformed training CSR or held-out playlist mapping.")
        self.keep = np.ones(len(self.play_ptr)-1, dtype=np.uint8)
        self.keep[off] = 0
        if int(self.keep.sum()) != len(self.keep)-len(off):
            raise ValueError("Held-out playlist rows must be unique.")


def distinct(values):
    return np.asarray(list(dict.fromkeys(int(x) for x in values if x >= 0)), dtype=np.int32)


def pair_rows(catalog, entities, candidates, seeds, library, threads):
    sources = [distinct(entities[tracks]) for tracks in seeds]
    seed_ptr = np.r_[0, np.cumsum([len(items) for items in sources])].astype(np.int64)
    tags = np.concatenate(sources)
    group = np.full(candidates.shape, -1, dtype=np.int32)
    mask = candidates >= 0
    group[mask] = entities[candidates[mask]]
    count = int(entities.max(initial=-1))+1
    degrees = np.zeros(count, dtype=np.int32)
    samples = np.zeros(len(tags), dtype=np.int32)
    observed = np.zeros((len(tags), candidates.shape[1]), dtype=np.uint16)
    function = ctypes.CDLL(str(library.resolve())).entity_pairs
    nd = lambda dtype: np.ctypeslib.ndpointer(dtype, flags="C_CONTIGUOUS")
    function.argtypes = [ctypes.c_int]*6 + [nd(dtype) for dtype in (np.int64, np.int32, np.uint8, np.int32,
                                                                 np.int64, np.int32, np.int32, np.int32, np.int32, np.uint16)]
    function.restype = ctypes.c_int
    trained = function(threads, count, len(catalog.keep), len(seeds), candidates.shape[1], CAP,
                       catalog.play_ptr, catalog.play_idx, catalog.keep, entities, seed_ptr, tags, group, degrees, samples, observed)
    if trained != int(catalog.keep.sum()):
        raise ValueError("The graph did not exclude the expected held-out playlists.")
    return group, seed_ptr, tags, degrees, samples, observed, trained


def association(group, sources, counts, samples, degrees, trained):
    result = np.full((len(group), 7), np.nan, dtype=np.float32)
    if not len(sources):
        return result
    supported = (sources[:, None] != group) & (group >= 0) & (samples[:, None] > 0)
    any_signal = supported.any(axis=0)
    frequency = (degrees[group.clip(min=0)].astype(np.float64) + .25) / (trained + .25)
    prior = 28 * frequency
    adjusted = np.log1p(counts / prior) - np.log1p(samples[:, None] / 28)
    sure = adjusted * counts / (counts + 3.)
    denom = supported.sum(axis=0).clip(min=1)
    result[any_signal, 0] = np.max(np.where(supported, sure, -np.inf), axis=0)[any_signal]
    result[any_signal, 1] = np.sum(np.where(supported, sure, 0), axis=0)[any_signal] / denom[any_signal]
    result[any_signal, 2] = np.max(np.where(supported, adjusted, -np.inf), axis=0)[any_signal]
    result[supported[-1], 3] = sure[-1, supported[-1]]
    result[any_signal, 4] = np.log1p(np.where(supported, counts, 0).max(axis=0))[any_signal]
    result[any_signal, 5] = (((counts > 0) & supported).sum(axis=0) / denom)[any_signal]
    result[any_signal, 6] = (np.sum(np.where(supported, adjusted, 0), axis=0) / denom)[any_signal]
    return result


def features(catalog, panels, args):
    start = monotonic()
    offsets = np.r_[0, np.cumsum([len(panel.frozen) for panel in panels])]
    width = max(panel.frozen.shape[1] for panel in panels)
    tracks = np.full((int(offsets[-1]), width), -1, dtype=np.int32)
    lengths = np.concatenate([panel.lengths for panel in panels])
    seeds = [seed for panel in panels for seed in panel.seeds]
    for pane, a, b in zip(panels, offsets[:-1], offsets[1:], strict=True):
        tracks[a:b, :pane.frozen.shape[1]] = pane.frozen
    indices = np.r_[0, np.cumsum(lengths)]
    blocks = []
    stats = []
    for kind, entities in zip(("artist", "album"), catalog.entity, strict=True):
        group, ptr, tags, degrees, samples, observed, trained = pair_rows(catalog, entities, tracks, seeds, args.library, args.threads)
        pair = np.full((int(indices[-1]), 7), np.nan, dtype=np.float32)
        control = np.zeros((int(indices[-1]), 5), dtype=np.float32)
        active = 0
        supported_pairs = 0
        for i, (lo, hi, a, b, length) in enumerate(zip(ptr[:-1], ptr[1:], indices[:-1], indices[1:], lengths, strict=True)):
            candidates = group[i, :length]
            visible = entities[seeds[i]]
            valid = candidates >= 0
            control[a:b, 0] = np.log1p(np.where(valid, degrees[candidates.clip(min=0)], 0))
            control[a:b, 1] = valid
            if len(visible):
                common = (candidates[:, None] == visible) & valid[:, None]
                control[a:b, 2] = common.sum(axis=1)
                control[a:b, 3] = common[:, -1]
                control[a:b, 4] = len(tags[lo:hi]) / len(visible)
            counts = observed[lo:hi, :length]
            pair[a:b] = association(candidates, tags[lo:hi], counts, samples[lo:hi], degrees, trained)
            active += int(np.isfinite(pair[a:b, 0]).any())
            supported_pairs += int((counts > 0).sum())
        stats.append({"entity": kind, "groups": len(degrees), "fit_playlists": trained,
                      "requested_pairs_before_candidate_group_duplicates": len(tags) * width,
                      "observed_cross_entity_pairs": supported_pairs, "queries_with_cross_entity_evidence": active})
        del observed, group
        blocks.append((control, pair))
        print(f"Computed train-only {kind} pair features after {monotonic()-start:.1f}s", flush=True)
    context = []
    for pane in panels:
        for i in range(len(pane.frozen)):
            ids, scores = pane.head(i)
            order = np.arange(len(ids))
            range_at50 = max(float(scores[0]-scores[49]), 1e-6)
            logits = ((scores-scores[0])/range_at50).astype(np.float32)
            context.append(np.column_stack((logits, np.log1p(order), 1/(order+1), np.log1p(catalog.track_count[ids]),
                                            np.log1p(catalog.poprank[ids]), np.full(len(ids), pane.raw["scenario"][i]),
                                            np.full(len(ids), len(pane.seeds[i])))))
    basic = np.column_stack((np.concatenate(context), *(control for control, _ in blocks))).astype(np.float32)
    combined = np.column_stack((basic, *(association for _, association in blocks))).astype(np.float32)
    pane_views = [(basic[indices[a]:indices[b]], combined[indices[a]:indices[b]]) for a, b in zip(offsets[:-1], offsets[1:], strict=True)]
    return pane_views, stats


def train(panel, inputs, args, *, model_names=MODELS, rounds=max(TREES)):
    n = len(panel.lengths)
    y = np.concatenate([np.isin(panel.head(i)[0], panel.hidden[i]) for i in range(n)])
    hidden = np.asarray([len(h) for h in panel.hidden])
    weights = np.clip((35/hidden)**.35, .35, 2.7)
    qid = np.repeat(np.arange(n, dtype=np.int32), panel.lengths)
    params = dict(tree_method="hist", objective="rank:ndcg", nthread=args.threads, eta=.075, max_depth=4,
                  min_child_weight=22, max_bin=64, reg_lambda=10., subsample=.88, colsample_bytree=.85,
                  lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=30, seed=3134)
    models = []
    for name, X in zip(model_names, inputs, strict=True):
        matrix = xgb.QuantileDMatrix(X, label=y, qid=qid, weight=weights, max_bin=64, nthread=args.threads)
        model = xgb.train(params, matrix, num_boost_round=rounds)
        model.save_model(args.output / f"{name}.ubj")
        models.append(model)
        print(f"Fit {name} with {matrix.num_row():,} rows and {matrix.num_col()} features", flush=True)
    return models


def key(value):
    arm, trees, blend = value
    return f"{MODELS[arm]}_{trees}_{blend:.2f}"


def position_score(values):
    head = np.sort(values)[-50:]
    return (values-float(head.min())) / max(float(np.ptp(head)), 1e-6)


def ranking(near, panel, i, predicted=None, weight=0.):
    ids, scores = panel.head(i)
    extra, extra_scores, sparse = panel.sparse(i)
    if predicted is not None and weight:
        score = (1-weight)*position_score(scores) + weight*position_score(predicted)
        order = np.argsort(-score, kind="stable")
        ids, scores = ids[order], score[order]
    return near.rank_candidates(ids, scores, extra, extra_scores, [sparse])[0] if sparse else ids[:50]


def evaluate(panel, inputs, models, choices, near, capture=False, eligible=None):
    ptr = np.r_[0, np.cumsum(panel.lengths)]
    outputs = {}
    for arm, predictor in enumerate(models):
        for trees in {item[1] for item in choices if item[0] == arm}:
            outputs[arm, trees] = predictor.inplace_predict(inputs[arm], iteration_range=(0, trees))
    n = len(panel.frozen)
    scores = {item: np.empty((n, 2), dtype=np.float64) for item in ("parent", *choices)}
    rankings = {item: np.empty((n, 50), dtype=np.int32) for item in ("parent", *choices)} if capture else {}
    for i, truth in enumerate(panel.hidden):
        base = ranking(near, panel, i)
        if not np.array_equal(base, panel.raw["final_ids"][i]):
            raise ValueError(f"Unmodified parent replay differs on query {panel.raw['rows'][i]}.")
        for option in ("parent", *choices):
            if option == "parent" or (eligible is not None and not eligible[i]):
                final = base
            else:
                arm, trees, weight = option
                final = ranking(near, panel, i, outputs[arm, trees][ptr[i]:ptr[i+1]], weight)
            hit = np.isin(final, truth)
            scores[option][i] = (hit @ DISCOUNT / IDEAL[min(len(truth), 50)], hit.sum()/len(truth))
            if capture:
                rankings[option][i] = final
    return scores, rankings


def run(args):
    start = monotonic()
    near = load_near(args.root)
    args.output.mkdir(parents=True, exist_ok=True)
    panels = [Panel(args.heads / name, rows) for name, rows in (("development_60000_65000.npz", FIT),
                                                               ("development_70000_80000.npz", DEV), ("validation.npz", VAL))]
    tables, counts = features(Catalog(args.root), panels, args)
    models = train(panels[0], tables[0], args)
    options = tuple((arm, trees, blend) for arm in range(2) for trees in TREES for blend in BLENDS)
    values, _ = evaluate(panels[1], tables[1], models, options, near)
    d = panels[1].raw["scenario"]
    half = len(d)//2
    title = lambda item: item if item == "parent" else key(item)
    dev = {title(item): {"selection": summarize(metrics[:half], d[:half])["overall"],
                         "confirmation": summarize(metrics[half:], d[half:])["overall"]} for item, metrics in values.items()}
    first = max((item for item in options if item[0] == 0), key=lambda item: dev[key(item)]["selection"]["score"])
    selected = max((item for item in options if item[0] == 1), key=lambda item: dev[key(item)]["selection"]["score"])
    paired = (0, *selected[1:])
    control_pass = all(dev[key(first)][half]["score"] > dev["parent"][half]["score"] for half in ("selection", "confirmation"))
    graph_pass = all(dev[key(selected)][half]["score"] > max(dev["parent"][half]["score"], dev[key(paired)][half]["score"])
                     for half in ("selection", "confirmation"))
    print(f"Selected control {key(first)} (qualifies {control_pass}) and association {key(selected)} (qualifies {graph_pass})", flush=True)
    fixed = tuple(dict.fromkeys((first, paired, selected)))
    measurements, rankings = evaluate(panels[2], tables[2], models, fixed, near, capture=True)
    report = {title(item): summarize(scores, panels[2].raw["scenario"]) for item, scores in measurements.items()}
    baseline = report["parent"]["overall"]["score"]
    if abs(baseline-args.reference) > 1e-10:
        raise ValueError(f"Inconsistent parent result {baseline:.12f} vs {args.reference:.12f}.")
    expected = report[key(selected)]["overall"]["score"]
    promotion = graph_pass and expected > max(baseline, report[key(paired)]["overall"]["score"], report[key(first)]["overall"]["score"])
    control_promotion = control_pass and report[key(first)]["overall"]["score"] > baseline
    result = {"fit": [60000,65000], "selection": [70000,75000], "confirmation": [75000,80000], "validation_rows": [0,10000],
              "candidate_budget_preserved": True, "coverage": counts, "development": dev, "validation": report,
              "selected": key(selected), "matched": key(paired), "control": key(first),
              "eligible_association": bool(promotion), "eligible_control": bool(control_promotion), "seconds": monotonic()-start}
    np.savez_compressed(args.output / "validation_top50.npz", rows=VAL, parent=rankings["parent"],
                        names=np.asarray([key(item) for item in fixed]), predictions=np.stack([rankings[item] for item in fixed]))
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({item: scores["overall"] for item, scores in report.items()}), flush=True)


def export(args):
    import pyarrow.parquet as pq

    from replay_v3t3 import load_seed_arrays, valid_id
    from scenario_union import write_submission

    report = json.loads((args.output / "metrics.json").read_text(encoding="utf-8"))
    candidates = [(0, report["control"])] if report["eligible_control"] else []
    if report["eligible_association"]:
        candidates.append((1, report["selected"]))
    if not candidates:
        raise ValueError("Neither model improved on both independent development halves and fixed validation.")
    if args.submission.exists() or args.recipe.exists():
        raise FileExistsError("Choose new paths for the submission and recipe.")
    arm, selected = max(candidates, key=lambda item: report["validation"][item[1]]["overall"]["score"])
    tree, weight = selected.rsplit("_", 2)[1:]
    tree, weight = int(tree), float(weight)
    panel = Panel(args.heads / "test.npz", np.arange(7000), labelled=False)
    table, _ = features(Catalog(args.root), [panel], args)
    model_path = args.output / f"{MODELS[arm]}.ubj"
    model = xgb.Booster(model_file=str(model_path), params={"device":"cpu", "nthread": args.threads})
    scores = model.inplace_predict(table[0][arm], iteration_range=(0, tree))
    ptr = np.r_[0, np.cumsum(panel.lengths)]
    near = load_near(args.root)
    ranked = np.empty((len(panel.frozen), 50), dtype=np.int32)
    for i in range(len(ranked)):
        if not np.array_equal(ranking(near, panel, i), panel.raw["final_ids"][i]):
            raise ValueError(f"Frozen test head failed to reproduce row {i}.")
        ranked[i] = ranking(near, panel, i, scores[ptr[i]:ptr[i+1]], weight)
    proc = args.root / "proc"
    track_catalog = pq.ParquetFile(proc / "track_ids.parquet")
    offsets, seeds = load_seed_arrays(proc, track_catalog.metadata.num_rows)
    playlists = pq.read_table(proc / "test_meta.parquet", columns=["playlist_id"])["playlist_id"].to_pylist()
    if (playlists != panel.raw["playlist_ids"].tolist() or not all(map(valid_id, playlists))
            or not np.array_equal(offsets, panel.raw["seed_ptr"]) or not np.array_equal(seeds, panel.raw["seed_idx"])):
        raise ValueError("Official test playlist and visible seed mappings differ from the frozen head.")
    store = SimpleNamespace(masks={"seed_ptr": offsets, "seed_idx": seeds})
    digest = write_submission(args.root, args.submission, store, track_catalog, playlists, ranked)
    recipe = {"selected": selected, "trees": tree, "weight": weight, "parent_weight": 1-weight,
              "candidate_source": "exact frozen head and sparse action", "fit": report["fit"], "selection": report["selection"],
              "confirmation": report["confirmation"], "validation_rows": report["validation_rows"], "posting_cap": CAP,
              "probability_prior": 28, "positive_support_shrinkage": 3,
              "validation": report["validation"][selected]["overall"], "parent": report["validation"]["parent"]["overall"],
              "checkpoint_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(), "submission_sha256": digest}
    args.recipe.parent.mkdir(parents=True, exist_ok=True)
    args.recipe.write_text(json.dumps(recipe, indent=2)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home()/"dz")
    parser.add_argument("--heads", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=float, default=ARCHIVE_SCORE)
    parser.add_argument("--threads", type=int, choices=(1,2), default=2)
    parser.add_argument("--submission", type=Path)
    parser.add_argument("--recipe", type=Path)
    args = parser.parse_args()
    if bool(args.submission) != bool(args.recipe):
        parser.error("Specify both --submission and --recipe to export a verified improvement.")
    if args.submission:
        export(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
