"""Test observable-input density-ratio weighting on full ranking groups."""

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from bag_wider_interest import prepare
from cache_interest_width_heads import digest, update_manifest
from compare_masked_inputs import FIELDS, SCENARIOS, values
from train_dart_interest import CatalogStore, Predictor, compare, publish
from train_harmonic_lambdamart import FIT_WINDOWS
from train_neural_union import HEAD, canonical
from tail_ceiling import WEIGHTS
from train_union_scale import WIDE_WIDTHS


ARMS = ("uniform", "permuted", "importance")
SEED = 67143
FOLDS = 5
SHRINK = .5
CLIP = (.5, 2.)
TITLE_SCENARIOS = (0, 1, 4, 5)
EXTRA = ("title_ascii_fraction", "title_digit_fraction", "title_symbol_fraction")


class AlignedCatalogStore(CatalogStore):
    def __init__(self, root, limit, *, residual):
        super().__init__(root, limit)
        self.residual = residual

    def base(self, row, ranked, seeds, original):
        if not original and row in self.residual:
            ids, scores = self.residual[row]
            allowed = (ids >= 0) & (ids < self.catalog_limit)
            return canonical(ids[allowed], scores[allowed], seeds, HEAD)
        return super().base(row, ranked, seeds, original)


def residual_margins(path):
    if path is None:
        return {}
    with np.load(path, allow_pickle=False) as data:
        rows, ids, scores = data["rows"], data["ids"], data["scores"]
    if not np.array_equal(rows, np.arange(60_000, 65_000)) or ids.shape != scores.shape or len(ids) != len(rows):
        raise ValueError("Aligned development residuals must cover exactly 60,000 through 64,999.")
    return {int(k): (p, s) for k, p, s in zip(rows, ids, scores, strict=True)}


def title_column(path):
    schema = pq.ParquetFile(path).schema_arrow
    dtype = schema.field("title").type
    if not (pa.types.is_string(dtype) or pa.types.is_large_string(dtype)):
        raise ValueError(f"Expected a real observed title column in {path.name}.")
    return pq.read_table(path, columns=["title"])["title"].to_pylist(), str(dtype)


def title_shape(names, scene, rows):
    out = np.full((len(rows), len(EXTRA)), np.nan)
    for i, row in enumerate(rows):
        if scene[row] not in TITLE_SCENARIOS:
            continue
        title = names[row] or ""
        length = max(1, len(title))
        out[i] = [sum(ch.isascii() for ch in title) / length, sum(ch.isdecimal() for ch in title) / length,
                  sum(not ch.isalnum() and not ch.isspace() for ch in title) / length]
    return out


def observable_inputs(args, rows):
    proc = args.root / "proc"
    all_names, train_type = title_column(proc / "train_meta.parquet")
    official_titles, test_type = title_column(proc / "test_meta.parquet")
    with np.load(proc / "holdout.npz", allow_pickle=False) as file:
        masked = {name: file[name] for name in ("pl", "scenario", "seed_ptr", "seed_idx")}
    with np.load(args.heads / "test.npz", allow_pickle=False) as file:
        official = {name: file[name] for name in ("rows", "scenario", "seed_ptr", "seed_idx")}
    hold_titles = [all_names[i] for i in masked["pl"]]
    exclude = np.ones(len(all_names), dtype=bool)
    exclude[masked["pl"]] = False
    counts = Counter(all_names[i] for i in np.flatnonzero(exclude))
    if not np.array_equal(official["rows"], np.arange(7_000)) or len(official_titles) != 7_000:
        raise ValueError("Official query order and observed titles do not align.")
    has_title = np.isin(official["scenario"], TITLE_SCENARIOS)
    if not np.array_equal(has_title, np.array([v is not None for v in official_titles])):
        raise ValueError("Actual test title availability does not match the declared six scenarios.")
    for bank in (masked, official):
        if not np.array_equal(np.diff(bank["seed_ptr"]), np.array((0, 1, 5, 10, 10, 25))[bank["scenario"]]):
            raise ValueError("Visible seed lengths do not match the scenario mask.")

    def load(name):
        return np.load(proc / f"{name}.npy", mmap_mode="r", allow_pickle=False)

    with np.load(args.root / "feat/item_stats.npz", allow_pickle=False) as item:
        tracks = (item["cnt"], load("track_artist"), load("track_album"), load("collab_i8"),
                  load("collab_scale") > 0, load("audio_has"))
        if any(len(field) != len(tracks[0]) for field in tracks):
            raise ValueError("Track metadata tables do not share the visible catalog index.")
        for bank in (masked, official):
            if bank["seed_idx"].min() < 0 or bank["seed_idx"].max() >= len(tracks[0]):
                raise ValueError("A visible track has no legal metadata lookup slot.")
        train = values(args.root, masked, rows, hold_titles, counts, tracks)
        test = values(args.root, official, official["rows"], official_titles, counts, tracks)
    train = np.column_stack((train, title_shape(hold_titles, masked["scenario"], rows)))
    test = np.column_stack((test, title_shape(official_titles, official["scenario"], official["rows"])))
    details = {"train_title_type": train_type, "official_title_type": test_type, "official_rows": 7000,
               "official_valid_title_count": int(has_title.sum()),
               "test_input_columns": ["title", "visible seed sequence", "scenario"],
               "common_lookup_columns": ["training occurrence count", "artist", "album", "collaborative embedding", "audio coverage"]}
    return train, masked["scenario"][rows], test, official["scenario"], details


def effective_size(weights):
    return float(weights.sum() ** 2 / np.sum(np.square(weights)))


def crossfit(train, train_scope, test, test_scope):
    rng = np.random.default_rng(SEED + 3)
    imp = np.ones(len(train), dtype=np.float64)
    shuffled = np.ones_like(imp)
    fields = np.asarray((*FIELDS, *EXTRA))
    summary = {}
    for scenario, name in enumerate(SCENARIOS):
        source = np.flatnonzero(train_scope == scenario)
        target = np.flatnonzero(test_scope == scenario)
        a, b = train[source], test[target]
        eligible = np.isfinite(a).any(axis=0) & np.isfinite(b).any(axis=0)
        if not eligible.any() or min(len(a), len(b)) < FOLDS:
            raise ValueError(f"Insufficient common observable input in scenario {name}.")
        frame = np.concatenate((a, b), axis=0)[:, eligible]
        label = np.r_[np.zeros(len(a), dtype=np.uint8), np.ones(len(b), dtype=np.uint8)]
        propensity = np.empty(len(label), dtype=np.float64)
        odds = np.empty_like(propensity)
        fold_auc = []
        for tr, va in StratifiedKFold(FOLDS, shuffle=True, random_state=SEED + scenario).split(frame, label):
            model = HistGradientBoostingClassifier(max_iter=60, max_leaf_nodes=7, min_samples_leaf=50,
                                                  l2_regularization=5., random_state=SEED)
            with threadpool_limits(limits=1):
                model.fit(frame[tr], label[tr])
                p = model.predict_proba(frame[va])[:, 1]
            propensity[va] = p
            p_bounded = p.clip(.001, .999)
            fit_positive = int(label[tr].sum())
            odds[va] = p_bounded / (1 - p_bounded) * (len(tr) - fit_positive) / fit_positive
            fold_auc.append(roc_auc_score(label[va], p))
        raw = odds[:len(source)]
        regularized = (1 - SHRINK) + SHRINK * np.clip(raw, *CLIP)
        regularized /= regularized.mean()
        imp[source], shuffled[source] = regularized, rng.permutation(regularized)
        summary[name] = {"train": len(source), "official": len(target), "heldout_domain_auc": float(roc_auc_score(label, propensity)),
                         "fold_aucs": fold_auc, "heldout_domain_brier": float(brier_score_loss(label, propensity)),
                         "raw_ratio_quantiles": np.quantile(raw, [.0, .05, .5, .95, 1.]).tolist(),
                         "effective_ratio_range": [regularized.min(), regularized.max()],
                         "raw_ess": effective_size(raw), "effective_ess": effective_size(regularized),
                         "effective_ess_fraction": effective_size(regularized) / len(source),
                         "common_features": fields[eligible].tolist(),
                         "observable_test_coverage": dict(zip(fields.tolist(), np.isfinite(b).mean(axis=0).tolist(), strict=True))}
        print(f"{name} domain AUC {summary[name]['heldout_domain_auc']:.4f}, importance ESS {summary[name]['effective_ess_fraction']:.3%}", flush=True)
    return imp, shuffled, summary


def fit(args):
    start = monotonic()
    pool = np.concatenate([np.arange(a, b) for a, b in FIT_WINDOWS])
    rows = np.sort(np.random.default_rng(SEED).choice(pool, args.fit, replace=False))
    train, train_scope, official, test_scope, schema = observable_inputs(args, rows)
    reweight, shuffled, evidence = crossfit(train, train_scope, official, test_scope)
    seen = np.bincount(train_scope, minlength=6)
    uniform = (WEIGHTS / seen)[train_scope] * len(train_scope)
    schemes = {"uniform": uniform, "permuted": uniform * shuffled, "importance": uniform * reweight}
    for code in range(6):
        local = train_scope == code
        np.testing.assert_allclose(np.sort(schemes["importance"][local]), np.sort(schemes["permuted"][local]))
        np.testing.assert_allclose(schemes["importance"][local].sum(), uniform[local].sum())
    weights_file = args.output / "domain_weights.npz"
    np.savez_compressed(weights_file, rows=rows, observed_scenario=train_scope, density_ratio=reweight, permuted_ratio=shuffled)
    report = {"domain_only_input_fields": [*FIELDS, *EXTRA], "metadata_audit": schema, "domain": evidence,
              "train_windows": FIT_WINDOWS, "domain_folds": FOLDS, "seed": SEED, "queries": len(rows), "rounds": args.rounds,
              "ratio_clip": CLIP, "ratio_shrinkage": SHRINK, "catalog_limit": args.catalog_limit,
              "domain_weights_sha256": digest(weights_file), "matched_controls": "Equal weight within each scenario, exact permutation and cross-fitted observable importance.",
              "estimator": "Out-of-fold logistic odds with the domain class prior restored, then clipped and shrunk toward one."}
    update_manifest(args.output / "domain_metrics.json", report)
    store = CatalogStore(args.root, args.catalog_limit)
    features, labels, group = prepare(store, rows)
    quant = xgb.QuantileDMatrix(features, label=labels, qid=group, weight=uniform, max_bin=96, nthread=args.threads)
    del features, labels, group
    settings = dict(booster="gbtree", tree_method="hist", device=args.device, objective="rank:ndcg", eta=.065,
                    max_depth=6, max_bin=96, min_child_weight=40, reg_lambda=7., subsample=.88, colsample_bytree=.84,
                    nthread=args.threads, lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=50, seed=SEED)
    for name, values in schemes.items():
        quant.set_weight(values)
        model = xgb.train(settings, quant, num_boost_round=args.rounds)
        model.set_param({"device": "cpu", "nthread": args.threads})
        model.save_model(args.output / f"{name}.ubj")
        print(f"Saved {name} after {monotonic() - start:.0f}s", flush=True)
    report.update(tree_settings=settings, features=52, candidate_rows=quant.num_row(), widths=WIDE_WIDTHS,
                  fit_seconds=monotonic() - start, xgboost_version=xgb.__version__)
    update_manifest(args.output / "training.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "compare", "publish"))
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--heads", type=Path, required=True)
    parser.add_argument("--parent-score", type=float, required=True)
    parser.add_argument("--residual-source", type=Path, required=True)
    parser.add_argument("--catalog-limit", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--successor", type=Path)
    parser.add_argument("--fit", type=int, default=16_000)
    parser.add_argument("--rounds", type=int, default=96)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if not 1000 <= args.fit <= 70_000 or args.rounds <= 0 or args.catalog_limit <= 50:
        parser.error("Invalid ranking dimensions or metadata size")
    manifest = json.loads((args.heads / "manifest.json").read_text())
    if manifest["metadata_count"] != args.catalog_limit or manifest["validation_score"] != args.parent_score:
        raise ValueError("The aligned parent and ranking scope changed.")
    if args.mode == "fit":
        args.output.mkdir(parents=True, exist_ok=False)
        fit(args)
        return
    info = json.loads((args.output / "training.json").read_text())
    if info["catalog_limit"] != args.catalog_limit:
        raise ValueError("Catalog eligibility differs from training.")
    scores = residual_margins(args.residual_source)
    make_store = partial(AlignedCatalogStore, residual=scores)
    info["calibration_anchor"] = {"aligned_rows": [60_000, 65_000], "sha256": digest(args.residual_source),
                                  "reserve_anchor": "Historical upstream xenc3 matches the parent reserve panel.",
                                  "fixed_and_test_anchor": "Original deployed residual margins."}
    models = {arm: Predictor(xgb.Booster(model_file=str(args.output / f"{arm}.ubj"),
                                        params={"device": "cpu", "nthread": args.threads})) for arm in ARMS}
    if args.mode == "compare":
        compare(args, models, info, arms=ARMS, make_store=make_store, extra_inputs=(args.residual_source,))
    else:
        if args.successor is None:
            parser.error("Publication requires a distinct successor directory")
        report = json.loads((args.output / "metrics.json").read_text())
        publish(args, models, report, make_store=make_store, extra_inputs=(args.residual_source,))


if __name__ == "__main__":
    main()
