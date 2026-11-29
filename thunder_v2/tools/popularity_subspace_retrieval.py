"""Test train-only metric interventions on exact masked B+C catalog retrieval."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import torch

from adapt_neural_retrieval import retrieve
from evaluate_privileged_rank_distillation import DEV, RESERVE, VAL
from privileged_rank_distillation import guarded_device, seed_matrix
from tail_ceiling import load


SOURCE = "https://proceedings.neurips.cc/paper_files/paper/2023/hash/d5753be6f71fbfefaf47aa27ec41279c-Abstract-Conference.html"
FIT = np.r_[10_000:50_000, 80_000:110_000]
PANELS = {"development": DEV, "validation": VAL, "reserve": RESERVE}
METHODS = ("native", "frequency_axes", "partial_whitening", "random_axes")
ACTIVE = METHODS[1:]
STRATA = (1, 3, 10, 30, 100, 300, 1000)
DIMENSION = 512
RANK = len(STRATA) - 1
SEED = 20272
WIDTH = 120
CAP = .72


def pool_stats(value):
    value = value.astype(np.float64)
    center = value.mean(0)
    delta = value - center
    return center, delta.T @ delta / len(delta)


def rms(axes, coefficients, query_cov, item_cov):
    a, b = axes.T @ query_cov @ axes, axes.T @ item_cov @ axes
    return float(np.sqrt(max(0., coefficients @ (a*b) @ coefficients)))


def estimate(items, counts, queries, sample):
    rng = np.random.default_rng(SEED)
    centers, covariances, support = [], [], []
    for lower, upper in zip(STRATA, (*STRATA[1:], np.inf), strict=True):
        choices = np.flatnonzero((counts >= lower) & (counts < upper))
        if len(choices) < RANK + 1:
            raise ValueError(f"Insufficient train-supported catalog in frequency stratum {lower}–{upper}.")
        selection = np.sort(rng.choice(choices, min(sample, len(choices)), replace=False))
        mu, cov = pool_stats(items[selection])
        centers.append(mu)
        covariances.append(cov)
        support.append({"start_inclusive": lower, "stop_exclusive": None if not np.isfinite(upper) else upper,
                        "catalog_tracks": int(len(choices)), "sampled_tracks": int(len(selection))})
    centers = np.stack(centers)
    mean = centers.mean(0)
    residual = centers - mean
    within = np.mean(covariances, axis=0)
    total = within + residual.T @ residual / len(residual)
    eigenvalues, principal = np.linalg.eigh(total)
    regularization = .15 * np.trace(within) / len(within)
    # Discriminant axes use between-stratum contrasts normalized by within-stratum covariance.
    displaced = np.linalg.solve(within + regularization*np.eye(len(within)), residual[:-1].T)
    freq, _ = np.linalg.qr(displaced, mode="reduced")
    pca = principal[:, -RANK:][:, ::-1]
    candidates = principal[:, -min(32, len(eigenvalues)):]
    rotation, _ = np.linalg.qr(rng.standard_normal((candidates.shape[1], RANK)), mode="reduced")
    random = candidates @ rotation
    peak = eigenvalues[-RANK:][::-1]
    normalized = np.clip(np.median(eigenvalues) / peak, .01, .98)
    pca_weights = 1 - normalized ** .50
    pca_weights /= pca_weights.max()
    groups = dict(zip(ACTIVE, (freq, pca, random), strict=True))
    peaks = {"frequency_axes": np.ones(RANK), "partial_whitening": pca_weights, "random_axes": pca_weights}
    fitted = np.sort(rng.choice(FIT, min(16_384, len(FIT)), replace=False))
    qmean, qcov = pool_stats(queries[fitted])
    scales = {name: rms(axis, peaks[name], qcov, total) for name, axis in groups.items()}
    target = CAP * min(scales.values())
    if not target > 0:
        raise ValueError("Frequency projection has no measurable score variation.")
    weights = {name: peaks[name] * target / scales[name] for name in ACTIVE}
    archive = {"query_mean": qmean.astype(np.float32), "item_mean": mean.astype(np.float32)}
    details = {"publication": SOURCE, "item_covariance": "equal weight per positive train-frequency stratum", "support": support,
               "query_fit_windows": [[10000, 50000], [80000, 110000]], "query_fit_count": len(fitted), "rank": RANK,
               "max_coefficient": CAP, "target_score_rms": target, "unmatched_rms": scales,
               "matched_scores": {}, "variance_explained_by_top_axes": float(eigenvalues[-RANK:].sum()/np.trace(total))}
    for arm, axis in groups.items():
        weight = weights[arm]
        if not np.allclose(axis.T @ axis, np.eye(RANK), atol=1e-9) or np.any(weight > CAP + 1e-10) or np.any(weight < 0):
            raise ValueError("A matched intervention must define a positive-definite bilinear metric.")
        archive[f"{arm}_axes"] = axis.astype(np.float32)
        archive[f"{arm}_weight"] = weight.astype(np.float32)
        details["matched_scores"][arm] = {"rms": rms(axis, weight, qcov, total), "weight": weight.tolist(),
                                       "stratum_mean_energy": float(np.square(residual@axis).sum() / np.square(residual).sum())}
    return archive, details


def transformed(query, whole, name):
    if name == "native":
        return query
    axes = whole[f"{name}_axes"]
    correction = ((query - whole["query_mean"]) @ axes * whole[f"{name}_weight"]) @ axes.T
    # Centering both sides of the metric yields the same order after dropping a query-only constant.
    return query - correction


def render(catalog, bias, device, parts, query, rows, seeds, batch):
    records = {"rows": rows, "eligible_catalog": np.array(len(catalog))}
    q = query[rows].astype(np.float32)
    for name in METHODS:
        shifted = transformed(q, parts, name)
        ids, score = retrieve(torch.as_tensor(shifted, device=device), catalog, bias, seeds, WIDTH, batch)
        if (ids.min() < 0 or ids.max() >= len(catalog) or not np.isfinite(score).all()
                or np.any((ids[:, :, None] == seeds[:, None, :]).any(2))):
            raise ValueError(f"Metadata eligibility or seed exclusion failed in {name}.")
        records[f"{name}_ids"], records[f"{name}_scores"] = ids, score
        print(f"{name} exact full catalog for {len(rows):,} true masked inputs", flush=True)
    return records


def run(args):
    started = monotonic()
    device = guarded_device(args.threads, args.min_free_gib)
    size = pq.ParquetFile(args.root / "proc/track_text.parquet").metadata.num_rows
    source = args.root / "nn/out_v2"
    items = np.load(source / "item_emb.npy", mmap_mode="c", allow_pickle=False)[:size]
    bias = np.load(source / "item_bias.npy", allow_pickle=False)[:size]
    queries = load(args.root, "nn/out_v2/q_holdout.npy")
    if items.shape != (size, DIMENSION) or queries.shape != (110_000, DIMENSION) or len(bias) != size:
        raise ValueError("Official metadata and B+C embeddings do not match.")
    if args.test_heads:
        with np.load(args.output / "subspace.npz", allow_pickle=False) as archive:
            parts = {key: archive[key] for key in archive.files}
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        with load(args.root, "feat/item_stats.npz") as archive:
            counts = archive["cnt"][:size]
        parts, details = estimate(items, counts, queries, args.samples_per_stratum)
        np.savez_compressed(args.output / "subspace.npz", **parts)
        details["eligible_catalog"] = size
        (args.output / "training.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
        print(f"Fitted three score-RMS-matched train-only metric perturbations in {monotonic()-started:.1f}s", flush=True)
    catalog = torch.as_tensor(items, dtype=torch.float16, device=device)
    item_bias = torch.as_tensor(bias, dtype=torch.float16, device=device)
    args.proposals.mkdir(parents=True, exist_ok=True)
    if args.test_heads:
        with np.load(args.test_heads, allow_pickle=False) as data:
            rows = data["rows"]
            if not np.array_equal(rows, np.arange(7000)):
                raise ValueError("The official test head roster is out of order.")
            seeds = seed_matrix(data["seed_ptr"], data["seed_idx"], rows)
        score = render(catalog, item_bias, device, parts, load(args.root, "nn/out_v2/q_test.npy"), rows, seeds, args.batch)
        np.savez_compressed(args.proposals / "test.npz", **score)
        return
    with load(args.root, "proc/holdout.npz") as masks:
        seed_ptr, seed_idx = masks["seed_ptr"], masks["seed_idx"]
    for name, rows in PANELS.items():
        seeds = seed_matrix(seed_ptr, seed_idx, rows)
        score = render(catalog, item_bias, device, parts, queries, rows, seeds, args.batch)
        np.savez_compressed(args.proposals / f"{name}.npz", **score)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--proposals", type=Path, required=True)
    parser.add_argument("--test-heads", type=Path)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--samples-per-stratum", type=int, default=12_000)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--min-free-gib", type=float, default=55.)
    args = parser.parse_args()
    if args.samples_per_stratum <= RANK or args.batch < 1:
        parser.error("Invalid covariance sample size or retrieval batch.")
    run(args)


if __name__ == "__main__":
    main()
