"""Learn candidate-level near-copy evidence on separate out-of-fold Deezer playlists."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from near_duplicate_retrieval import (BLEND, FOUNDATION, SCENARIOS, VALIDATION, apply, calibrate,
                                      measures, retrieve, summary)


FIT_START, FIT_STOP, DEV_STOP = 70_000, 90_000, 110_000
FEATURES = ("xenc_head", "xenc_full_rank", "xenc_normalized", "near_rank", "near_relative_vote", "near_raw_vote",
            "near_exact_share", "best_match_for_track", "closest_context_for_track", "support_count", "best_query_match",
            "exact_neighbours", "scenario", "train_count", "matched_artist_count", "matched_album_count", "matched_song_count",
            "seed_artist_coherence", "seed_album_coherence", "canonical_near_vote", "near_coverage", "xenc_score_gap")


class TrackMetadata:
    def __init__(self, root):
        self.artist = np.load(root / "proc/track_artist.npy", mmap_mode="r", allow_pickle=False)
        self.album = np.load(root / "proc/track_album.npy", mmap_mode="r", allow_pickle=False)
        self.song = np.load(root / "feat/track_song2.npy", mmap_mode="r", allow_pickle=False)
        self.frequency = np.load(root / "feat/item_stats.npz", allow_pickle=False)["cnt"]


def normalised_head(ids, scores, width):
    rank = np.argsort(-np.where((ids >= 0) & np.isfinite(scores), scores, -np.inf))[:width]
    rank = rank[(ids[rank] >= 0) & np.isfinite(scores[rank])]
    if len(rank) < 50:
        raise ValueError("Incomplete reference shortlist")
    ids = ids[rank]
    scores = scores[rank].astype(np.float32)
    gap = float(scores[0] - scores[-1])
    values = (scores - scores[-1]) / gap if gap > 1e-6 else 1 - np.arange(len(ids)) / len(ids)
    return ids, values, gap


def candidate_features(candidates, logits, neighbour, metadata, visible, scenario):
    near_ids, near_scores, confidence, exact, diagnostic = neighbour
    if not confidence:
        return None
    ix, scale, gap = normalised_head(candidates, logits, 160)
    near = near_ids >= 0
    near_ids, near_scores, diagnostic = near_ids[near], near_scores[near], diagnostic[near]
    if not len(near_ids):
        return None
    ids = np.union1d(ix, near_ids).astype(np.int32)
    left, right = np.searchsorted(ids, ix), np.searchsorted(ids, near_ids)
    found = np.isin(candidates, ids) & np.isfinite(logits) & (candidates >= 0)
    full_position = np.argsort(np.argsort(-np.where(np.isfinite(logits) & (candidates >= 0), logits, -np.inf)))
    full = np.searchsorted(ids, candidates[found])
    data = np.zeros((len(ids), len(FEATURES)), dtype=np.float32)
    data[left, 0] = 1.0 - np.arange(len(left)) / 160.0
    data[full, 1] = 1.0 / np.log2(2.0 + full_position[found])
    data[left, 2] = scale
    data[right, 3] = 1.0 - np.arange(len(right)) / 160.0
    data[right, 4] = near_scores / near_scores[0]
    data[right, 5] = np.log1p(near_scores)
    data[right, 6] = diagnostic[:, 0] / near_scores
    data[right, 7:9] = diagnostic[:, 1:3]
    data[right, 9] = np.log1p(diagnostic[:, 3])
    data[:, 10:13] = [confidence, np.log1p(exact), scenario]
    data[:, 13] = np.log1p(metadata.frequency[ids])
    for column, groups in enumerate((metadata.artist, metadata.album, metadata.song), start=14):
        observed = groups[visible]
        observed = observed[observed >= 0]
        unique, frequency = np.unique(observed, return_counts=True)
        labels = groups[ids]
        index = np.searchsorted(unique, labels)
        clip = index < len(unique)
        data[clip, column] = frequency[index[clip]] * (unique[index[clip]] == labels[clip])
        if column < 16:
            data[:, column + 3] = len(unique) / max(1, len(visible))
    order = np.argsort(metadata.song[near_ids], kind="stable")
    near_song, indices = np.unique(metadata.song[near_ids][order], return_index=True)
    max_vote = np.maximum.reduceat(near_scores[order], indices)
    pos = np.searchsorted(near_song, metadata.song[ids])
    active = pos < len(near_song)
    data[active, 19] = (max_vote[pos[active]] / near_scores[0]) * (near_song[pos[active]] == metadata.song[ids[active]])
    data[:, 20:22] = [len(near_ids) / 160, gap]
    return ids, data


def list_slice(h, name, row):
    start, stop = h[f"{name}_ptr"][row:row + 2]
    return h[f"{name}_idx"][start:stop]


def scan_rows(h, rows, sources, raw, logits, metadata):
    for i, row in enumerate(rows):
        hidden = list_slice(h, "hid", row)
        visible = list_slice(h, "seed", row)
        scenario = h["scenario"][row]
        evidence = tuple(array[i] for array in sources)
        candidates = candidate_features(raw[row], logits[row], evidence, metadata, visible, scenario)
        yield hidden, candidates


def fit(rows, h, sources, raw, logits, metadata, threads):
    batch, labels, weights = [], [], []
    for hidden, candidate in scan_rows(h, rows, sources, raw, logits, metadata):
        if candidate is None:
            continue
        ids, data = candidate
        y = np.isin(ids, hidden)
        batch.append(data)
        labels.append(y)
        weights.append(np.full(len(ids), 1.0 / np.sqrt(len(hidden)), dtype=np.float32))
    dx, y, w = np.concatenate(batch), np.concatenate(labels), np.concatenate(weights)
    train = lgb.Dataset(dx, label=y, weight=w, feature_name=list(FEATURES), categorical_feature=["scenario"])
    print(f"Fitting learned evidence on {len(batch):,} queries and {len(dx):,} tracks", flush=True)
    return lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=200,
                          lambda_l2=5, feature_fraction=0.85, verbosity=-1, num_threads=threads, seed=2027),
                     train, num_boost_round=120)


def blend_rows(model, h, rows, sources, raw, logits, reference_ids, reference_scores, metadata, threads):
    from near_duplicate_retrieval import DISCOUNTS, IDEAL, rank_candidates

    instances, ids, targets, lengths, active = [], [], [], [], []
    for i, (hidden, candidate) in enumerate(scan_rows(h, rows, sources, raw, logits, metadata)):
        if candidate is not None:
            options, feat = candidate
            ids.append(options)
            instances.append(feat)
            active.append(i)
            lengths.append(len(options))
        targets.append(hidden)
    logits = model.predict(np.concatenate(instances), raw_score=True, num_threads=threads)
    switches = np.r_[0, np.cumsum(lengths)]
    baseline_rank = np.take_along_axis(reference_ids, np.argsort(-reference_scores, axis=1)[:, :50], axis=1)
    results = np.empty((len(rows), len(BLEND), 2), dtype=np.float64)
    for i, hidden in enumerate(targets):
        hit = np.isin(baseline_rank[i], hidden)
        results[i] = [np.sum(DISCOUNTS * hit) / IDEAL[min(len(hidden), 50)], hit.mean() * 50 / len(hidden)]
    for j, i in enumerate(active):
        pred = logits[switches[j]:switches[j + 1]]
        row_ids = ids[j]
        sort = np.argsort(-pred, kind="stable")
        rank = rank_candidates(reference_ids[i], reference_scores[i], row_ids[sort], np.exp(pred[sort] - pred.max()), BLEND)
        hits = np.isin(rank, targets[i])
        results[i, 1:, 0] = hits[1:] @ DISCOUNTS / IDEAL[min(len(targets[i]), 50)]
        results[i, 1:, 1] = hits[1:].sum(axis=1) / len(targets[i])
    return results


def run(args):
    root = args.root
    with np.load(root / "proc/holdout.npz", allow_pickle=False) as holdout:
        h = {name: holdout[name] for name in ("pl", "seed_idx", "seed_ptr", "hid_idx", "hid_ptr", "scenario")}
    fit_rows = np.arange(FIT_START, FIT_STOP)
    dev = np.arange(FIT_STOP, DEV_STOP)
    val = np.arange(VALIDATION)
    sources = retrieve(root, h, np.r_[fit_rows, dev, val], args)
    fit_source = tuple(a[:len(fit_rows)] for a in sources)
    dev_source = tuple(a[len(fit_rows):len(fit_rows) + len(dev)] for a in sources)
    val_source = tuple(a[len(fit_rows) + len(dev):] for a in sources)
    raw = np.load(root / "feat/v3_holdout_cand.npy", mmap_mode="r", allow_pickle=False)
    cross_encoder = np.load(root / "xenc/v3_holdout_xenc3.npy", mmap_mode="r", allow_pickle=False)
    assert raw.shape == (110_000, 600) and cross_encoder.shape == (110_000, 600, 2)
    track = TrackMetadata(root)
    base = root / "experiment_parallel/residual-xenc3"
    val_prior = np.load(base / "validation_scores.npy", allow_pickle=False)
    val_ids = np.load(base / "validation_ids.npy", allow_pickle=False)
    model = fit(fit_rows, h, fit_source, raw, cross_encoder[:, :, 0], track, args.threads)
    dev_prior = cross_encoder[dev, :, 0].astype(np.float32)
    dev_prior[~np.isfinite(dev_prior) | (raw[dev] < 0)] = -np.inf
    development = blend_rows(model, h, dev, dev_source, raw, cross_encoder[:, :, 0], raw[dev], dev_prior, track, args.threads)
    policy = calibrate(development, dev_source[2], h["scenario"][dev])
    validation = blend_rows(model, h, val, val_source, raw, cross_encoder[:, :, 0], val_ids, val_prior, track, args.threads)
    baseline = summary(validation[:, 0], h["scenario"][val])
    if not np.isclose(baseline["overall"]["score"], FOUNDATION, rtol=0, atol=1e-10):
        raise ValueError(f"The archived stack score did not reproduce: {baseline['overall']['score']}")
    selected = validation[:, 0].copy()
    for i, name in enumerate(SCENARIOS):
        scenario = h["scenario"][val] == i
        recipe = policy[name]
        selected[scenario] = apply(validation[scenario], val_source[2][scenario], recipe["min_confidence"], recipe["blend_index"])
    report = {"fit_rows": [FIT_START, FIT_STOP], "development_rows": [FIT_STOP, DEV_STOP],
              "validation_rows": [0, VALIDATION], "expanded": args.expanded,
              "baseline": baseline, "policy": policy, "score": summary(selected, h["scenario"][val])}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k]["overall"] for k in ("baseline", "score")}, indent=2), flush=True)
    if report["score"]["overall"]["score"] > FOUNDATION:
        model.save_model(str(args.output.with_suffix(".lgb")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--threads", type=int, choices=(1, 2, 3), default=3)
    run(parser.parse_args())
