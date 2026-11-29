"""Screen aligned training-playlist continuations on the frozen Deezer split."""

import argparse
import ctypes
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


SCENARIOS = ("title_only", "title_first_1", "first_5", "first_10", "title_first_10", "title_random_25")
WEIGHTS = np.array([702, 682, 710, 722, 3500, 684]) / 7000
HAS_TITLE = np.array([1, 1, 0, 0, 1, 1], dtype=bool)
DISCOUNTS = 1 / np.log2(np.arange(2, 52))
IDEAL = np.r_[0, DISCOUNTS.cumsum()]
BLEND = np.array([0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9])
THRESHOLDS = (0.68, 0.76, 0.84, 0.92, 0.98)
FOUNDATION = 0.22492408842021955
DEV_START, DEV_STOP = 70_000, 80_000
VALIDATION = 10_000
WIDTH = 160


def library(path):
    dll = ctypes.CDLL(str(path.resolve()))
    intptr = ctypes.c_int

    def arr(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype, flags="C_CONTIGUOUS")

    i32, i64, u8, f32 = arr(np.int32), arr(np.int64), arr(np.uint8), arr(np.float32)
    dll.build_postings.argtypes = [intptr, intptr, intptr, i64, i32, u8, i64, i32]
    dll.build_postings.restype = ctypes.c_int64
    dll.retrieve_neighbours.argtypes = [intptr] * 4 + [i64, i32, i32, i32, i32, i64, i32, i64, i32, i64, i32,
                                                       i32, u8, i32, f32, f32, i32, f32]
    dll.retrieve_neighbours.restype = None
    return dll


def file_array(path, dtype):
    return np.asarray(np.load(path, mmap_mode="r", allow_pickle=False), dtype=dtype, order="C")


def build_graph(root, excluded, dll, extra_titles=None):
    proc = root / "proc"
    ptr = file_array(proc / "train_indptr.npy", np.int64)
    tracks = file_array(proc / "train_indices.npy", np.int32)
    song = file_array(root / "feat/track_song2.npy", np.int32)
    if ptr[0] or ptr[-1] != len(tracks) or np.any(np.diff(ptr) < 0) or song.min() < 0:
        raise ValueError("Training playlist offsets or the canonical song mapping are invalid")
    if tracks.min() < 0 or tracks.max() >= len(song) or excluded.min() < 0 or excluded.max() >= len(ptr) - 1:
        raise ValueError("Training identifiers are outside the production mappings")
    grouped = song[tracks]
    keep = np.ones(len(ptr) - 1, dtype=np.uint8)
    keep[excluded] = 0
    if int(keep.sum()) != len(keep) - len(excluded):
        raise ValueError("The holdout playlist IDs should be distinct")
    groups = int(song.max()) + 1
    indexes = []
    for prefix, length in ((0, len(tracks)), (20, int(np.minimum(np.diff(ptr), 20).sum()))):
        pointer = np.empty(groups + 1, dtype=np.int64)
        posting = np.empty(length, dtype=np.int32)
        valid = dll.build_postings(len(keep), groups, prefix, ptr, grouped, keep, pointer, posting)
        indexes.extend((pointer, posting[:valid]))
    title_column = pq.read_table(proc / "train_meta.parquet", columns=["title"])["title"].combine_chunks()
    if extra_titles is not None:
        title_column = pa.concat_arrays([title_column, pc.cast(extra_titles, title_column.type)])
    title_column = pc.utf8_trim_whitespace(pc.utf8_lower(title_column))
    title_column = pc.if_else(pc.equal(title_column, ""), None, title_column)
    title_ids = np.asarray(pc.fill_null(pc.dictionary_encode(title_column).indices, -1), dtype=np.int32)
    return ptr, tracks, grouped, title_ids[:len(keep)], song, indexes, title_ids[len(keep):]


def retrieve_queries(dll, graph, args, qptr, visible, scenarios, titles):
    ptr, tracks, grouped, title_ids, song, indexes, _ = graph
    shape = (len(scenarios), WIDTH)
    ids = np.full(shape, -1, dtype=np.int32)
    scores = np.zeros(shape, dtype=np.float32)
    confidence = np.zeros(len(scenarios), dtype=np.float32)
    exact = np.zeros(len(scenarios), dtype=np.int32)
    diagnostics = np.zeros((*shape, 4), dtype=np.float32)
    dll.retrieve_neighbours(args.threads, len(ptr) - 1, len(scenarios), WIDTH, ptr, tracks, grouped, title_ids, song,
                            *indexes, qptr, visible, titles, scenarios, ids, scores, confidence, exact, diagnostics)
    return ids, scores, confidence, exact, diagnostics


def retrieve(root, h, rows, args):
    start = monotonic()
    dll = library(args.library)
    excluded = h["pl"][rows] if args.expanded else h["pl"]
    graph = build_graph(root, excluded, dll)
    lengths = h["seed_ptr"][rows + 1] - h["seed_ptr"][rows]
    qptr = np.r_[0, lengths.cumsum()].astype(np.int64)
    visible = np.concatenate([h["seed_idx"][offset:offset + length]
                              for offset, length in zip(h["seed_ptr"][rows], lengths, strict=True)]).astype(np.int32)
    scenarios = h["scenario"][rows].astype(np.uint8)
    titles = np.where(HAS_TITLE[scenarios], graph[3][h["pl"][rows]], -1).astype(np.int32)
    print(f"Built postings after {monotonic() - start:.1f}s; excluded {len(excluded):,} playlists", flush=True)
    outputs = retrieve_queries(dll, graph, args, qptr, visible, scenarios, titles)
    print(f"Retrieved {len(rows)} queries after {monotonic() - start:.1f}s", flush=True)
    return outputs


def measures(ndcg, recall):
    return {"ndcg": float(ndcg), "recall": float(recall), "score": float(2 * ndcg * recall / (ndcg + recall + 1e-12))}


def summary(values, scenarios):
    means = np.stack([values[scenarios == i].mean(axis=0) for i in range(len(SCENARIOS))])
    result = {name: measures(*mean) for name, mean in zip(SCENARIOS, means, strict=True)}
    result["overall"] = measures(*(WEIGHTS @ means))
    return result


def rank_candidates(reference_ids, reference_scores, new_ids, new_scores, weights):
    chosen = np.argsort(-np.where(reference_ids >= 0, reference_scores, -np.inf))[:WIDTH]
    priors, scores = reference_ids[chosen], reference_scores[chosen]
    priors, scores = priors[priors >= 0], scores[priors >= 0]
    rankings = np.tile(priors[:50], (len(weights), 1))
    new = new_ids >= 0
    if new.any():
        options, mapped = np.unique(np.r_[priors, new_ids[new]], return_inverse=True)
        left, right = np.zeros(len(options)), np.zeros(len(options))
        common, extra = mapped[:len(priors)], mapped[len(priors):]
        scale = scores[0] - scores[-1]
        left[common] = (scores - scores[-1]) / scale if scale > 1e-6 else 1 - np.arange(len(priors)) / len(priors)
        right[extra] = (new_scores[new] / new_scores[new][0]) ** 0.65
        priority = np.full(len(options), 2 * WIDTH)
        priority[extra] = WIDTH + np.arange(len(extra))
        priority[common] = np.arange(len(common))
        for i, w in enumerate(weights):
            if not w:
                continue
            rank = np.lexsort((options, priority, -(1 - w) * left - w * right))[:50]
            rankings[i] = options[rank]
    return rankings


def blends(reference_ids, reference_scores, new_ids, new_scores, hidden):
    rankings = np.isin(rank_candidates(reference_ids, reference_scores, new_ids, new_scores, BLEND), hidden)
    return np.stack((rankings @ DISCOUNTS / IDEAL[min(len(hidden), 50)], rankings.sum(axis=1) / len(hidden)), axis=1)


def evaluate(root, h, rows, sources, ref_ids, ref_scores):
    ids, scores = sources[:2]
    prior_raw = np.load(root / "feat/v3_holdout_cand.npy", mmap_mode="r", allow_pickle=False)
    frequency = np.load(root / "feat/item_stats.npz", allow_pickle=False)["cnt"]
    slates = np.zeros((len(rows), len(BLEND), 2), dtype=np.float64)
    oracle = np.zeros((len(rows), 2, 2), dtype=np.float64)
    tail = np.zeros((len(rows), 3, 4), dtype=np.int64)
    for i, row in enumerate(rows):
        hidden = np.unique(h["hid_idx"][h["hid_ptr"][row]:h["hid_ptr"][row + 1]])
        visible = h["seed_idx"][h["seed_ptr"][row]:h["seed_ptr"][row + 1]]
        if not len(hidden) or np.isin(ids[i, ids[i] >= 0], visible).any():
            raise ValueError(f"Invalid retrieval or holdout query {row}")
        slates[i] = blends(ref_ids[i], ref_scores[i], ids[i], scores[i], hidden)
        exists = np.isin(hidden, prior_raw[row])
        more = np.isin(hidden, ids[i]) & ~exists
        bands = np.searchsorted([1, 10, 100], frequency[hidden], side="right")
        tail[i] = [np.bincount(bands, minlength=4), np.bincount(bands[exists], minlength=4), np.bincount(bands[more], minlength=4)]
        n = np.minimum(50, [exists.sum(), (exists | more).sum()])
        oracle[i, :, 0] = IDEAL[n] / IDEAL[min(50, len(hidden))]
        oracle[i, :, 1] = n / len(hidden)
    return slates, oracle, tail


def calibrate(values, confidence, scenarios):
    criteria = {}
    first = np.arange(len(values)) < len(values) // 2
    for i, name in enumerate(SCENARIOS):
        choose = first & (scenarios == i)
        confirm = ~first & (scenarios == i)
        base = measures(*values[choose, 0].mean(axis=0))["score"]
        best = (base, 1.0, 0)
        for level in THRESHOLDS:
            use = confidence >= level
            if (choose & use).sum() < 25:
                continue
            for weight in range(1, len(BLEND)):
                current = apply(values, confidence, level, weight)
                score = measures(*current[choose].mean(axis=0))["score"]
                if score > best[0]:
                    best = (score, level, weight)
        fit_score, level, weight = best
        base = measures(*values[confirm, 0].mean(axis=0))["score"]
        confirm_picked = apply(values, confidence, level, weight)[confirm]
        confirm_gain = measures(*confirm_picked.mean(axis=0))["score"] - base
        affected = int((confirm & (confidence >= level)).sum()) if weight else 0
        if confirm_gain <= 0 or affected < 25:
            weight = 0
        criteria[name] = {"min_confidence": level, "blend_index": weight, "blend_weight": float(BLEND[weight]),
                          "fit_score": fit_score, "confirmation_gain": confirm_gain, "confirmation_coverage": affected}
    return criteria


def apply(values, confidence, min_confidence, weight):
    return np.where((confidence >= min_confidence)[:, None], values[:, weight], values[:, 0])


def run(args):
    root = args.root
    with np.load(root / "proc/holdout.npz", allow_pickle=False) as holdout:
        h = {name: holdout[name] for name in ("pl", "seed_idx", "seed_ptr", "hid_idx", "hid_ptr", "scenario")}
    dev, val = np.arange(DEV_START, DEV_STOP), np.arange(VALIDATION)
    full_raw = np.load(root / "feat/v3_holdout_cand.npy", mmap_mode="r", allow_pickle=False)
    oof = np.load(root / "xenc/v3_x3a_f3of5_s0_oof.npy", mmap_mode="r", allow_pickle=False)
    if full_raw.shape != (110_000, 600) or oof.shape != (20_000, 600):
        raise ValueError("Cannot align fold-three out-of-fold scores with independent calibration")
    source = retrieve(root, h, np.r_[dev, val], args)
    dev_source = tuple(array[:len(dev)] for array in source)
    val_source = tuple(array[len(dev):] for array in source)
    dev_scores = np.where(np.isfinite(oof[:len(dev)]), oof[:len(dev)], -np.inf)
    dev_values, _, _ = evaluate(root, h, dev, dev_source, full_raw[dev], dev_scores)
    policy = calibrate(dev_values, dev_source[2], h["scenario"][dev])
    val_dir = root / "experiment_parallel/residual-xenc3"
    val_ids = np.load(val_dir / "validation_ids.npy", allow_pickle=False)
    val_scores = np.load(val_dir / "validation_scores.npy", allow_pickle=False)
    val_values, oracle, tail = evaluate(root, h, val, val_source, val_ids, val_scores)
    scenarios = h["scenario"][val]
    baseline = summary(val_values[:, 0], scenarios)
    if not np.isclose(baseline["overall"]["score"], FOUNDATION, rtol=0, atol=1e-10):
        raise ValueError(f"The archived stack score did not reproduce: {baseline['overall']['score']}")
    result = val_values[:, 0].copy()
    for i, name in enumerate(SCENARIOS):
        scenario = scenarios == i
        selection = policy[name]
        gate, weight = selection["min_confidence"], selection["blend_index"]
        result[scenario] = apply(val_values[scenario], val_source[2][scenario], gate, weight)
        selection["validation_coverage"] = int((scenario & (val_source[2] >= gate)).sum()) if weight else 0
        selection["near_duplicate_queries"] = int((scenario & (val_source[2] > 0)).sum())
        selection["exact_duplicate_queries"] = int((scenario & (val_source[3] > 0)).sum())
    metrics = {"baseline": baseline, "blend": summary(result, scenarios), "policy": policy,
               "oracle": {"original_600": summary(oracle[:, 0], scenarios), "expanded": summary(oracle[:, 1], scenarios)},
               "frequency_band_counts": dict(zip(("targets", "original_hits", "extra_hits"), tail.sum(axis=0).tolist())),
               "calibration_rows": [DEV_START, DEV_STOP], "validation_rows": [0, VALIDATION],
               "expanded_index": args.expanded}
    args.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: metrics[name]["overall"] for name in ("baseline", "blend")}, indent=2), flush=True)
    if args.candidates:
        np.savez_compressed(args.candidates, ids=source[0], scores=source[1], confidence=source[2], exact=source[3],
                            rows=np.r_[dev, val])


def export_submission(args):
    from replay_v3t3 import complete_predictions, load_seed_arrays, read_song_ids, valid_id, write_csv
    from thunder_residual import score_test

    recipe = json.loads(args.output.read_text(encoding="utf-8"))
    if recipe["blend"]["overall"]["score"] <= FOUNDATION:
        raise ValueError("The saved retrieval policy did not improve the frozen model")
    root = args.root
    proc = root / "proc"
    catalog = pq.ParquetFile(proc / "track_ids.parquet")
    size = catalog.metadata.num_rows
    qptr, visible = load_seed_arrays(proc, size)
    qptr, visible = np.ascontiguousarray(qptr, dtype=np.int64), np.ascontiguousarray(visible, dtype=np.int32)
    metadata = pq.read_table(proc / "test_meta.parquet", columns=["playlist_id", "title"])
    playlist_ids = metadata["playlist_id"].to_pylist()
    title_column = metadata["title"].combine_chunks()
    test_scenarios = {(0, True): 0, (1, True): 1, (5, False): 2, (10, False): 3, (10, True): 4, (25, True): 5}
    scenarios = np.array([test_scenarios[len_seed, title is not None]
                          for len_seed, title in zip(np.diff(qptr), title_column.to_pylist(), strict=True)], dtype=np.uint8)
    if (len(set(playlist_ids)) != 7000 or not all(map(valid_id, playlist_ids))
            or np.bincount(scenarios).tolist() != [702, 682, 710, 722, 3500, 684]):
        raise ValueError("Unexpected official playlist mapping or scenario counts")
    with np.load(proc / "holdout.npz", allow_pickle=False) as holdout:
        masked = holdout["pl"]
    excluded = masked[np.r_[np.arange(VALIDATION), np.arange(DEV_START, DEV_STOP)]] if recipe.get("expanded_index") else masked
    dll = library(args.library)
    graph = build_graph(root, excluded, dll, extra_titles=title_column)
    ix, sc, confidence, _, _ = retrieve_queries(dll, graph, args, qptr, visible, scenarios, graph[-1])
    del graph
    base, base_score = score_test(root, root / "experiment_parallel/residual-xenc3", args.threads)
    ranked = np.empty((len(playlist_ids), 50), dtype=np.int32)
    changed = 0
    for row, name in enumerate(scenarios):
        policy = recipe["policy"][SCENARIOS[name]]
        weight = policy["blend_weight"] if confidence[row] >= policy["min_confidence"] else 0.0
        original, selected = rank_candidates(base[row], base_score[row], ix[row], sc[row], [0.0, weight])
        ranked[row] = selected
        changed += not np.array_equal(original, selected)
    fills = complete_predictions(ranked, (qptr, visible), size, root / "feat/item_stats.npz")
    indices, positions = np.unique(ranked, return_inverse=True)
    song_ids = read_song_ids(catalog, indices)
    if not all(map(valid_id, song_ids)):
        raise ValueError("The song mapping is invalid")
    digest = write_csv(args.submission, playlist_ids, song_ids, positions.reshape(ranked.shape), ())
    print(f"{args.submission} | {ranked.size:,} predictions | {changed:,} changed playlists | "
          f"{fills} fills | SHA-256 {digest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--submission", type=Path)
    parser.add_argument("--expanded", action="store_true", help="Index the provided training playlists outside val and dev")
    parser.add_argument("--threads", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    if args.submission:
        export_submission(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
