"""Fit a weighted rank ensemble on development playlists and replay the saved releases."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv
import pyarrow.parquet as pq

from replay_v3t3 import write_csv
from tail_ceiling import DISCOUNT, IDEAL, WEIGHTS, summarize


ROOT = Path(__file__).resolve().parents[1]
SUBMISSIONS = ROOT.parent / "submissions_v2"
PLATEAU = ROOT / "recent_round/calibration/plateau"
TASTE = ROOT / "checkpoints/paired-taste-retrieval"
MODELS = ("r16_paired_taste", "joint_tower", "r13_native", "equal_six_ranker", "xenc3_stack")
FILES = (
    "submission_val0.22786815_paired_taste.csv",
    "submission_experimental_val0.22792757_joint_tower.csv",
    "submission_val0.22781389_native.csv",
    "submission_val0.22780177_equal.csv",
    "submission_val0.22492409_xenc3stack.csv",
)
CSV_HASHES = (
    "26642b52bffcc645f67bdc941059c42f9be8672b0d8a0ec03a7d13ce9604a04a",
    "55602238284521572084318a345d545b78882a56b571dcb6f1811f9bdf551e36",
    "5aa0f2874223a3e4b286fbfdf37d81c0b8fc673a8cc811798ecaa637cc2fc1b9",
    "7359af73ca09655235e4ff7a7f8501c47b721ffe12f9795ec50a3c27a5d7b9bb",
    "174a934f0e3674a6a6187dffd008ff6ec5de3ddbccda9b8bbaaa22a5f5e5fccd",
)
EXPECTED_FIXED = (.22786815, .22792757, .22781389, .22780177, .22492409)
CATALOG_SHA = "a4867d04c04c3b8d83a5811d88c11ac60f1840c1885c0303ac977e59946c7b63"
HOLDOUT_SHA = "0951eeda6b9b443aff3a19fd66c820675e3da47ce3451d9ccdbc8526fa6d32c9"
LIMIT = 8_249_131
DEPTH = 50
UNIT = 1_000_000
EIGHTY_TWENTY = (0, 0, 800_000, 0, 200_000)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_ranks(path, key, rows):
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data["rows"], rows):
            raise ValueError(f"Playlist rows differ in {path}")
        ranks = data[key]
    if ranks.shape != (len(rows), DEPTH) or ranks.dtype.kind not in "iu":
        raise ValueError(f"Invalid rank array in {path}")
    return ranks


def archived_panel(name):
    lo, hi = {"development": (60000, 65000), "fixed": (0, 10000), "reserve": (65000, 70000)}[name]
    rows = np.arange(lo, hi)
    paired = TASTE / f"{name}_ranks.npz"
    joint = PLATEAU / f"joint_release_{name}.npz"
    equal = PLATEAU / f"equal_{name}.npz"
    if name == "fixed":
        joint = ROOT / "RESEARCH_RETRAINED_TOWERS_SLATE_TOP50.npz"
        equal = ROOT / "RESEARCH_SCENARIO_EQUAL_TOP50.npz"
    sources = ((paired, "late"), (joint, "joint" if name == "fixed" else "top50"),
               (paired, "native"), (equal, "top50"), (PLATEAU / f"xenc_{name}.npz", "top50"))
    arrays = [read_ranks(path, key, rows) for path, key in sources]
    return rows, np.stack(arrays, axis=1)


def target_lists(masks, rows):
    offsets = masks["hid_ptr"]
    return [np.unique(masks["hid_idx"][offsets[r]:offsets[r + 1]]) for r in rows]


def candidate_union(ranks, rows, seed_ptr, seed_idx):
    """Preserve each source's published ranks while filtering the final candidate universe."""
    if np.any(np.diff(np.sort(ranks, axis=2), axis=2) == 0) or np.any(ranks < 0):
        raise ValueError("A source list contains repeated or negative track IDs")
    tracks = np.full((len(rows), len(MODELS) * DEPTH), -1, dtype=np.int32)
    points = np.zeros((len(rows), len(MODELS), tracks.shape[1]), dtype=np.int8)
    width = 0
    for i, row in enumerate(rows):
        ids, inverse = np.unique(ranks[i].ravel(), return_inverse=True)
        value = np.zeros((len(MODELS), len(ids)), dtype=np.int8)
        value[np.arange(len(MODELS))[:, None], inverse.reshape(len(MODELS), DEPTH)] = np.arange(DEPTH, 0, -1)
        seeds = seed_idx[seed_ptr[row]:seed_ptr[row + 1]]
        valid = (ids < LIMIT) & ~np.isin(ids, seeds)
        n = int(valid.sum())
        if n < DEPTH:
            raise ValueError(f"Fewer than 50 eligible candidates on row {row}")
        tracks[i, :n] = ids[valid]
        points[i, :, :n] = value[:, valid]
        width = max(width, n)
    return tracks[:, :width], points[:, :, :width]


def combine(points, weights):
    # Integer weights make score ties identical on the selection, validation and test machines.
    total = np.einsum("nmc,m->nc", points, np.asarray(weights, dtype=np.int32))
    priority = sorted((m for m, w in enumerate(weights) if w), key=lambda m: (-weights[m], m))
    ties = tuple(-points[:, m, :] for m in reversed(priority))
    order = np.lexsort((*ties, -total), axis=1)[:, :DEPTH]
    logits = np.take_along_axis(total, order, axis=1)
    if np.any(logits <= 0):
        raise ValueError("A weighted ensemble exhausted its eligible candidates")
    return order, logits / (UNIT * DEPTH)


def per_playlist(hits, lengths):
    ideal = IDEAL[np.minimum(DEPTH, lengths)]
    return np.column_stack((np.sum(hits * DISCOUNT, axis=1) / ideal, hits.sum(axis=1) / lengths))


def mean_score(values, scenarios):
    return summarize(values, scenarios)["overall"]["score"]


def weight_grid():
    result = {EIGHTY_TWENTY}
    for joint in (0, 25, 50, 75, 100):
        for ancestors in (0, 20, 40):
            for xenc in (0, 5, 10, 20):
                main = (100 - xenc) * (100 - ancestors)
                each_parent = (100 - xenc) * ancestors * 50
                w = (main * (100 - joint), main * joint, each_parent, each_parent, xenc * 10000)
                if sum(v > 0 for v in w) > 1:
                    result.add(w)
    return sorted(result)


def weight_dict(weights):
    return {name: weight / UNIT for name, weight in zip(MODELS, weights, strict=True)}


def select(rows, ranks, masks):
    ids, points = candidate_union(ranks, rows, masks["seed_ptr"], masks["seed_idx"])
    gold = target_lists(masks, rows)
    hits = np.stack([np.isin(a, truth) for a, truth in zip(ids, gold, strict=True)])
    sizes = np.array([len(t) for t in gold])
    scene = masks["scenario"][rows]
    folds = [rows % 2 == k for k in range(2)]
    parent_hits = np.stack([np.isin(a, truth) for a, truth in zip(ranks[:, 0], gold, strict=True)])
    parent = per_playlist(parent_hits, sizes)
    baseline = np.array([mean_score(parent[f], scene[f]) for f in folds])
    trials = []
    for w in weight_grid():
        order, _ = combine(points, w)
        values = per_playlist(np.take_along_axis(hits, order, axis=1), sizes)
        gain = [mean_score(values[f], scene[f]) - b for f, b in zip(folds, baseline, strict=True)]
        trials.append((w, float(min(gain)), mean_score(values, scene), [float(x) for x in gain]))
    # Prefer a blend whose gain over the deployed model holds up across both development halves.
    chosen = max(trials, key=lambda t: (t[1], t[2], t[0][0]))
    evidence = {
        "criterion": "Maximize the smaller harmonic-score gain over R16 across even and odd development rows. Break ties by pooled score and then R16 weight.",
        "grid_size": len(trials),
        "development_rows": [int(rows[0]), int(rows[-1]) + 1],
        "weights": weight_dict(chosen[0]),
        "development_score": chosen[2],
        "r16_development_score": mean_score(parent, scene),
        "development_fold_deltas": chosen[3],
        "trials": [{"weights": weight_dict(w), "score": h, "fold_deltas": d} for w, _, h, d in trials],
    }
    return chosen[0], evidence


def paired_interval(reference, challenger, scene):
    rng = np.random.default_rng(251129)
    draws = np.zeros((2000, 2, 2))
    pairs = np.stack((reference, challenger), axis=1)
    for i, weight in enumerate(WEIGHTS):
        subset = pairs[scene == i]
        for lo in range(0, len(draws), 50):
            indices = rng.integers(len(subset), size=(50, len(subset)))
            draws[lo:lo + 50] += weight * subset[indices].mean(axis=1)
    denominator = draws.sum(axis=2)
    scores = np.divide(2 * draws[:, :, 0] * draws[:, :, 1], denominator,
                       out=np.zeros_like(denominator), where=denominator > 0)
    return np.quantile(scores[:, 1] - scores[:, 0], [.025, .975]).tolist()


def validate(rows, ranks, masks, weights):
    ids, points = candidate_union(ranks, rows, masks["seed_ptr"], masks["seed_idx"])
    order, scores = combine(points, weights)
    ranked = np.take_along_axis(ids, order, axis=1)
    control_order, _ = combine(points, EIGHTY_TWENTY)
    control = np.take_along_axis(ids, control_order, axis=1)
    gold = target_lists(masks, rows)
    lengths = np.array([len(truth) for truth in gold])
    scenario = masks["scenario"][rows]
    def observations(lists):
        hits = np.stack([np.isin(a, truth) for a, truth in zip(lists, gold, strict=True)])
        return per_playlist(hits, lengths)
    candidate = observations(ranked)
    summary = summarize(candidate, scenario)
    baselines, comparisons = {}, {}
    for m, name in enumerate(MODELS):
        source = ranks[:, m]
        obs = observations(source)
        base = summarize(obs, scenario)["overall"]
        baselines[name] = base
        if m < 2:
            comparisons[name] = {
                "delta": summary["overall"]["score"] - base["score"],
                "paired_95": paired_interval(obs, candidate, scenario),
                "changed_playlists": int(np.any(ranked != source, axis=1).sum()),
                "net_correct_tracks": int(np.rint((candidate[:, 1] - obs[:, 1]) * lengths).sum()),
            }
    return ranked, scores, {
        "rows": [int(rows[0]), int(rows[-1]) + 1], "playlists": len(rows), "ensemble": summary,
        "sources": baselines, "comparisons": comparisons,
        "r13_80_xenc3_20": summarize(observations(control), scenario)["overall"],
    }


def catalog_lookup(path):
    if path.name == "track_ids.parquet":
        if digest(path) != CATALOG_SHA:
            raise ValueError("Full track catalog does not match the archived project")
        ids = pq.read_table(path, columns=["song_id"]).column(0).combine_chunks()
        return np.arange(len(ids), dtype=np.int32), pc.cast(ids, pa.string())
    table = pq.read_table(path)
    if table.schema.metadata.get(b"catalog_sha256") != CATALOG_SHA.encode():
        raise ValueError("Track lookup was built from a different catalog")
    indices = table["track_index"].to_numpy()
    ids = pc.cast(table["track_id"].combine_chunks(), pa.string())
    if np.any(np.diff(indices) <= 0) or ids.null_count or pc.count_distinct(ids).as_py() != len(ids):
        raise ValueError("Invalid track lookup")
    return indices, ids


def original_ids(tracks, indices, names):
    positions = np.searchsorted(indices, tracks)
    if np.any(positions == len(indices)) or not np.array_equal(indices[positions], tracks):
        raise ValueError("Missing original track ID")
    return pc.take(names, pa.array(positions))


def csv_ranks(path, playlist_ids, indices, names):
    table = csv.read_csv(path)
    count = len(playlist_ids)
    if table.column_names != ["playlist_id", "rank", "track_id"] or len(table) != count * DEPTH:
        raise ValueError(f"Wrong CSV schema or number of rows in {path}")
    if not np.array_equal(table["rank"].to_numpy().reshape(count, DEPTH), np.tile(np.arange(1, DEPTH + 1), (count, 1))):
        raise ValueError(f"Unexpected ranks in {path}")
    expected_ids = pc.take(playlist_ids, pa.array(np.repeat(np.arange(count), DEPTH)))
    if not pc.all(pc.equal(table["playlist_id"], expected_ids)).as_py():
        raise ValueError(f"Unexpected official playlist order in {path}")
    encoded = pc.dictionary_encode(table["track_id"].combine_chunks())
    positions = pc.index_in(encoded.dictionary, value_set=names)
    if positions.null_count or encoded.null_count:
        raise ValueError(f"Unmapped track in {path}")
    track_indices = indices[positions.to_numpy()][encoded.indices.to_numpy()]
    return track_indices.reshape(count, DEPTH)


def main(args):
    holdout_file = ROOT / "dz/proc/holdout.npz"
    if digest(holdout_file) != HOLDOUT_SHA:
        raise ValueError("Unexpected masked holdout roster")
    with np.load(holdout_file, allow_pickle=False) as z:
        masks = {k: z[k] for k in ("scenario", "seed_ptr", "seed_idx", "hid_ptr", "hid_idx", "pl")}
    if len(np.unique(masks["pl"])) != len(masks["pl"]):
        raise ValueError("Overlapping playlist identities in the holdout")

    development, source = archived_panel("development")
    fit = development < 63500
    weights, recipe = select(development[fit], source[fit], masks)
    print("Development-selected weights", weight_dict(weights), flush=True)
    report = {
        "method": "Weighted top-50 rank points: 51 minus one-based rank, zero if absent. Ties use the contributing model ranks in descending weight order, then the model order listed in the recipe. Only eligible unseen tracks may be returned.",
        "selection": recipe, "holdout_sha256": HOLDOUT_SHA,
        "test_source_csv_sha256": dict(zip(FILES, CSV_HASHES, strict=True)),
        "scenario_weights": WEIGHTS.tolist(),
        "interval": "2000 paired, scenario-stratified playlist bootstrap draws",
        "history": "Disjoint playlist windows for this ensemble. Earlier component selection and early stopping used historical validation data.",
    }
    _, _, report["confirmation"] = validate(development[~fit], source[~fit], masks, weights)
    fixed, source = archived_panel("fixed")
    ranked, scores, report["fixed"] = validate(fixed, source, masks, weights)
    for name, target in zip(MODELS, EXPECTED_FIXED, strict=True):
        if abs(report["fixed"]["sources"][name]["score"] - target) > 5.1e-9:
            raise ValueError(f"Could not reproduce the published fixed score of {name}")
    reserve, source = archived_panel("reserve")
    _, _, report["reserve"] = validate(reserve, source, masks, weights)

    indices, names = catalog_lookup(args.catalog)
    proc = ROOT / "dz/proc"
    playlists = pq.read_table(proc / "test_meta.parquet", columns=["playlist_id"]).column(0).combine_chunks()
    for filename, expected_hash in zip(FILES, CSV_HASHES, strict=True):
        if digest(SUBMISSIONS / filename) != expected_hash:
            raise ValueError(f"Changed official source CSV {filename}")
    official = np.stack([csv_ranks(SUBMISSIONS / p, playlists, indices, names) for p in FILES], axis=1)
    test_rows = np.arange(len(playlists))
    for m, path, key in ((0, TASTE / "test_ranks.npz", "late"),
                         (1, ROOT / "checkpoints/retrained-towers-experiment/official_test_ranks.npz", "top50"),
                         (2, TASTE / "test_ranks.npz", "native")):
        if not np.array_equal(official[:, m], read_ranks(path, key, test_rows)):
            raise ValueError(f"Test IDs differ from saved indices for {MODELS[m]}")
    seed_ptr, seeds = np.load(proc / "test_indptr.npy"), np.load(proc / "test_indices.npy")
    test_ids, test_points = candidate_union(official, test_rows, seed_ptr, seeds)
    test_order, _ = combine(test_points, weights)
    test = np.take_along_axis(test_ids, test_order, axis=1)

    labels = pq.read_table(SUBMISSIONS / "r13_validation_playlists.parquet")
    if not np.array_equal(labels["validation_row"].to_numpy(), fixed):
        raise ValueError("Mismatched original-ID validation labels")
    validation = pa.table({
        "playlist_id": pc.take(labels["playlist_id"], pa.array(np.repeat(fixed, DEPTH))),
        "track_id": original_ids(ranked.ravel(), indices, names),
        "rank": pa.array(np.tile(np.arange(1, DEPTH + 1, dtype=np.int16), len(fixed))),
        "score": pa.array(scores.ravel()),
    }).replace_schema_metadata({b"weights": json.dumps(weight_dict(weights)).encode(),
                               b"score": b"Weighted top-50 rank points divided by 50; higher is better"})
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output, prefix=".release-ensemble-") as directory:
        stage = Path(directory)
        fixed_path = stage / "release_ensemble_validation_top50.parquet"
        pq.write_table(validation, fixed_path, compression="zstd")
        if not pq.read_table(fixed_path).equals(validation, check_metadata=True):
            raise ValueError("Validation prediction round-trip failed")
        test_path = stage / "submission_release_ensemble.csv"
        unique, inverse = np.unique(test, return_inverse=True)
        sha = write_csv(test_path, playlists.to_pylist(), original_ids(unique, indices, names).to_pylist(),
                        inverse.reshape(test.shape), ())
        restored = csv_ranks(test_path, playlists, indices, names)
        if (not np.array_equal(restored, test) or len(test) != 7000 or np.any((test < 0) | (test >= LIMIT))
                or np.any(np.diff(np.sort(test, axis=1), axis=1) == 0)
                or any(np.isin(tracks, seeds[a:b]).any() for tracks, a, b in zip(test, seed_ptr[:-1], seed_ptr[1:], strict=True))):
            raise ValueError("Official ensemble CSV failed the catalog, rank or visible-seed check")
        report["test"] = {"playlists": len(test), "predictions": test.size, "sha256": sha,
                          "playlists_changed_from_r16": int(np.any(test != official[:, 0], axis=1).sum())}
        report["fixed_predictions_sha256"] = digest(fixed_path)
        metrics_path = stage / "release_ensemble_validation.json"
        metrics_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for path in (fixed_path, test_path, metrics_path):
            path.replace(args.output / path.name)
    print(json.dumps({p: report[p]["ensemble"]["overall"] for p in ("confirmation", "fixed", "reserve")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=ROOT / "dz/replay/release_ensemble_track_ids.parquet")
    parser.add_argument("--output", type=Path, default=SUBMISSIONS)
    main(parser.parse_args())
