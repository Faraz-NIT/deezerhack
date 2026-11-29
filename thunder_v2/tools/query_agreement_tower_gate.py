"""Choose between frozen native and joint-tower rankings using retrieval agreement."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path
from time import monotonic

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from directional_sequence_control import export, read_panel, validate_lists
from graph_union_benchmark import score_top
from paired_playlist_score import evaluate
from tail_ceiling import WEIGHTS, load, summarize


ACTIONS = ("parent", "constant_half_rrf", "constant_tower")
GRID = (.50, .65, .80, .90, .95)
FIT = slice(0, 2000)
SELECT = slice(2000, 3500)
CONFIRM = slice(3500, 5000)
LIMIT = 8_249_131
EXPECTED = .2278138917706327
SHUFFLE_SEED = 90431
FAMILIES = ("native", "multimodal", "title_knn", "song_knn")
SOURCE_FIELDS = ("coverage", "head_overlap", "tower_overlap", "tower_minus_head_discounted", "score_concentration")
CONTEXT = ("scenario", "seen_count", "score_span_10", "score_span_50", "near_weight", "near_depth", "title_donor_count",
           "seed_popularity", "seed_artist_diversity", "seed_album_diversity", "tower_new_tracks", "tower_rank_movements",
           "native_mm_overlap", "title_song_overlap")
FIELDS = (*CONTEXT, *(f"{src}_{field}" for src in FAMILIES for field in SOURCE_FIELDS))
SOURCES = ("https://people.engr.tamu.edu/caverlee/pubs/zhao18recsyschallenge.pdf",
           "https://ssanner.github.io/papers/recsys18_challenge.pdf",
           "https://research.ibm.com/publications/an-enhanced-approach-to-query-performance-prediction-using-reference-lists")


def sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def save(path, report):
    tmp = path.with_suffix(".part.json")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def half_blend(parent, tower):
    """Equal-weight reciprocal rank fusion, with zero weight below rank 50."""
    values = np.tile(1 / (60 + np.arange(1, 51)) - 1 / 111, 2)
    result = np.empty_like(parent)
    for i, (old, new) in enumerate(zip(parent, tower, strict=True)):
        items, first, inverse = np.unique(np.r_[old, new], return_index=True, return_inverse=True)
        score = np.bincount(inverse, weights=values, minlength=len(items))
        result[i] = items[np.lexsort((first, -score))[:50]]
    return result


def take_source(tracks, score, order=None):
    good = (tracks >= 0) & (tracks < LIMIT) & np.isfinite(score)
    if order is not None:
        good &= np.isfinite(order) & (order >= 0)
        keep = np.flatnonzero(good)
        chosen = keep[np.argsort(order[keep], kind="stable")[:80]]
    else:
        chosen = np.flatnonzero(good)[:80]
    return tracks[chosen], score[chosen]


def compare_reference(items, scores, old, new):
    if not len(items):
        return (0.,) * len(SOURCE_FIELDS)
    old_hit, new_hit = np.isin(old, items), np.isin(new, items)
    discounted_difference = ((new_hit.astype(float) - old_hit) / np.log2(np.arange(2, 52))).sum()
    q10, q50, q90 = np.quantile(scores, (.10, .50, .90))
    concentration = float((q90 - q50) / max(float(q90 - q10), 1e-8))
    return len(items) / 80., old_hit.mean(), new_hit.mean(), discounted_difference, concentration


class SourceFeatures:
    def __init__(self, root, official):
        split = "test" if official else "holdout"
        self.towers = [(load(root, f"nn/{folder}/{split}_ix.npy"), load(root, f"nn/{folder}/{split}_sc.npy"))
                       for folder in ("out_v2", "out_mm")]
        cols = json.loads((root / "feat/v3_features.json").read_text())
        self.cols = [cols.index(label) for label in ("title_sc", "title_rank", "ltitlecnt", "seed_lcnt_mean", "seed_nart_frac", "seed_nalb_frac")]
        self.pool = load(root, f"feat/v3_{split}_cand.npy")
        self.v3 = load(root, f"feat/v3_{split}_X.npy")
        self.sknn = load(root, f"feat/v3_{split}_sknn.npy")
        if self.pool.shape != self.v3.shape[:2] or self.sknn.shape != (*self.pool.shape, 3):
            raise ValueError("Independent title and song neighborhoods must share the archived candidate IDs.")

    def make(self, panel, alternative):
        raw = panel["scores"]
        span = np.log(np.maximum(raw[:, 0] - raw[:, 49], 1e-8))
        matrix = np.empty((len(alternative), len(FIELDS)), dtype=np.float32)
        old = panel["final_ids"]
        for i, row in enumerate(panel["rows"]):
            r = int(row)
            v3 = self.v3[r]
            title_score, title_rank, *context = self.cols
            groups = [take_source(ids[r], score[r]) for ids, score in self.towers]
            groups.append(take_source(self.pool[r], v3[:, title_score], v3[:, title_rank]))
            groups.append(take_source(self.pool[r], self.sknn[r, :, 0], self.sknn[r, :, 2]))
            basics = (panel["scenario"][i], np.diff(panel["seed_ptr"][i:i + 2])[0],
                      np.log(max(float(raw[i, 0] - raw[i, 9]), 1e-8)), span[i], panel["near_weights"][i],
                      np.count_nonzero(panel["near_ids"][i] >= 0), *v3[0, context].tolist(),
                      np.count_nonzero(~np.isin(alternative[i], old[i])), np.count_nonzero(old[i] != alternative[i]),
                      np.intersect1d(groups[0][0], groups[1][0]).size / 80,
                      np.intersect1d(groups[2][0], groups[3][0]).size / 80)
            refs = [x for items, scores in groups for x in compare_reference(items, scores, old[i], alternative[i])]
            matrix[i] = (*basics, *refs)
        return np.nan_to_num(matrix, nan=0., posinf=0., neginf=0.)


def outcomes(panel, ranks):
    p, e = panel["hid_ptr"], panel["hid_idx"]
    return np.asarray([[score_top(np.unique(e[p[i]:p[i + 1]]), ranked[i])[0] for i in range(len(ranked))] for ranked in ranks])


def fold(args, name, features, recipe):
    filenames = {"development":"development_60000_65000", "validation":"validation", "test":"test"}
    path = args.reserve if name == "reserve" else args.heads / f"{filenames[name]}.npz"
    panel = read_panel(path)
    cached = args.towers / f"{name}.npz"
    if sha(cached) != recipe["files"][name]["sha256"]:
        raise ValueError(f"The frozen tower ballot changed on {name}.")
    with np.load(cached, allow_pickle=False) as cache:
        if not np.array_equal(panel["rows"], cache["rows"]):
            raise ValueError(f"The joint tower does not share the native playlist order on {name}.")
        tower = cache["top50"]
    original = panel["final_ids"]
    ranks = np.stack((original, half_blend(original, tower), tower))
    for slate in ranks:
        validate_lists(panel, slate)
        if np.any(slate >= LIMIT):
            raise ValueError("A fixed ranking contains a recording absent from track metadata.")
    predictors = features.make(panel, tower)
    return panel, ranks, predictors, path


def stratified_shuffle(actions, scenario, margins, boundaries, seed):
    rng = np.random.default_rng(seed)
    bins = np.searchsorted(boundaries, margins, side="right")
    shuffled = actions.copy()
    for scene in range(6):
        for band in range(len(boundaries) + 1):
            subset = np.flatnonzero((scenario == scene) & (bins == band))
            perm = rng.permutation(subset)
            shuffled[perm] = actions[np.roll(perm, 1)]
    return shuffled


def choose(prediction, threshold):
    arm = prediction.argmax(axis=1)
    value = prediction[np.arange(len(arm)), arm]
    return np.where(value > threshold, arm + 1, 0)


def effect(fit_values, scenario):
    ndcg, recall = [summarize(fit_values[0], scenario)["overall"][metric] for metric in ("ndcg", "recall")]
    derivative = (2 * np.square((recall, ndcg)) / (ndcg + recall) ** 2)
    return ((fit_values[1:] - fit_values[0]) @ derivative).T, derivative


def weight_for(label, prediction, threshold, scene, x, boundaries):
    if label in ACTIONS:
        return np.full(len(scene), ACTIONS.index(label), dtype=np.int32)
    chosen = choose(prediction, threshold)
    if label == "shuffled":
        return stratified_shuffle(chosen, scene, x[:, 3], boundaries, SHUFFLE_SEED)
    return chosen


def report(values, ranks, actions, scenario):
    index = np.arange(len(actions))
    used = ranks[actions, index]
    return {"metrics":summarize(values[actions, index], scenario), "actions":np.bincount(actions, minlength=3).tolist(),
            "changed_rows":int(np.any(used != ranks[0], axis=1).sum())}, used


def save_ranks(output, name, panel, observed, actions):
    selected = panel["rows"]
    path = output / f"{name}_top50.npz"
    np.savez_compressed(path, rows=selected, names=np.asarray(list(observed)), top50=np.stack(list(observed.values())), action=np.stack(list(actions.values())))
    return {"sha256":sha(path), "rows":[int(selected[0]), int(selected[-1]) + 1]}


def run(args):
    start = monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    recipe = json.loads((args.towers / "recipe.json").read_text())
    if recipe["selected"] != ["joint", .0125] or recipe["files"]["development"]["rows"] != 5000:
        raise ValueError("Unexpected previously frozen joint-tower policy.")
    recipe_train = json.loads(args.training.read_text())
    if recipe_train["heldout_aliases_excluded"] != 110000:
        raise ValueError("Tower training did not exclude all original holdout donors.")
    source = SourceFeatures(args.root, False)
    p, ranks, x, dev_path = fold(args, "development", source, recipe)
    s = p["scenario"]
    y = outcomes(p, ranks)
    scaler = StandardScaler().fit(x[FIT])
    target, derivative = effect(y[:, FIT], s[FIT])
    gate = Ridge(alpha=128.).fit(scaler.transform(x[FIT]), target)
    predicted = gate.predict(scaler.transform(x))
    boundaries = np.quantile(x[FIT, 3], (.25, .50, .75))
    thresholds = {str(q):float(max(0.0, np.quantile(predicted[FIT].max(1), q))) for q in GRID}
    selection = {}
    for label in ACTIONS:
        choice = weight_for(label, predicted[SELECT], 0., s[SELECT], x[SELECT], boundaries)
        selection[label] = report(y[:, SELECT], ranks[:, SELECT], choice, s[SELECT])[0]
    for q, threshold in thresholds.items():
        for label in ("gate", "shuffled"):
            choice = weight_for(label, predicted[SELECT], threshold, s[SELECT], x[SELECT], boundaries)
            selection[f"{label}_{q}"] = report(y[:, SELECT], ranks[:, SELECT], choice, s[SELECT])[0]
    gate_q = max(thresholds, key=lambda q:(selection[f"gate_{q}"]["metrics"]["overall"]["score"], float(q)))
    cfg = thresholds[gate_q]
    choices = (*ACTIONS, "gate", "shuffled")
    selected_name = max((*ACTIONS, f"gate_{gate_q}"), key=lambda label:(selection[label]["metrics"]["overall"]["score"], label == "parent"))
    np.savez(args.output / "gate.npz", mean=scaler.mean_, scale=scaler.scale_, coef=gate.coef_, intercept=gate.intercept_,
             boundaries=boundaries, threshold=cfg, features=np.asarray(FIELDS), derivative=derivative)
    config = {"selected":selected_name, "locked_gate_quantile":float(gate_q), "locked_threshold":cfg, "action_names":ACTIONS,
              "fit_rows":[60000, 62000], "selection_rows":[62000, 63500], "confirmation_rows":[63500, 65000],
              "thresholds_from_fit":thresholds, "shuffle_seed":SHUFFLE_SEED, "feature_names":FIELDS, "paper_sources":SOURCES,
              "tower_recipe_sha256":sha(args.towers / "recipe.json"), "model_sha256":sha(args.output / "gate.npz"),
              "train_donor_recipe_sha256":sha(args.training),
              "risk_target":"Delta of macro harmonic score's first derivative at the fit-slice native metrics per playlist.",
              "constant_half_rrf":"Equal reciprocal rank weights k=60, censored at rank 50, incumbent priority on ties.",
              "retrieval_inputs":"Archived native, multimodal, title and song-level KNN vote lists, formed without original evaluation donor aliases."}
    results = {**config, "selection":selection, "files":{}}
    for label, panel, ranked, data, values, input_path, region in (
            ("confirmation", p, ranks, x, y, dev_path, CONFIRM),
            ("validation", None, None, None, None, None, slice(None)),
            ("reserve", None, None, None, None, None, slice(None))):
        if panel is None:
            panel, ranked, data, input_path = fold(args, label, source, recipe)
            values = outcomes(panel, ranked)
        scene, data_s, ranked_s, truth_s = panel["scenario"][region], data[region], ranked[:, region], values[:, region]
        probabilities = gate.predict(scaler.transform(data_s))
        outputs, powers = {}, {}
        result = {}
        for method in choices:
            powers[method] = weight_for(method, probabilities, cfg, scene, data_s, boundaries)
            result[method], outputs[method] = report(truth_s, ranked_s, powers[method], scene)
            if label != "confirmation" and method != "parent":
                result[method]["paired"] = evaluate(panel, outputs[method], 1000, 39511)
        sample_effect, _ = effect(truth_s, scene)
        oracle = np.where(sample_effect.max(axis=1) > 0, sample_effect.argmax(axis=1) + 1, 0)
        result["retrospective_oracle"] = report(truth_s, ranked_s, oracle, scene)[0]
        if not np.array_equal(np.bincount(powers["gate"], minlength=3), np.bincount(powers["shuffled"], minlength=3)):
            raise ValueError("The matched control did not preserve the action budget.")
        results[label] = result
        results["files"][label] = {**save_ranks(args.output, label, {"rows":panel["rows"][region]}, outputs, powers), "input_sha256":sha(input_path)}
        print(f"Scored {label} in {monotonic() - start:.1f}s", flush=True)
    if abs(results["validation"]["parent"]["metrics"]["overall"]["score"] - EXPECTED) > 1e-10:
        raise ValueError("Original frozen native validation checkpoint was not reproduced.")
    cond = "gate" if selected_name.startswith("gate_") else selected_name
    qualified = cond != "parent" and all(results[phase][cond]["metrics"]["overall"]["score"]
                > results[phase]["parent"]["metrics"]["overall"]["score"] for phase in ("confirmation", "validation", "reserve"))
    if cond == "gate":
        qualified &= all(results[phase][cond]["metrics"]["overall"]["score"] > results[phase]["shuffled"]["metrics"]["overall"]["score"]
                         for phase in ("confirmation", "validation", "reserve"))
    results["promoted"] = bool(qualified)
    if qualified:
        test, options, test_x, input_path = fold(args, "test", SourceFeatures(args.root, True), recipe)
        outcome = weight_for(cond, gate.predict(scaler.transform(test_x)), cfg, test["scenario"], test_x, boundaries)
        output = options[outcome, np.arange(len(outcome))]
        validate_lists(test, output)
        path = args.output / "official_top50.npz"
        np.savez_compressed(path, rows=test["rows"], top50=output, playlist_ids=test["playlist_ids"], action=outcome)
        results["files"]["test"] = {"sha256":sha(path), "rows":len(output), "input_sha256":sha(input_path),
                                     "csv_sha256":export(args.root, args.output / "submission.csv", test, output)}
    results["seconds"] = monotonic() - start
    save(args.output / "recipe.json", config)
    save(args.output / "metrics.json", results)
    print(json.dumps({"selected":selected_name, "promoted":bool(qualified),
                      "fixed":{k:v["metrics"]["overall"]["score"] for k, v in results["validation"].items()}}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    for field in ("heads", "reserve", "towers", "training", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
