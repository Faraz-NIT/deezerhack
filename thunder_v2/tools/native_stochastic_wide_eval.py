"""Freeze a stochastic wide ranking recipe on development and replay it on native heads."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from bag_wider_interest import select_rows
from directional_sequence_control import export, read_panel, score, validate_lists
from export_interest_union import load_near
from native_stochastic_wide_fit import CUTS, FIT, SEEDS
from paired_playlist_score import evaluate
from scenario_union import dense_blend, test_store
from train_neural_union import canonical
from wide_spectral_lambdamart import GraphStore


TMP = Path("/dev/shm")
PARENT = 0.2278138917706327
RESERVE = 0.22501685257671422
WEIGHTS = (0.05, 0.15, 0.35)
GROUPS = {
    "baseline": ("baseline_3117",),
    "plain_single": ("plain_3117",),
    "shuffled_single": ("shuffled_3117",),
    **{
        name + "_bag": tuple(f"{name}_{seed}" for seed in SEEDS)
        for name in ("plain", "shuffled", "graph")
    },
}


def key(case):
    return f"{case[0]}_{case[1]}_{case[2]:.2f}"


def dump(path, contents):
    path.write_text(json.dumps(contents, indent=2))


def rank(store, near, models, panel, cases, groups=GROUPS):
    result = {case: np.empty_like(panel["final_ids"]) for case in cases}
    needed = sorted(set((arm, cut) for arm, cut, _ in cases))
    components = sorted(set((name, cut) for arm, cut in needed for name in groups[arm]))
    for pos in range(0, len(panel["rows"]), 96):
        queries = [store.query(int(row)) for row in panel["rows"][pos : pos + 96]]
        base = np.concatenate([q[1] for q in queries])
        features = {"baseline": base, "plain": base}
        for variant, column in (("shuffled", 2), ("graph", 3)):
            if any(name.startswith(variant + "_") for name, _ in components):
                features[variant] = np.column_stack(
                    (base, np.concatenate([q[column] for q in queries]))
                )
        outputs = {
            (name, cut): models[name].inplace_predict(
                features[name.rsplit("_", 1)[0]], iteration_range=(0, cut)
            )
            for name, cut in components
        }
        combined = {
            (arm, cut): np.mean([outputs[(name, cut)] for name in groups[arm]], axis=0)
            for arm, cut in needed
        }
        offset = 0
        for j, (ids, _, _, _, visible) in enumerate(queries):
            i = pos + j
            count = int(panel["lengths"][i])
            dense = (panel["ids"][i, :count], panel["scores"][i, :count])
            near_ids, near_scores, near_weight = (
                panel[name][i] for name in ("near_ids", "near_scores", "near_weights")
            )

            def finish(tracks, values):
                return (
                    near.rank_candidates(
                        tracks, values, near_ids, near_scores, [near_weight]
                    )[0]
                    if near_weight
                    else tracks[:50]
                )

            if not np.array_equal(finish(*dense), panel["final_ids"][i]):
                raise ValueError("Native parent did not replay")
            learned = {
                unit: canonical(ids, logits[offset : offset + len(ids)], visible, 160)
                for unit, logits in combined.items()
            }
            for case in cases:
                arm, cut, weight = case
                result[case][i] = finish(*dense_blend(dense, learned[arm, cut], weight))
            offset += len(ids)
        if (pos // 96 + 1) % 20 == 0:
            print(
                "ranked",
                min(pos + len(queries), len(panel["rows"])),
                "of",
                len(panel["rows"]),
                flush=True,
            )
    return result


def run(args):
    training = json.loads((args.out / "training.json").read_text())
    if len(training["models"]) != 7 or training["rows"] != [20000, 31000]:
        raise ValueError("Expected seven complete and matched training arms")
    models = {}
    for name, meta in training["models"].items():
        path = args.out / (name + ".ubj")
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError("Ranking model weights changed")
        models[name] = xgb.Booster(
            model_file=str(path), params={"device": "cpu", "nthread": 2}
        )
    store = GraphStore(args)
    near = load_near(args.root)
    dev = select_rows(
        read_panel(args.heads / "development_60000_65000.npz"), 62000, 65000
    )
    store.audit_oof(args.root, np.r_[FIT, dev["rows"], np.arange(65000, 70000)])
    grid = [(arm, cut, weight) for arm in GROUPS for cut in CUTS for weight in WEIGHTS]
    rankings = rank(store, near, models, dev, grid)
    splits = [dev["rows"] < 63500, dev["rows"] >= 63500]
    metrics = {
        key(case): [score(dev, ranked, mask)["overall"] for mask in splits]
        for case, ranked in rankings.items()
    }
    base = [score(dev, dev["final_ids"], mask)["overall"] for mask in splits]
    best = max(grid, key=lambda c: (metrics[key(c)][0]["score"], -c[2], -c[1]))
    selected = best if metrics[key(best)][0]["score"] > base[0]["score"] else None
    confirmed = bool(selected and metrics[key(selected)][1]["score"] > base[1]["score"])
    validate_lists(dev, rankings[best])
    np.savez_compressed(
        args.out / "development_ranks.npz",
        rows=dev["rows"],
        parent=dev["final_ids"],
        candidate=rankings[best],
    )
    del rankings
    report = dict(
        selected=selected,
        strongest_new_on_selection=best,
        confirmed=confirmed,
        parent_score=PARENT,
        development=metrics,
        development_parent=base,
        training=training,
        selection=[62000, 63500],
        confirmation=[63500, 65000],
        aggregate="arithmetic mean of model logits before top-160, normalized blend and frozen playlist-neighbor rule",
        historical_diagnostic=["shuffled_single", 144, 0.35],
    )
    dump(args.out / "development.json", report)
    print("LOCKED", selected, "new", best, "confirmed", confirmed, flush=True)
    # Every method gets the same selected tree/strength and the historic 144/.35 comparison.
    cases = sorted(
        {
            (arm, cut, weight)
            for arm in GROUPS
            for cut, weight in ((best[1], best[2]), (144, 0.35))
        }
    )
    for part, path, expected in (
        ("fixed", args.heads / "validation.npz", PARENT),
        ("reserve", args.reserve / "reserve_65000_70000.npz", RESERVE),
    ):
        panel = read_panel(path)
        base_value = score(panel, panel["final_ids"])["overall"]
        if abs(base_value["score"] - expected) > 1e-12:
            raise ValueError("Wrong deployed parent on " + part)
        outputs = rank(store, near, models, panel, cases)
        for values in outputs.values():
            validate_lists(panel, values)
            if values.max() >= store.limit:
                raise ValueError("Out-of-catalog song")
        report[part] = {key(c): score(panel, v)["overall"] for c, v in outputs.items()}
        report[part]["parent"] = base_value
        report[part + "_paired_locked"] = evaluate(panel, outputs[best], 600, 61781)[
            "paired_bootstrap_95pct"
        ]
        np.savez_compressed(
            args.out / (part + "_ranks.npz"),
            rows=panel["rows"],
            parent=panel["final_ids"],
            **{key(c): v for c, v in outputs.items()},
        )
        dump(args.out / "metrics.json", report)
        print(part, report[part][key(best)], flush=True)
    release = bool(
        confirmed
        and report["fixed"][key(best)]["score"] > PARENT
        and report["reserve"][key(best)]["score"] > RESERVE
    )
    if release:
        panel = read_panel(args.heads / "test.npz")
        _, playlists, _ = test_store(args.root, store, 2)
        if not np.array_equal(playlists, panel["playlist_ids"]):
            raise ValueError("Wrong official test ordering")
        ranked = rank(store, near, models, panel, [best])[best]
        validate_lists(panel, ranked)
        if ranked.max() >= store.limit:
            raise ValueError("Out-of-catalog official prediction")
        np.savez_compressed(
            args.out / "test_ranks.npz", rows=panel["rows"], top50=ranked
        )
        report["submission_sha256"] = export(
            args.root, args.out / "submission.csv", panel, ranked
        )
    report["promoted"] = release
    dump(args.out / "metrics.json", report)
    print("release", release, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--heads", type=Path, default=TMP / "deezer_native_sl001_round13_heads"
    )
    p.add_argument(
        "--reserve", type=Path, default=TMP / "deezer_native_aligned_reserve_r13"
    )
    p.add_argument(
        "--expanded", type=Path, default=TMP / "dz-spectral-band-round10/extended.npz"
    )
    p.add_argument(
        "--pinned", type=Path, default=TMP / "dz-spectral-cf-round9/basis.npz"
    )
    run(p.parse_args())
