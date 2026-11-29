"""Replay the archived 16k-playlist models on the current native parent."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import xgboost as xgb

from directional_sequence_control import read_panel, score, validate_lists
from export_interest_union import load_near
from native_stochastic_wide_eval import PARENT, RESERVE, TMP, dump, rank
from wide_spectral_lambdamart import GraphStore


def main():
    out = TMP / "deezer_native_stochastic_wide/archive"
    out.mkdir(exist_ok=True)
    args = SimpleNamespace(
        root=Path.home() / "dz",
        expanded=TMP / "dz-spectral-band-round10/extended.npz",
        pinned=TMP / "dz-spectral-cf-round9/basis.npz",
    )
    store = GraphStore(args)
    near = load_near(args.root)
    archived = {
        "plain_3117": "wide52",
        "shuffled_3117": "permuted_graph",
        "graph_3117": "spectral_graph",
    }
    pack = TMP / "dz-wide-spectral-round11"
    paths = {label: pack / (name + ".ubj") for label, name in archived.items()}
    models = {
        label: xgb.Booster(model_file=str(p), params={"device": "cpu", "nthread": 1})
        for label, p in paths.items()
    }
    groups = {arm: (arm + "_3117",) for arm in ("plain", "shuffled", "graph")}
    cases = [(arm, 144, 0.35) for arm in groups]
    report = {
        "fixed_recipe": [144, 0.35],
        "fit": [[20000, 31000], [60000, 65000]],
        "provenance": "Historical models have overlap with 62-65k and are ineligible for that development gate",
        "sha256": {
            k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths.items()
        },
    }
    for part, path, expected in (
        ("fixed", TMP / "deezer_native_sl001_round13_heads/validation.npz", PARENT),
        (
            "reserve",
            TMP / "deezer_native_aligned_reserve_r13/reserve_65000_70000.npz",
            RESERVE,
        ),
    ):
        panel = read_panel(path)
        base = score(panel, panel["final_ids"])["overall"]
        if abs(base["score"] - expected) > 1e-12:
            raise ValueError("Incorrect native parent")
        rankings = rank(store, near, models, panel, cases, groups=groups)
        results = {case[0]: value for case, value in rankings.items()}
        for value in results.values():
            validate_lists(panel, value)
            if value.max() >= store.limit:
                raise ValueError("Out-of-range catalog track")
        report[part] = {
            "parent": base,
            **{
                label: score(panel, value)["overall"]
                for label, value in results.items()
            },
        }
        np.savez_compressed(
            out / (part + "_ranks.npz"),
            rows=panel["rows"],
            parent=panel["final_ids"],
            **results,
        )
        dump(out / "metrics.json", report)
        print(part, {s: v["score"] for s, v in report[part].items()}, flush=True)


if __name__ == "__main__":
    main()
