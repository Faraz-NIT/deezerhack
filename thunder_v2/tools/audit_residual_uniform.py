"""Compare frozen equal-library weights on historical and residual-aligned development data."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bag_wider_interest import select_rows
from cache_interest_width_heads import digest, replay_top50, update_manifest
from directional_sequence_control import read_panel, score
from export_interest_union import load_near
from select_ranker_library import LIBRARY, Library, rank
from train_dart_interest import frozen, validate
from train_harmonic_lambdamart import DEVELOPMENT
from train_neural_union import HEAD, canonical


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--heads", type=Path, required=True)
    parser.add_argument("--raw-residual", type=Path, required=True)
    parser.add_argument("--corrected-heads", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--catalog-limit", type=int, default=8_249_131)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    near = load_near(args.root)
    manifest = json.loads((args.heads / "manifest.json").read_text())
    historical = select_rows(frozen(args, "development_60000_65000.npz", manifest, near), DEVELOPMENT[0], DEVELOPMENT[2])
    corrected = select_rows(read_panel(args.corrected_heads), DEVELOPMENT[0], DEVELOPMENT[2])
    for name in ("rows", "seed_ptr", "seed_idx", "hid_ptr", "hid_idx", "scenario"):
        if not np.array_equal(historical[name], corrected[name]):
            raise ValueError(f"Historical and corrected development differ in {name}.")
    for name in ("ids", "near_ids", "final_ids"):
        if np.any(corrected[name] >= args.catalog_limit):
            raise ValueError("Corrected developmental candidates exceed the official metadata catalog.")
    if not np.array_equal(replay_top50(corrected, near), corrected["final_ids"]):
        raise ValueError("The corrected parent does not reproduce its stored rankings.")
    library = Library(args)
    with np.load(args.raw_residual, allow_pickle=False) as source:
        rows = source["rows"]
        selected = np.searchsorted(rows, corrected["rows"])
        if selected.max() >= len(rows) or not np.array_equal(rows[selected], corrected["rows"]):
            raise ValueError("The production residual row identifiers do not align.")
        known_ids, known_scores = source["ids"][selected], source["scores"][selected]
    anchor = []
    for row, ids, values in zip(corrected["rows"], known_ids, known_scores, strict=True):
        valid = (ids >= 0) & (ids < args.catalog_limit)
        anchor.append(canonical(ids[valid], values[valid], library.store.seeds(row), HEAD))
    if any(len(ids) < 50 for ids, _ in anchor):
        raise ValueError("The residual source has an incomplete metadata-valid head.")
    first = corrected["rows"] < DEVELOPMENT[1]
    result = {"used_for_selection": False, "rows": list(DEVELOPMENT), "model_order": LIBRARY,
              "raw_residual_sha256": digest(args.raw_residual), "corrected_parent_sha256": digest(args.corrected_heads),
              "historical_parent_sha256": manifest["files"]["development_60000_65000.npz"]["sha256"],
              "parent_validation_score": manifest["validation_score"]}
    for name, panel, base in (("historical", historical, None), ("residual_aligned", corrected, anchor)):
        bank = library.build(panel, original=False, base_override=base)
        output = {"parent": [score(panel, panel["final_ids"], mask)["overall"] for mask in (first, ~first)]}
        for strength in (.15, .25):
            prediction = rank(panel, bank, near, np.full(len(LIBRARY), strength / len(LIBRARY)))
            validate(args, panel, prediction)
            output[str(strength)] = [score(panel, prediction, subset)["overall"] for subset in (first, ~first)]
        result[name] = output
        update_manifest(args.output, result)
        print(json.dumps({"basis": name, "harmonic": {key: [row["score"] for row in v] for key, v in output.items()}}), flush=True)


if __name__ == "__main__":
    main()
