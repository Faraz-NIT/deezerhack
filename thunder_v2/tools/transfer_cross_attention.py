"""Transfer the frozen candidate cross-attention correction onto the wide ensemble."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from blend_union_models import Ensemble
from export_interest_union import scored
from scenario_union import DEV as NEAR_DEV, NEIGHBOR, VAL, dense_blend, test_store, write_submission
from train_union_top50 import CandidateContextRanker, device_panel, predict, slate


FROZEN = 0.226758719868
DEV = np.arange(60_000, 65_000)
SELECTION = 62_500
GRID = (0., .05, .10, .15, .20, .30)
MIN_SHARED = 40
CHECKPOINT = "experiment_parallel/research_next/union-cross-anchored/ranker.pt"
RECIPE = "experiment_parallel/research_next/scenario/width_ensemble.json"


def model(root, device):
    weight = torch.load(root / CHECKPOINT, map_location="cpu", weights_only=True)
    if not weight["cross_attention"] or not np.isclose(weight["weight"], .15) or not 160 <= weight["head"] <= 300:
        raise ValueError("The supplied weights are not the archived cross-attention correction.")
    state = weight["state"]
    items = torch.as_tensor(np.load(root / "nn/out_v2/item_emb.npy", mmap_mode="c"), device=device)
    audio = torch.as_tensor(np.load(root / "proc/audio_pca128.npy", mmap_mode="c"), device=device)
    ranker = CandidateContextRanker(state["center"].numpy(), state["scale"].numpy(), items, audio).to(device)
    ranker.load_state_dict(state)
    return ranker, weight["head"]


class Corrections:
    def __init__(self, root, cache):
        self.root = root
        self.cache = cache
        self.ranker = None
        with (root / CHECKPOINT).open("rb") as stream:
            self.digest = file_digest(stream, "sha256").hexdigest()

    def read(self, ensemble, rows, *, original, labelled, cache_key=None):
        name = cache_key or ("development" if not original else ("validation" if labelled else "test"))
        target = self.cache / f"{name}.npz" if self.cache else None
        if target and target.is_file():
            with np.load(target, allow_pickle=False) as data:
                if str(data["checkpoint"]) != self.digest or not np.array_equal(data["rows"], rows):
                    raise ValueError("Cached cross-attention predictions belong to a different checkpoint or set of playlists.")
                ids, delta = data["ids"], data["correction"]
            if len(ids) != len(rows) or delta.shape != ids.shape:
                raise ValueError("Cached cross-attention predictions are misaligned.")
            return ids, delta
        device = torch.device("cuda")
        if self.ranker is None:
            if torch.cuda.mem_get_info(device)[0] < 55 * 1024 ** 3:
                raise RuntimeError("Wait for 55 GiB of free A100 memory before loading the archived item tables.")
            self.ranker, self.width = model(self.root, device)
        panel = slate(ensemble.base, ensemble.old, rows, self.width, original=original, labelled=labelled)
        delta = predict(self.ranker, device_panel(panel, device, ensemble.base.masks, rows), 96, True)
        ids = panel[1]
        if target:
            target.parent.mkdir(parents=True, exist_ok=True)
            staged = target.with_suffix(".part.npz")
            np.savez_compressed(staged, rows=rows, checkpoint=self.digest, ids=ids, correction=delta)
            staged.replace(target)
        return ids, delta


def map_correction(target, old_ids, raw):
    existing = old_ids >= 0
    known = old_ids[existing]
    order = np.argsort(known, kind="stable")
    known = known[order]
    scores = raw[existing][order]
    positions = np.searchsorted(known, target)
    shared = positions < len(known)
    shared[shared] &= known[positions[shared]] == target[shared]
    correction = np.zeros(len(target), dtype=np.float64)
    matched = shared[:50]
    overlap = int(matched.sum())
    if overlap >= MIN_SHARED:
        # A common shift should not demote shared tracks relative to unmapped candidates.
        center = np.median(scores[positions[:50][matched]])
        correction[shared] = scores[positions[shared]] - center
    return correction, overlap


def collection(ensemble, nearby, corrections, rows, strengths, reference_weight, *, original, labelled):
    saved_ids, deltas = corrections.read(ensemble, rows, original=original, labelled=labelled)
    begin = monotonic()
    output = np.empty((len(strengths), len(rows), 50), dtype=np.int32)
    coverage = np.empty(len(rows), dtype=np.uint8)
    for i, (main, wide, near_ids, near_scores, sparse_weight) in enumerate(ensemble.heads(rows, nearby, original=original)):
        ids, values = dense_blend(main, wide, reference_weight) if reference_weight else main
        if len(ids) < 50 or np.any(~np.isfinite(deltas[i])):
            raise ValueError(f"Invalid cross-attention coverage on row {rows[i]}.")
        adjust, coverage[i] = map_correction(ids, saved_ids[i], deltas[i])
        spread = max(values[0] - values[49], 1e-4)
        for j, strength in enumerate(strengths):
            if strength and coverage[i] >= MIN_SHARED:
                updated = values + strength * spread * adjust
                order = np.argsort(-updated, kind="stable")
                ranked, scores = ids[order], updated[order]
            else:
                ranked, scores = ids, values
            if sparse_weight:
                ranked = ensemble.near.rank_candidates(ranked, scores, near_ids, near_scores, [sparse_weight])[0]
            output[j, i] = ranked[:50]
        if i and i % 2500 == 0:
            print(f"Scored {i:,}/{len(rows):,} queries in {monotonic() - begin:.0f}s", flush=True)
    return output, coverage


def fresh_neighbors(ensemble, rows, *, title=None):
    with np.load(ensemble.root / "proc/holdout.npz", allow_pickle=False) as archive:
        exclusions = np.r_[VAL, NEAR_DEV, rows] if title is None else np.r_[VAL, NEAR_DEV]
        off = archive["pl"][exclusions]
        track_rows = archive["pl"][rows] if title is None else None
    dll = ensemble.near.library(ensemble.root / NEIGHBOR / "near_duplicate_retrieval.so")
    graph = ensemble.near.build_graph(ensemble.root, off, dll, extra_titles=title)
    masks = ensemble.base.masks
    counts = masks["seed_ptr"][rows + 1] - masks["seed_ptr"][rows]
    offsets = np.r_[0, counts.cumsum()].astype(np.int64)
    encoded = np.concatenate([ensemble.base.seeds(row) for row in rows]).astype(np.int32)
    scenarios = masks["scenario"][rows].astype(np.uint8)
    names = graph[-1] if title is not None else np.where(ensemble.near.HAS_TITLE[scenarios], graph[3][track_rows], -1).astype(np.int32)
    return ensemble.near.retrieve_queries(dll, graph, SimpleNamespace(threads=ensemble.threads), offsets, encoded, scenarios, names)[:4]


def select_weight(args, ensemble, corrections, reference_weight, started):
    if args.calibration:
        previous = json.loads(args.calibration.read_text())
        weight = previous["weight"]
        latest = previous["weights"].index(weight)
        if (previous["fit_source"] != CHECKPOINT or previous["selection_rows"] != [60000, SELECTION]
                or previous["confirmation_rows"] != [SELECTION, 65000] or not weight
                or any(values[latest]["score"] <= values[0]["score"] for values in previous["development"].values())):
            raise ValueError("The requested reused strength did not improve both independent calibration splits.")
        print(f"Reusing independently confirmed transfer weight {weight:.2f}", flush=True)
        return weight, previous["development"]
    nearby = fresh_neighbors(ensemble, DEV)
    predictions, _ = collection(ensemble, nearby, corrections, DEV, GRID, reference_weight, original=False, labelled=True)
    section = DEV < SELECTION
    tuning = [scored(ensemble.base, DEV[section], values[section])["overall"] for values in predictions]
    check = [scored(ensemble.base, DEV[~section], values[~section])["overall"] for values in predictions]
    best = max(range(len(GRID)), key=lambda i: (tuning[i]["score"], -i))
    weight = GRID[best] if check[best]["score"] > check[0]["score"] else 0.
    print(f"Selection preferred {GRID[best]:.2f}; independent confirmation froze {weight:.2f} | {monotonic() - started:.1f}s", flush=True)
    return weight, {"selection": tuning, "confirmation": check}


def run(args):
    start = monotonic()
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=False)
    recipe = json.loads((args.root / args.reference_recipe).read_text())
    expected = recipe["validation"]["blended"]["overall"]["score"]
    reference_weight = recipe["selected_weight"]
    if not 0 <= reference_weight <= 1 or (args.reference_recipe == Path(RECIPE) and abs(expected - FROZEN) > 1e-10):
        raise ValueError("The incumbent wide ensemble recipe no longer matches the checked validation reference.")
    ensemble = Ensemble(args.root, recipe["challenger"], args.threads)
    corrections = Corrections(args.root, args.cache)
    weight, development = select_weight(args, ensemble, corrections, reference_weight, start)
    with np.load(args.root / NEIGHBOR / "near_duplicate_expanded_shortlists.npz", allow_pickle=False) as archive:
        if not np.array_equal(archive["rows"], np.r_[NEAR_DEV, VAL]):
            raise ValueError("The archive does not match the original validation rows.")
        validation_nearby = [archive[name][-len(VAL):] for name in ("ids", "scores", "confidence", "exact")]
    weights = tuple(dict.fromkeys((0., weight)))
    predictions, overlap = collection(ensemble, validation_nearby, corrections, VAL, weights, reference_weight,
                                      original=True, labelled=True)
    control = scored(ensemble.base, VAL, predictions[0])
    selected = scored(ensemble.base, VAL, predictions[-1])
    if abs(control["overall"]["score"] - expected) > 1e-10:
        raise ValueError(f"Incumbent replay {control['overall']['score']:.12f} differed from {expected:.12f}.")
    promote = bool(weight and selected["overall"]["score"] > max(args.promote_threshold, control["overall"]["score"]))
    report = {"fit_source": CHECKPOINT, "reference_recipe": str(args.reference_recipe), "selection_rows": [60000, SELECTION],
              "confirmation_rows": [SELECTION, 65000], "validation_rows": [0, 10000], "weights": GRID,
              "calibration_reused": str(args.calibration) if args.calibration else None,
              "development": development, "weight": weight, "promoted": promote,
              "validation": {"incumbent": control, "transferred": selected},
              "validation_queries_with_enough_overlap": int((overlap >= MIN_SHARED).sum()),
              "changed_validation_playlists": int(np.any(predictions[-1] != predictions[0], axis=1).sum()),
              "seconds": monotonic() - start}
    path = args.output / "metrics.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: values["overall"] for key, values in report["validation"].items()}), flush=True)
    if args.submission and promote:
        catalog, playlist_ids, title = test_store(args.root, ensemble.base, args.threads)
        test_store(args.root, ensemble.alt, args.threads)
        rows = np.arange(len(playlist_ids))
        sparse = fresh_neighbors(ensemble, rows, title=title)
        ranked, _ = collection(ensemble, sparse, corrections, rows, (weight,), reference_weight, original=True,
                               labelled=False)
        report["submission_sha256"] = write_submission(args.root, args.submission, ensemble.base, catalog, playlist_ids, ranked[0])
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--submission", type=Path)
    parser.add_argument("--reference-recipe", type=Path, default=Path(RECIPE))
    parser.add_argument("--calibration", type=Path, help="Reuse a transfer weight confirmed on both independent development partitions.")
    parser.add_argument("--cache", type=Path, help="Reuse row-aligned cross-attention predictions of this checkpoint across target ensembles.")
    parser.add_argument("--promote-threshold", type=float, default=0.)
    parser.add_argument("--threads", type=int, default=2, choices=(1, 2))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
