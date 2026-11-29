"""Reconstruct released R16 parent scores and apply matched, protected cutoff swaps."""

from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from bag_wider_interest import select_rows
from directional_sequence_control import read_panel, score
from evaluate_retrained_towers import seed_matrix
from item_effect_rerank import rerank
from native_cutoff_eval import FAMILIES, HEADS, MIXES, RESERVE, checked, name, rank
from native_cutoff_prepare import BASE, EXTRA, LIMIT, ROOT, WORK
from native_cutoff_train import CutoffRanker, OUT
from paired_playlist_score import evaluate
from paired_taste_late_retrieval import Taste, catalog_matrices, profiles
from retrain_residual_towers import Gallery, SIZE, cuda
from select_ranker_library import CatalogJoinedStore


TASTE = Path("/dev/shm/dz-paired-taste-r16/results")
DEST = WORK / "r16"
SCOPES = {
    "development": HEADS / "development_60000_65000.npz",
    "fixed": HEADS / "validation.npz",
    "reserve": RESERVE / "reserve_65000_70000.npz",
    "separate": HEADS / "development_70000_80000.npz",
}


@torch.inference_mode()
def deltas(panel, taste, gallery, items, logfreq):
    seeds = seed_matrix(panel)
    out = np.zeros(panel["ids"].shape, np.float32)
    for lo in range(0, len(seeds), 128):
        batch = slice(lo, lo + 128)
        ix = cuda(panel["ids"][batch].clip(min=0)).long()
        query = profiles(taste, gallery, seeds[batch])
        logits = taste.logits(query, items[ix].float(), logfreq[ix]).cpu().numpy()
        for j, length in enumerate(panel["lengths"][batch]):
            if np.any((seeds[lo + j] >= 0) & (seeds[lo + j] < SIZE)):
                vals = logits[j, :length]
                low, mid, high = np.quantile(vals, [0.1, 0.5, 0.9])
                out[lo + j, :length] = ((vals - mid) / max(high - low, 1e-5)).clip(
                    -1.5, 1.5
                )
    return out


def build_heads():
    DEST.mkdir(exist_ok=True)
    gallery = Gallery(
        SimpleNamespace(
            root=ROOT, out=ROOT / "experiment_parallel/research_next/arch_towers/fit"
        )
    )
    del gallery.items, gallery.bias
    torch.cuda.empty_cache()
    taste = Taste("late").cuda().eval()
    state = torch.load(TASTE / "late.pt", map_location="cpu", weights_only=True)
    taste.load_state_dict(state["state"])
    items = catalog_matrices({"late": taste}, gallery)["late"]
    with np.load(ROOT / "feat/item_stats.npz") as stats:
        logfreq = cuda(stats["cnt"][:SIZE]).log1p()
    for scope, path in SCOPES.items():
        panel = read_panel(path)
        delta = deltas(panel, taste, gallery, items, logfreq)
        official = rerank(panel, delta, 0.005)
        if scope != "separate":
            with np.load(TASTE / (scope + "_ranks.npz")) as saved:
                if not np.array_equal(
                    panel["rows"], saved["rows"]
                ) or not np.array_equal(official, saved["late"]):
                    raise ValueError("R16 cached head mismatch for " + scope)
        ids = panel["ids"].copy()
        scores = panel["scores"].copy()
        for j, width in enumerate(panel["lengths"]):
            original = panel["scores"][j, :width]
            vals = (
                original
                + 0.005 * max(1.0e-5, original[0] - original[49]) * delta[j, :width]
            )
            order = np.argsort(-vals, kind="stable")
            ids[j, :width] = ids[j, :width][order]
            scores[j, :width] = vals[order]
        np.savez(
            DEST / (scope + "_head.npz"),
            ids=ids,
            scores=scores,
            final_ids=official,
            rows=panel["rows"],
        )
        print("R16 rebuilt", scope, flush=True)


def panel_for(part):
    data = read_panel(SCOPES[part])
    with np.load(DEST / (part + "_head.npz")) as z:
        if not np.array_equal(data["rows"], z["rows"]):
            raise ValueError("R16 query roster changed")
        for key in ("ids", "scores", "final_ids"):
            data[key] = z[key]
    return data


def dump(file, result):
    (DEST / file).write_text(json.dumps(result, indent=2))


def run():
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.13)
    build_heads()
    torch.cuda.empty_cache()
    training = json.loads((OUT / "training.json").read_text())
    rows = np.r_[np.load(BASE / "rows.npy"), np.load(EXTRA / "rows.npy")]
    if sha256(rows.astype("<i8").tobytes()).hexdigest() != training["rows_sha256"]:
        raise ValueError("Cutoff training roster mismatch")
    store = CatalogJoinedStore(ROOT, LIMIT)
    models = {}
    for arm, item in training["arms"].items():
        p = OUT / (arm + ".pt")
        if sha256(p.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("Checkpoint changed")
        state = torch.load(p, map_location="cpu", weights_only=True)
        model = CutoffRanker(state["quantiles"])
        model.load_state_dict(state["state"])
        models[arm] = model.cuda().eval()
    dev = select_rows(panel_for("development"), 62000, 65000)
    all_cases = [(arm, w) for arm in FAMILIES for w in MIXES]
    candidates, cover = rank(store, models, dev, all_cases)
    halves = [dev["rows"] < 63500, dev["rows"] >= 63500]
    base = [score(dev, dev["final_ids"], mask)["overall"] for mask in halves]
    grid = {
        name(c): [score(dev, v, mask)["overall"] for mask in halves]
        for c, v in candidates.items()
    }
    best = max(all_cases, key=lambda c: (grid[name(c)][0]["score"], -c[1]))
    chosen = best if grid[name(best)][0]["score"] > base[0]["score"] else None
    confirmed = bool(chosen and grid[name(best)][1]["score"] > base[1]["score"])
    report = dict(
        selected=chosen,
        matched_challenger=best,
        confirmed=confirmed,
        development=grid,
        development_parent=base,
        development_coverage=cover,
        separate_provenance="70k-80k is outside these four cutoff models' 36k training and 62-65k selection. Historical parent library fitting and stopping used portions of 70-80k; this is challenger-only out of sample.",
        protected_first_ranks=24,
    )
    checked(dev, {best: candidates[best]})
    np.savez_compressed(
        DEST / "development_ranks.npz",
        rows=dev["rows"],
        parent=dev["final_ids"],
        candidate=candidates[best],
    )
    dump("development.json", report)
    print("locked R16", chosen, best, confirmed, flush=True)
    matched = [(arm, best[1]) for arm in FAMILIES]
    for part in ("fixed", "reserve", "separate"):
        p = panel_for(part)
        if np.intersect1d(rows, p["rows"]).size:
            raise ValueError("Challenger training overlaps " + part)
        outputs, covered = rank(store, models, p, matched)
        checked(p, outputs)
        scored = {
            "parent": score(p, p["final_ids"])["overall"],
            **{c[0]: score(p, v)["overall"] for c, v in outputs.items()},
        }
        report[part] = scored
        report[part + "_paired"] = evaluate(p, outputs[best], 600, 61781)[
            "paired_bootstrap_95pct"
        ]
        if part == "separate":
            # The R13 extension uses the R13 choice's frozen strength, independent of these labels.
            r13 = read_panel(SCOPES[part])
            locked = json.loads((OUT / "development.json").read_text())[
                "matched_development_challenger"
            ]
            r13_out, _ = rank(store, models, r13, [(k, locked[1]) for k in FAMILIES])
            checked(r13, r13_out)
            report["r13_separate"] = {
                "parent": score(r13, r13["final_ids"])["overall"],
                **{c[0]: score(r13, v)["overall"] for c, v in r13_out.items()},
            }
            np.savez_compressed(
                DEST / "r13_separate_ranks.npz",
                rows=r13["rows"],
                parent=r13["final_ids"],
                **{c[0]: v for c, v in r13_out.items()},
            )
        np.savez_compressed(
            DEST / (part + "_ranks.npz"),
            rows=p["rows"],
            parent=p["final_ids"],
            **{c[0]: v for c, v in outputs.items()},
        )
        dump("metrics.json", report)
        print("R16", part, scored[best[0]], flush=True)
    report["passes_all"] = bool(
        confirmed
        and all(
            report[p][best[0]]["score"] > report[p]["parent"]["score"]
            for p in ("fixed", "reserve", "separate")
        )
    )
    dump("metrics.json", report)


if __name__ == "__main__":
    run()
