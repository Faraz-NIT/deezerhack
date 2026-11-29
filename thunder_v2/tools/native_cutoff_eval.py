"""Evaluate cutoff-local swaps while fixing the native top 24 and all unsupported slots."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from bag_wider_interest import select_rows
from directional_sequence_control import read_panel, score, validate_lists
from native_cutoff_prepare import LIMIT, ROOT
from native_cutoff_train import CutoffRanker, OUT, SEEDS, START, STOP
from paired_playlist_score import evaluate
from select_ranker_library import CatalogJoinedStore
from train_neural_union import build


TMP = Path("/dev/shm")
HEADS = TMP / "deezer_native_sl001_round13_heads"
RESERVE = TMP / "deezer_native_aligned_reserve_r13"
CONTROL = {"fixed": 0.2278138917706327, "reserve": 0.22501685257671422}
FAMILIES = {
    loss + ("_single" if num == 1 else "_bag"): tuple(
        f"{loss}_{s}" for s in SEEDS[:num]
    )
    for num in (1, 2)
    for loss in ("point", "paired")
}
FAMILIES["equal_loss_bags"] = (*FAMILIES["point_bag"], *FAMILIES["paired_bag"])
MIXES = (0.10, 0.30, 0.75, 1.50)


def name(case):
    return f"{case[0]}_{case[1]:.2f}"


def native_order(panel, i):
    length = int(panel["lengths"][i])
    ids, scores = panel["ids"][i, :length], panel["scores"][i, :length]
    weight = panel["near_weights"][i]
    if not weight:
        ordered = ids
    else:
        top = np.argsort(-scores)[:160]
        priors, margins = ids[top], scores[top]
        extra = panel["near_ids"][i]
        valid = (extra >= 0) & (extra < LIMIT)
        if not valid.any():
            ordered = priors
        else:
            extra = extra[valid]
            sparse = panel["near_scores"][i, valid]
            options, idx = np.unique(np.r_[priors, extra], return_inverse=True)
            left, right = np.zeros(len(options)), np.zeros(len(options))
            p, e = idx[: len(priors)], idx[len(priors) :]
            span = margins[0] - margins[-1]
            left[p] = (
                (margins - margins[-1]) / span
                if span > 1e-6
                else 1 - np.arange(len(priors)) / len(priors)
            )
            right[e] = (sparse / sparse[0]) ** 0.65
            priority = np.full(len(options), 320)
            priority[e] = 160 + np.arange(len(e))
            priority[p] = np.arange(len(p))
            ordered = options[
                np.lexsort((options, priority, -(1 - weight) * left - weight * right))
            ]
    if len(ordered) < 50 or not np.array_equal(ordered[:50], panel["final_ids"][i]):
        raise ValueError("Expanded native ordering failed exact top-50 replay")
    return ordered[:STOP]


@torch.inference_mode()
def rank(store, models, panel, cases):
    result = {c: panel["final_ids"].copy() for c in cases}
    support = np.zeros(2, np.int64)
    for lo in range(0, len(panel["rows"]), 192):
        block = panel["rows"][lo : lo + 192]
        matrix, candidates, _, ptr = build(store, block)
        features = np.full(
            (len(block), STOP - START, matrix.shape[-1]), np.nan, np.float16
        )
        sets = []
        for j, tracks in enumerate(candidates):
            full = native_order(panel, lo + j)
            band = full[START:]
            where = np.searchsorted(tracks, band)
            valid = (where < len(tracks)) & (
                tracks[where.clip(max=len(tracks) - 1)] == band
            )
            slots = np.flatnonzero(valid)
            features[j, slots] = matrix[ptr[j] + where[slots]]
            sets.append((full, slots))
            support += np.array([len(slots), len(band)])
        x = torch.as_tensor(features, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            components = {key: model(x).cpu().numpy() for key, model in models.items()}
        predictions = {
            arm: np.mean([components[member] for member in FAMILIES[arm]], axis=0)
            for arm, _ in cases
        }
        for j, (full, slots) in enumerate(sets):
            candidates = full[START:][slots]
            base = -(slots + START - 49) / 16
            for arm, mix in cases:
                correction = predictions[arm][j, slots]
                order = np.argsort(-(base + mix * correction), kind="stable")
                supported_top = slots < 50 - START
                result[arm, mix][lo + j, START + slots[supported_top]] = candidates[
                    order
                ][supported_top]
        if (lo // 192 + 1) % 12 == 0:
            print(
                "scored",
                min(lo + len(block), len(panel["rows"])),
                "of",
                len(panel["rows"]),
                flush=True,
            )
    return result, dict(supported=int(support[0]), available=int(support[1]))


def checked(panel, outputs):
    for top in outputs.values():
        validate_lists(panel, top)
        if top.max() >= LIMIT or not np.array_equal(
            top[:, :START], panel["final_ids"][:, :START]
        ):
            raise ValueError(
                "A scored arm changed a protected slot or selected an ineligible track"
            )


def dump(filename, data):
    (OUT / filename).write_text(json.dumps(data, indent=2))


def main():
    training = json.loads((OUT / "training.json").read_text())
    if len(training["arms"]) != 4:
        raise ValueError("Not all matched seeds finished")
    models = {}
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.10)
    for key, meta in training["arms"].items():
        path = OUT / (key + ".pt")
        if meta["sha256"] != sha256(path.read_bytes()).hexdigest():
            raise ValueError("Weight file changed")
        state = torch.load(path, map_location="cpu", weights_only=True)
        net = CutoffRanker(state["quantiles"])
        net.load_state_dict(state["state"])
        models[key] = net.cuda().eval()
    store = CatalogJoinedStore(ROOT, LIMIT)
    d = select_rows(read_panel(HEADS / "development_60000_65000.npz"), 62000, 65000)
    cases = [(arm, mix) for arm in FAMILIES for mix in MIXES]
    predictions, coverage = rank(store, models, d, cases)
    parts = (d["rows"] < 63500, d["rows"] >= 63500)
    base = [score(d, d["final_ids"], subset)["overall"] for subset in parts]
    grid = {
        name(c): [score(d, v, sub)["overall"] for sub in parts]
        for c, v in predictions.items()
    }
    best = max(cases, key=lambda c: (grid[name(c)][0]["score"], -c[1]))
    selected = best if grid[name(best)][0]["score"] > base[0]["score"] else None
    confirmed = bool(selected and grid[name(best)][1]["score"] > base[1]["score"])
    checked(d, {best: predictions[best]})
    np.savez_compressed(
        OUT / "development_ranks.npz",
        rows=d["rows"],
        parent=d["final_ids"],
        candidate=predictions[best],
    )
    report = dict(
        training=training,
        development_parent=base,
        development=grid,
        selected=selected,
        matched_development_challenger=best,
        confirmed=confirmed,
        development_coverage=coverage,
        selection=[62000, 63500],
        confirmation=[63500, 65000],
        cutoff_band=[25, 100],
        mixes=MIXES,
    )
    dump("development.json", report)
    print("LOCKED", selected, "closest", best, "confirmed", confirmed, flush=True)
    matched = [(arm, best[1]) for arm in FAMILIES]
    for part, path in (
        ("fixed", HEADS / "validation.npz"),
        ("reserve", RESERVE / "reserve_65000_70000.npz"),
    ):
        panel = read_panel(path)
        base_value = score(panel, panel["final_ids"])["overall"]
        if abs(base_value["score"] - CONTROL[part]) > 1e-12:
            raise ValueError("Incorrect deployment parent")
        outputs, coverage = rank(store, models, panel, matched)
        checked(panel, outputs)
        report[part + "_coverage"] = coverage
        report[part] = {
            "parent": base_value,
            **{c[0]: score(panel, v)["overall"] for c, v in outputs.items()},
        }
        report[part + "_paired_locked"] = evaluate(panel, outputs[best], 600, 61781)[
            "paired_bootstrap_95pct"
        ]
        report[part + "_changed"] = {
            c[0]: int(np.any(v != panel["final_ids"], axis=1).sum())
            for c, v in outputs.items()
        }
        np.savez_compressed(
            OUT / (part + "_ranks.npz"),
            rows=panel["rows"],
            parent=panel["final_ids"],
            **{c[0]: v for c, v in outputs.items()},
        )
        dump("metrics.json", report)
        print(part, report[part][best[0]], flush=True)
    released = bool(
        confirmed and all(report[p][best[0]]["score"] > CONTROL[p] for p in CONTROL)
    )
    report["passes_r13_gates"] = released
    dump("metrics.json", report)
    print("released", released, flush=True)


if __name__ == "__main__":
    main()
