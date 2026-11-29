"""Blend newly learned artist/album retrieval with frozen R16 using exact ranks."""

import json

import numpy as np
import xgboost as xgb

from artist_album_recall import Data, WORK, evaluate
from bag_wider_interest import select_rows
from directional_sequence_control import score, validate_lists
from native_cutoff_eval import native_order
from native_cutoff_r16 import panel_for


WEIGHTS = (0.02, 0.05, 0.10, 0.15, 0.25)


def fuse(panel, rankings, cases):
    out = {c: panel["final_ids"].copy() for c in cases}
    for i in range(len(panel["rows"])):
        full = native_order(panel, i)
        for label in rankings:
            challenger = rankings[label][i]
            challenger = challenger[challenger >= 0]
            if not len(challenger):
                continue
            # Top 24 are already protected, including for proposals which also contain these songs.
            added = challenger[~np.isin(challenger, full[:24])]
            pool = np.unique(np.r_[full[24:], added])
            a = np.searchsorted(pool, full[24:])
            b = np.searchsorted(pool, added)
            native = np.zeros(len(pool))
            source = np.zeros(len(pool))
            native[a] = 1 / (15 + np.arange(25, len(full) + 1))
            positions = {int(item): j for j, item in enumerate(challenger, 1)}
            source[b] = [1 / (5 + positions[int(item)]) for item in added]
            priority = np.full(len(pool), 999, dtype=np.int32)
            priority[a] = np.arange(len(a))
            for arm, w in cases:
                if arm != label:
                    continue
                select = np.lexsort((pool, priority, -(1 - w) * native - w * source))[
                    :26
                ]
                out[arm, w][i, 24:] = pool[select]
    for pred in out.values():
        validate_lists(panel, pred)
        if np.any(pred[:, :24] != panel["final_ids"][:, :24]):
            raise ValueError("Protected ranks changed")
    return out


def main():
    dest = WORK / "fusion"
    dest.mkdir(exist_ok=True)
    d = Data()
    config = json.loads((WORK / "metrics.json").read_text())
    n = config["selected_trees"]
    model = xgb.Booster(
        model_file=str(WORK / "artist_album.ubj"),
        params={"device": "cpu", "nthread": 2},
    )
    dev = select_rows(panel_for("development"), 62000, 65000)
    _, proposals = evaluate(d, model, dev["rows"], True, (n,))
    cases = [(label, w) for label in proposals for w in WEIGHTS]
    outputs = fuse(dev, proposals, cases)
    halves = (dev["rows"] < 63500, dev["rows"] >= 63500)
    base = [score(dev, dev["final_ids"], m)["overall"] for m in halves]

    def key(c):
        return f"{c[0]}_{c[1]:.2f}"

    grid = {
        key(c): [score(dev, v, m)["overall"] for m in halves]
        for c, v in outputs.items()
    }
    closest = max(cases, key=lambda c: (grid[key(c)][0]["score"], -c[1]))
    selected = closest if grid[key(closest)][0]["score"] > base[0]["score"] else None
    confirmed = bool(selected and grid[key(closest)][1]["score"] > base[1]["score"])
    report = {
        "development_parent": base,
        "grid": grid,
        "selected": selected,
        "closest": closest,
        "confirmed": confirmed,
        "weights": WEIGHTS,
        "protect": 24,
        "rule": "(1-w)/(15+native_rank) + w/(5+artist_album_rank); first 24 R16 fixed",
    }
    (dest / "development.json").write_text(json.dumps(report, indent=2))
    print("locked artist fusion", selected, closest, confirmed, flush=True)
    for part in ("fixed", "reserve", "separate"):
        panel = panel_for(part)
        if part == "separate":
            _, ranks = evaluate(d, model, panel["rows"], True, (n,))
        else:
            with np.load(WORK / (part + ".npz")) as archive:
                if not np.array_equal(archive["rows"], panel["rows"]):
                    raise ValueError("Mismatched R16 roster")
                ranks = {k: archive[k] for k in archive if k != "rows"}
        metrics = fuse(panel, ranks, [(label, closest[1]) for label in ranks])
        result = {"parent": panel["final_ids"], **{c[0]: v for c, v in metrics.items()}}
        report[part] = {k: score(panel, v)["overall"] for k, v in result.items()}
        np.savez_compressed(dest / (part + "_ranks.npz"), rows=panel["rows"], **result)
        print(
            "artist fusion",
            part,
            {k: v["score"] for k, v in report[part].items()},
            flush=True,
        )
    report["passed"] = bool(
        confirmed
        and all(
            report[p][closest[0]]["score"] > report[p]["parent"]["score"]
            for p in ("fixed", "reserve", "separate")
        )
    )
    (dest / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
