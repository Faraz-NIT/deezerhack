"""Verify RecSys 2025 top-50 comparisons against the original hidden sets."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from nonparam_gc.audit import compare, DISCOUNT, IDCG


def run(folder, path):
    with np.load(path) as h:
        s, sp, sx, hp, hx = (
            h[k] for k in ("scenario", "seed_ptr", "seed_idx", "hid_ptr", "hid_idx")
        )
    original = json.loads((folder / "metrics.json").read_text())
    audit = {}
    for part, bounds in (
        ("confirmation", (63500, 65000)),
        ("fixed", (0, 10000)),
        ("reserve", (65000, 70000)),
    ):
        with np.load(folder / (part + "_ranks.npz")) as z:
            rows = z["rows"]
            if not np.array_equal(rows, np.arange(*bounds)):
                raise ValueError(f"Unexpected row IDs for {part}")
            ranks = {k: z[k] for k in z.files if k != "rows"}
        values = {k: np.empty((len(rows), 2)) for k in ranks}
        counts = {k: np.zeros(2, int) for k in ranks}
        for j, row in enumerate(rows):
            visible = set(sx[sp[row] : sp[row + 1]])
            hidden = set(hx[hp[row] : hp[row + 1]])
            base = set(ranks["parent"][j])
            for k, v in ranks.items():
                out = set(v[j])
                if (
                    len(out) != 50
                    or out & visible
                    or min(out) < 0
                    or max(out) >= 8_249_131
                ):
                    raise ValueError((part, k, row))
                hits = np.asarray([int(item in hidden) for item in v[j]])
                values[k][j] = (
                    hits @ DISCOUNT / IDCG[min(50, len(hidden))],
                    hits.sum() / len(hidden),
                )
                counts[k] += [len((out - base) & hidden), len((base - out) & hidden)]
        audit[part] = {}
        for k in ranks.keys() - {"parent"}:
            rec = compare(s[rows], np.stack((values["parent"], values[k]), axis=1))
            rec["correct_added"], rec["correct_displaced"] = map(int, counts[k])
            if abs(
                rec["harmonics"][1] - original[part][k]["harmonic"]
            ) > 1e-11 or counts[k].tolist() != [
                original[part][k]["gained"],
                original[part][k]["displaced"],
            ]:
                raise ValueError((part, k, "independent replay mismatch"))
            audit[part][k] = rec
    (folder / "independent_audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument(
        "--holdout", type=Path, default=Path("thunder_v2/dz/proc/holdout.npz")
    )
    a = p.parse_args()
    run(a.folder, a.holdout)
