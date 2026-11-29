"""Check saved top-50 swaps against raw fixed masks and the designated fresh audit."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def main():
    root = Path.home() / "dz"
    out = Path("/dev/shm/deezer_artist_album_choice/admission")
    manifest = json.loads((out / "metrics.json").read_text())
    for model, metadata in manifest["train"].items():
        if (
            metadata["sha256"]
            != sha256((out / (model + ".ubj")).read_bytes()).hexdigest()
        ):
            raise ValueError("Weight digest differs")
    with np.load(root / "proc/holdout.npz") as z:
        hi, ptr, sc, sd, sp = (
            z[k] for k in ("hid_idx", "hid_ptr", "scenario", "seed_idx", "seed_ptr")
        )
    q = Path("/dev/shm/deezer_public_recall_resume/fresh/panels.npz")
    with np.load(q) as z:
        fresh_rows = z["rows"]
        role = z["role"]
        fhi = z["hid_idx"]
        fptr = z["hid_ptr"]
        fsc = z["scenario"]
        fseeds = z["seeds"]
    mass = np.array([702, 682, 710, 722, 3500, 684]) / 7000
    disc = 1 / np.log2(np.arange(2, 52))
    ideal = np.r_[0.0, np.cumsum(disc)]
    verification = {}
    for part in (
        "fresh_native",
        "separate",
        "development_a",
        "confirmation",
        "fixed",
        "reserve",
    ):
        with np.load(out / (part + "_ranks.npz")) as f:
            rows = f["rows"]
            base = f["parent"]
            systems = {k: f[k] for k in f if k != "rows"}
        if part == "fresh_native":
            lookup = np.flatnonzero(role == "audit")
            if not np.array_equal(fresh_rows[lookup], rows):
                raise ValueError("Wrong fresh audit roster")
            truth = [set(fhi[fptr[i] : fptr[i + 1]].tolist()) for i in lookup]
            seen = [set(fseeds[i][fseeds[i] >= 0].tolist()) for i in lookup]
            scenario = fsc[lookup]
        else:
            truth = [set(hi[ptr[i] : ptr[i + 1]].tolist()) for i in rows]
            seen = [set(sd[sp[i] : sp[i + 1]].tolist()) for i in rows]
            scenario = sc[rows]
        verification[part] = {}
        for name, pred in systems.items():
            if (
                pred.min() < 0
                or pred.max() >= 8249131
                or not np.array_equal(pred[:, :44], base[:, :44])
            ):
                raise ValueError("Bad protected prefix")
            measures = np.empty((len(rows), 2))
            swaps = gain = loss = 0
            for i, (song_ids, before, hidden, seeds) in enumerate(
                zip(pred, base, truth, seen, strict=True)
            ):
                proposed = set(song_ids.tolist())
                old = set(before.tolist())
                if len(proposed) != 50 or seeds & proposed:
                    raise ValueError("Invalid top50")
                extra = proposed - old
                removed = old - proposed
                if len(extra) > 1:
                    raise ValueError("Invalid action budget")
                swaps += bool(extra)
                gain += len(extra & hidden)
                loss += len(removed & hidden)
                hits = np.array([p in hidden for p in song_ids])
                measures[i] = (
                    hits @ disc / ideal[min(len(hidden), 50)],
                    hits.sum() / len(hidden),
                )
            n, r = mass @ np.array(
                [measures[scenario == j].mean(axis=0) for j in range(6)]
            )
            score = 2 * n * r / (n + r)
            value = manifest[part][name]
            if abs(value["score"] - score) > 1e-12 or (swaps, gain, loss) != tuple(
                value["all"][k] for k in ("swaps", "correct_added", "correct_displaced")
            ):
                raise ValueError("Membership evidence or score mismatch")
            verification[part][name] = dict(
                score=score, swaps=swaps, correct_added=gain, correct_displaced=loss
            )
    (out / "independent_audit.json").write_text(json.dumps(verification, indent=2))
    print(
        "Verified three weight digests, six evaluation rosters and 24 ranked systems."
    )


if __name__ == "__main__":
    main()
