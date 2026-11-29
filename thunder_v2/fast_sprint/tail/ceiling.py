"""Hindsight bound for a single membership change within the frozen source union."""
import json
from collections import Counter

import numpy as np

from exchange import DISCOUNT, IDCG, OUT, ROOT, contestants, metric, slates


def main():
    with np.load(ROOT / "dz/proc/holdout.npz") as data:
        sp, si, hp, hi, scenarios = [data[k] for k in ("seed_ptr", "seed_idx", "hid_ptr", "hid_idx", "scenario")]
    report = {}
    counts = Counter()
    for panel in ("development_a", "confirmation", "fixed", "reserve"):
        rows, base, rivals = slates(panel)
        observations = []
        gains = 0
        for i, row in enumerate(rows):
            seeds = set(si[sp[row]:sp[row + 1]])
            truth = set(hi[hp[row]:hp[row + 1]])
            options = contestants(base[i], (z[i] for z in rivals), seeds)
            if panel == "development_a":
                counts.update(song for song, _, _ in options)
                continue
            eligible = [pos for song, pos, _ in options if pos < 50 and song not in truth]
            hit = np.fromiter((song in truth for song in base[i]), dtype=np.float64)
            if eligible and any(pos == 50 and song in truth for song, pos, _ in options):
                hit[min(eligible)] = 1
                gains += 1
            observations.append((hit @ DISCOUNT / IDCG[min(50, len(truth))], sum(hit) / len(truth)))
        if panel == "development_a":
            hist = Counter(counts.values())
            report["development_song_exposure"] = {str(n): int(num) for n, num in sorted(hist.items())}
        else:
            report[panel] = {"oracle_improved_queries": gains, **metric(observations, scenarios[rows])}
    (OUT / "diagnostic_ceiling.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
