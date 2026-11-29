"""Check whether agreement among five paper-inspired experiments improves the released top 50."""

import json
from pathlib import Path

import numpy as np


MIX = np.array([702, 682, 710, 722, 3500, 684]) / 7000
DISCOUNT = 1 / np.log2(np.arange(2, 52))
IDEAL = np.r_[0, np.cumsum(DISCOUNT)]
ARMS = {
    "library": "personal",
    "donor": "personal",
    "title": "adapted_075",
    "retrieval": "conditional_fixed",
    "autoregression": "residual",
}


def combine(base, arms):
    consensus = base.copy()
    mixture = base.copy()
    for i, parent in enumerate(base):
        predictions = np.vstack([parent, *(v[i] for v in arms)])
        ids, index = np.unique(predictions.ravel(), return_inverse=True)
        index = index.reshape(predictions.shape)
        ranks = np.full((len(predictions), len(ids)), 51)
        ranks[np.arange(len(ranks))[:, None], index] = np.arange(1, 51)
        outsiders = np.flatnonzero(
            (ranks[0] == 51) & (np.sum(ranks[1:] <= 50, axis=0) >= 2)
        )
        victims = np.flatnonzero(
            (ranks[0] >= 41) & (ranks[0] <= 50) & (np.sum(ranks[1:] == 51, axis=0) >= 2)
        )
        if len(outsiders) and len(victims):
            # Add the best-supported outsider and demote the lowest-ranked agreed omission.
            count = (ranks[1:, outsiders] <= 50).sum(0)
            offer = outsiders[
                np.lexsort((ids[outsiders], ranks[1:, outsiders].sum(0), -count))[0]
            ]
            victim = victims[np.argmax(ranks[0, victims])]
            consensus[i, ranks[0, victim] - 1] = ids[offer]
        mean = 0.5 * ranks[0] + 0.5 * ranks[1:].mean(0)
        mixture[i] = ids[np.lexsort((ids, ranks[0], mean))[:50]]
    return {"two_source_swap": consensus, "half_parent_rank_average": mixture}


def harmonic(k):
    return 2 * k[..., 0] * k[..., 1] / np.maximum(1e-30, k.sum(-1))


def evaluate(rows, ranks, base, h):
    obs = np.zeros((len(rows), 2, 2))
    stats = np.zeros(4, int)
    for j, i in enumerate(rows):
        yt = h["hid_idx"][h["hid_ptr"][i] : h["hid_ptr"][i + 1]]
        seed = h["seed_idx"][h["seed_ptr"][i] : h["seed_ptr"][i + 1]]
        a, b = set(base[j]), set(ranks[j])
        gold = set(yt)
        if len(b) != 50 or min(b) < 0 or max(b) >= 8249131 or b.intersection(seed):
            raise ValueError("Invalid ranking")
        stats += [len((b - a) & gold), len((a - b) & gold), len(b - a), int(b != a)]
        hits = np.isin(np.stack([base[j], ranks[j]]), yt)
        obs[j, :, 0] = hits @ DISCOUNT / IDEAL[min(len(gold), 50)]
        obs[j, :, 1] = hits.sum(1) / len(gold)
    draw = np.zeros((1200, 2, 2))
    macro = np.zeros((2, 2))
    rng = np.random.default_rng(199614)
    for s, w in enumerate(MIX):
        sl = obs[h["scenario"][rows] == s]
        macro += w * sl.mean(0)
        for i in range(0, len(draw), 50):
            draw[i : i + 50] += w * sl[rng.integers(len(sl), size=(50, len(sl)))].mean(
                1
            )
    return dict(
        parent=harmonic(macro)[0],
        score=harmonic(macro)[1],
        ndcg=macro[1, 0],
        recall=macro[1, 1],
        paired_95=np.quantile(np.diff(harmonic(draw), axis=1), [0.025, 0.975]).tolist(),
        correct_added=int(stats[0]),
        correct_displaced=int(stats[1]),
        slots=int(stats[2]),
        playlists=int(stats[3]),
    )


def run():
    root = Path(__file__).resolve().parent
    folder = root / "consensus"
    folder.mkdir(exist_ok=True)
    with np.load(root.parent / "dz/proc/holdout.npz") as z:
        h = {
            k: z[k] for k in ("scenario", "hid_idx", "hid_ptr", "seed_idx", "seed_ptr")
        }
    report = dict(
        arms=ARMS,
        primary="two_source_swap",
        secondary="half_parent_rank_average",
        scope="Exploratory ensemble check on the same prior branch evaluation panels. No coefficients fitted.",
    )
    for scope in ("confirmation", "fixed", "reserve"):
        arms = []
        rows = base = None
        for name, key in ARMS.items():
            with np.load(root / name / (scope + "_ranks.npz")) as z:
                if arms and (
                    not np.array_equal(rows, z["rows"])
                    or not np.array_equal(base, z["parent"])
                ):
                    raise ValueError("Parent/row mismatch for " + name)
                rows, base = z["rows"], z["parent"]
                arms.append(z[key])
        results = combine(base, arms)
        report[scope] = {k: evaluate(rows, v, base, h) for k, v in results.items()}
        np.savez_compressed(
            folder / (scope + "_ranks.npz"), rows=rows, parent=base, **results
        )
    (folder / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("confirmation", "fixed", "reserve")}))


if __name__ == "__main__":
    run()
