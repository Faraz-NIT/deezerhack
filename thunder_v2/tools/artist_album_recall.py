"""Learn track choice within visible artists/albums, with disjoint raw donor splits."""

from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np
import xgboost as xgb


ROOT = Path.home() / "dz"
WORK = Path("/dev/shm/deezer_artist_album_choice")
LIMIT = 8_249_131
MAX_CAND = 192
FIT = 20000
SEED = 7310841
SEED_COUNTS = np.array([1, 5, 10, 10, 25])
SCENARIO_MASS = np.array([682, 710, 722, 3500, 684], float)


def signed(x):
    return sha256(np.asarray(x, dtype="<i8").tobytes()).hexdigest()


class Index:
    def __init__(self, track, entity, frequency):
        ok = entity[track] >= 0
        track = track[ok]
        group = entity[track]
        order = np.lexsort((track, -frequency[track], group))
        self.tracks = track[order]
        self.entity = group[order]
        self.rank = np.full(LIMIT, -1, np.int32)
        positions = np.arange(len(order), dtype=np.int32)
        begin = np.r_[True, self.entity[1:] != self.entity[:-1]]
        self.rank[self.tracks] = positions - np.maximum.accumulate(
            np.where(begin, positions, 0)
        )

    def neighborhood(self, groups, width):
        values = np.unique(groups[groups >= 0])
        lo = np.searchsorted(self.entity, values, "left")
        hi = np.searchsorted(self.entity, values, "right")
        return [
            self.tracks[a : min(a + width, b)]
            for a, b in zip(lo, hi, strict=True)
            if b > a
        ]


def affinity(table, mask, query, items, width):
    present = query[mask[query]]
    if not len(present):
        return np.zeros((len(items), 2), np.float32)
    a = table[present, :width].astype(np.float32)
    b = table[items, :width].astype(np.float32)
    a /= np.maximum(1e-8, np.linalg.norm(a, axis=1, keepdims=True))
    b /= np.maximum(1e-8, np.linalg.norm(b, axis=1, keepdims=True))
    similarity = b @ a.T
    return np.column_stack((similarity.max(axis=1), similarity.mean(axis=1)))


class Data:
    def __init__(self, catalog_only=False):
        proc = ROOT / "proc"

        def get(key):
            return np.load(proc / (key + ".npy"), mmap_mode="r")

        self.ptr = get("train_indptr")
        self.tracks = get("train_indices")
        self.artist = get("track_artist")[:LIMIT]
        self.album = get("track_album")[:LIMIT]
        self.pop = get("track_poprank")[:LIMIT]
        self.collab = get("collab_i8")
        self.known_c = get("collab_scale") > 0
        self.audio = get("audio_pca128")
        self.known_a = get("audio_has").astype(bool)
        with np.load(proc / "holdout.npz") as z:
            self.h = {
                k: z[k]
                for k in (
                    ("pl",)
                    if catalog_only
                    else (
                        "pl",
                        "seed_ptr",
                        "seed_idx",
                        "hid_ptr",
                        "hid_idx",
                        "scenario",
                    )
                )
            }
        allowed = np.ones(len(self.ptr) - 1, bool)
        allowed[self.h["pl"]] = False
        allowed &= np.diff(self.ptr) >= 6
        rng = np.random.default_rng(SEED)
        roster = rng.choice(
            np.flatnonzero(allowed), 160000 + FIT + 2000 + 4000, replace=False
        )
        self.fit, self.tune, self.test = (
            roster[160000 : 160000 + FIT],
            roster[-6000:-4000],
            roster[-4000:],
        )
        if (
            len(np.unique(roster)) != len(roster)
            or np.intersect1d(roster, self.h["pl"]).size
        ):
            raise ValueError("Overlap between raw donor partitions or legacy holdout")
        self.freq = np.zeros(LIMIT, np.int32)
        for block in np.array_split(roster[:160000], 160):
            ids = np.concatenate(
                [np.unique(self.tracks[self.ptr[q] : self.ptr[q + 1]]) for q in block]
            )
            ids, n = np.unique(ids[(ids >= 0) & (ids < LIMIT)], return_counts=True)
            self.freq[ids] += n.astype(np.int32)
        kept = np.flatnonzero(self.freq > 0).astype(np.int32)
        self.ai = Index(kept, self.artist, self.freq)
        self.li = Index(kept, self.album, self.freq)
        roster_path = WORK / "rosters.npz"
        if roster_path.exists():
            with np.load(roster_path) as saved:
                if not np.array_equal(
                    roster,
                    np.concatenate(
                        [saved[k] for k in ("counts", "fit", "tuning", "independent")]
                    ),
                ):
                    raise ValueError("Raw donor roster changed")
        else:
            np.savez_compressed(
                roster_path,
                counts=roster[:160000],
                fit=self.fit,
                tuning=self.tune,
                independent=self.test,
            )
        self.description = {
            "donors_for_popularity": 160000,
            "supervised_donors": FIT,
            "tuning_playlists": 2000,
            "independent_playlists": 4000,
            "frequency_catalog": len(kept),
            "roster_sha256": signed(roster),
            "initial_rng": SEED,
            "seeded_scenarios_only": True,
            "catalog_index": "tracks observed in the disjoint 160k popularity donors",
            "features": "popularity; artist and album support, frequency & rank; 32 collaborative / 16 audio dimensions; seed affinity; occurrence in final seed",
        }

    def mask(self, pid):
        # Every roster gets the same masking law. Each identity has its own deterministic seed.
        rng = np.random.default_rng([int(pid), SEED])
        tracks = self.tracks[self.ptr[pid] : self.ptr[pid + 1]]
        s = int(rng.choice(5, p=SCENARIO_MASS / SCENARIO_MASS.sum()))
        k = SEED_COUNTS[s]
        if len(tracks) <= k:
            s = 3 if len(tracks) > 10 else 1 if len(tracks) > 5 else 0
            k = SEED_COUNTS[s]
        take = (
            np.sort(rng.choice(len(tracks), k, replace=False))
            if s == 4
            else np.arange(k)
        )
        seeds = tracks[take]
        truth = np.setdiff1d(tracks, seeds)
        return seeds, truth

    def candidates(self, seeds):
        q = seeds[(seeds >= 0) & (seeds < LIMIT)]
        if not len(q):
            return np.empty(0, np.int32), np.empty((0, 20), np.float32)
        artist, album = self.artist[q], self.album[q]
        options = self.ai.neighborhood(artist, 40) + self.li.neighborhood(album, 32)
        ids = (
            np.setdiff1d(np.concatenate(options), q)
            if options
            else np.empty(0, np.int32)
        )
        if not len(ids):
            return ids, np.empty((0, 20), np.float32)
        # Per-entity within-catalog ranks avoid one prolific artist taking the whole pool.
        a = self.artist[ids, None] == artist[None, :]
        a &= artist[None, :] >= 0
        b = self.album[ids, None] == album[None, :]
        b &= album[None, :] >= 0
        fa, fb = a.sum(1), b.sum(1)
        ar, br = self.ai.rank[ids], self.li.rank[ids]
        budget = np.maximum(
            fa / (1 + np.maximum(ar, 0)), 1.15 * fb / (1 + np.maximum(br, 0))
        )
        use = np.lexsort((ids, -self.freq[ids], -budget))[:MAX_CAND]
        ids = ids[use]
        fa = fa[use]
        fb = fb[use]
        a = a[use]
        b = b[use]
        ca = affinity(self.collab, self.known_c, q, ids, 32)
        au = affinity(self.audio, self.known_a, q, ids, 16)
        F = np.column_stack(
            (
                np.log1p(self.freq[ids]),
                np.log1p(np.maximum(self.pop[ids], 0)),
                np.log1p(np.maximum(ar[use], 0)),
                np.log1p(np.maximum(br[use], 0)),
                fa,
                fb,
                fa / len(q),
                fb / len(q),
                a[:, -1],
                b[:, -1],
                a[:, 0],
                b[:, 0],
                np.full(len(ids), len(q)),
                np.full(len(ids), len(np.unique(artist)) / len(q)),
                budget[use],
                self.known_c[ids],
                ca,
                au,
            )
        ).astype(np.float32)
        return ids, F

    def query(self, row, legacy):
        if not legacy:
            return self.mask(row)
        hp, sp = self.h["hid_ptr"], self.h["seed_ptr"]
        return self.h["seed_idx"][sp[row] : sp[row + 1]], self.h["hid_idx"][
            hp[row] : hp[row + 1]
        ]


def pack(data, rows):
    values = []
    labels = []
    for i, row in enumerate(rows):
        seed, y = data.query(row, False)
        if not len(y):
            continue
        items, x = data.candidates(seed)
        if len(items):
            values.append(x)
            labels.append(np.isin(items, y))
        if (i + 1) % 5000 == 0:
            print("prepared", i + 1, "supervised donors", flush=True)
    return np.concatenate(values), np.concatenate(labels)


def evaluate(data, model, rows, legacy, rounds, parent=None):
    systems = ["popularity"] + [f"trees_{n}" for n in rounds]
    totals = {s: [] for s in systems}
    saved = {s: np.full((len(rows), 100), -1, np.int32) for s in systems}
    for begin in range(0, len(rows), 160):
        material = []
        for row in rows[begin : begin + 160]:
            seeds, truth = data.query(row, legacy)
            ids, x = data.candidates(seeds)
            material.append((ids, x, np.unique(truth), len(seeds)))
        if any(len(x) for _, x, _, _ in material):
            F = np.concatenate([m[1] for m in material])
            scores = {
                f"trees_{n}": model.inplace_predict(F, iteration_range=(0, n))
                for n in rounds
            }
            scores["popularity"] = F[:, 0]
        else:
            scores = {k: np.empty(0) for k in systems}
        offset = 0
        for j, (ids, x, y, nseeds) in enumerate(material):
            for k, v in scores.items():
                pred = ids[np.lexsort((ids, -v[offset : offset + len(ids)]))[:100]]
                saved[k][begin + j, : len(pred)] = pred
                if len(y) and nseeds:
                    hit = np.isin(pred, y)
                    h50 = hit[:50].sum()
                    novel = (
                        0
                        if parent is None
                        else np.count_nonzero(hit & ~np.isin(pred, parent[begin + j]))
                    )
                    totals[k].append(
                        [
                            h50 / len(y),
                            hit.sum() / len(y),
                            h50,
                            hit.sum(),
                            np.isin(ids, y).sum() / len(y),
                            novel,
                            len(y),
                        ]
                    )
            offset += len(x)
    report = {}
    for k, v in totals.items():
        a = np.asarray(v)
        long = a[:, 6] > 50
        report[k] = dict(
            evaluated=len(a),
            long_hidden=int(long.sum()),
            recall50=a[:, 0].mean(),
            recall100=a[:, 1].mean(),
            hits50=int(a[:, 2].sum()),
            hits100=int(a[:, 3].sum()),
            pool_oracle_recall=a[:, 4].mean(),
            long_recall50=a[long, 0].mean(),
            long_recall100=a[long, 1].mean(),
            hits100_outside_parent=int(a[:, 5].sum()),
        )
    return report, saved


def main():
    start = monotonic()
    WORK.mkdir(exist_ok=True)
    data = Data()
    F, y = pack(data, data.fit)
    dm = xgb.QuantileDMatrix(F, label=y, max_bin=64, nthread=2)
    model = xgb.train(
        dict(
            objective="binary:logistic",
            tree_method="hist",
            device="cuda",
            eta=0.06,
            max_depth=5,
            min_child_weight=40,
            reg_lambda=12.0,
            subsample=0.85,
            colsample_bytree=0.85,
            nthread=2,
            max_bin=64,
            seed=SEED,
        ),
        dm,
        num_boost_round=128,
    )
    path = WORK / "artist_album.ubj"
    model.save_model(path)
    model.set_param({"device": "cpu", "nthread": 2})
    report = dict(
        training=data.description,
        supervised_candidates=len(y),
        positive_candidates=int(y.sum()),
        model_sha256=sha256(path.read_bytes()).hexdigest(),
    )
    del dm, F, y
    calibration, _ = evaluate(data, model, data.tune, False, (48, 96, 128))
    chosen = max(
        (48, 96, 128), key=lambda n: (calibration["trees_" + str(n)]["recall100"], -n)
    )
    report.update(tuning=calibration, selected_trees=chosen)
    print("Locked donor calibration", chosen, flush=True)
    test, ranked = evaluate(data, model, data.test, False, [chosen])
    report["untouched_donors"] = test
    np.savez_compressed(WORK / "independent.npz", rows=data.test, **ranked)
    print("Independent fresh donors", test, flush=True)
    for part, rows in (
        ("fixed", np.arange(10000)),
        ("reserve", np.arange(65000, 70000)),
    ):
        with np.load(
            Path("/dev/shm/dz-paired-taste-r16/results") / (part + "_ranks.npz")
        ) as z:
            if not np.array_equal(rows, z["rows"]):
                raise ValueError("R16 parent mismatch")
            parent = z["late"]
        scores, pred = evaluate(data, model, rows, True, [chosen], parent)
        report[part] = scores
        np.savez_compressed(WORK / (part + ".npz"), rows=rows, **pred)
    report["seconds"] = monotonic() - start
    (WORK / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
