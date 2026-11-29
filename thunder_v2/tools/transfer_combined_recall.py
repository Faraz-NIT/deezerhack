"""Fit a conditional outsider-versus-incumbent transfer on the released original-mask R16."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import minimize_scalar
from scipy.special import softmax
import xgboost as xgb

from combine_fresh_recall_sources import NEW, source_features
from train_remasked_recall_union import CATALOG, Donors, FEATURES
from transfer_remasked_recall import extract, measure


BASE = Path("/dev/shm/deezer_public_recall_resume")
OUT = BASE / "r16_combined"
ROOT = Path.home() / "dz"
R16 = Path("/dev/shm/dz-paired-taste-r16/results")
ARTIST = Path("/dev/shm/deezer_artist_album_choice/original")
ALS = Path("/dev/shm/dz-exposure-remask-als/original")
SEPARATE = Path("/dev/shm/deezer_native_cutoff_pairs/r16/separate_ranks.npz")
METHODS = ("locked", "combined", "native")
OFFERS = 6
PROTECT = 35
WIDTH = 50 - PROTECT
GATES = (0.0, 0.025, 0.05, 0.1, 0.2)
LENGTH = len(FEATURES) + len(NEW) + 2
PARTS = ("separate", "development", "fixed", "reserve", "test")


def digest(path):
    with path.open("rb") as fp:
        from hashlib import file_digest

        return file_digest(fp, "sha256").hexdigest()


def write(dest, obj):
    tmp = dest.with_suffix(".part.json")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(dest)


def panel(name):
    if name == "separate":
        # Match the key used in the released R16 archives and the original helper.
        cache = OUT / "separate_r16_parent.npz"
        if not cache.is_file():
            with np.load(SEPARATE) as z:
                np.savez(cache, rows=z["rows"], late=z["parent"])
        return extract(ROOT, name, cache)
    return extract(ROOT, name, R16 / (name + "_ranks.npz"))


def render():
    OUT.mkdir(exist_ok=True)
    lock = json.loads((BASE / "combined/locked.json").read_text())
    ordinary = xgb.Booster(
        model_file=str(BASE / "union/ordinary.ubj"),
        params={"device": "cpu", "nthread": 2},
    )
    full = xgb.Booster(
        model_file=str(BASE / "combined/combined.ubj"),
        params={"device": "cpu", "nthread": 2},
    )
    if digest(BASE / "combined/combined.ubj") != lock["weights_sha256"]:
        raise ValueError("Combined ranker digest changed")
    if ordinary.num_features() != len(FEATURES) or full.num_features() != LENGTH - 2:
        raise ValueError("Source schema mismatch")
    als_manifest = json.loads((ALS / "manifest.json").read_text())
    if not als_manifest["complete"]:
        raise ValueError("Incomplete ALS bank")
    sources = {
        "locked": lock["selected"],
        "ordinary_sha256": digest(BASE / "union/ordinary.ubj"),
        "combined_sha256": lock["weights_sha256"],
        "panels": {},
    }
    donors = Donors(ROOT)
    for split in PARTS:
        dest = OUT / (split + "_evidence.npz")
        p = panel(split)
        N = len(p["rows"])
        alias = "calibration" if split == "separate" else split
        af = ALS / (alias + ".npz")
        tf = ARTIST / (split + ".npz")
        if digest(af) != als_manifest["files"][alias]["sha256"]:
            raise ValueError("ALS snapshot mismatch")
        with np.load(af) as f:
            idx = list(f["names"].astype(str)).index("exposure_als")
            if not np.array_equal(f["rows"], p["rows"]):
                raise ValueError("ALS roster mismatch")
            ai, av, direct = f["ids"][idx], f["scores"][idx], f["on_native"][idx]
        with np.load(tf) as f:
            if not np.array_equal(f["rows"], p["rows"]):
                raise ValueError("Artist roster mismatch")
            ti, tv = f["ids"], f["scores"]
            if split == "test":
                official = pq.read_table(
                    ROOT / "proc/test_meta.parquet", columns=["title", "playlist_id"]
                )
                titles = official["title"].to_pylist()
                if not np.array_equal(
                    official["playlist_id"].to_pylist(), f["playlist_ids"]
                ):
                    raise ValueError("Test playlist ordering changed")
        src = "test" if split == "test" else "holdout"
        cache = ROOT / "nn/out_v2"
        native_ids, native_scores, queries = (
            np.load(cache / k, mmap_mode="r")
            for k in (src + "_ix.npy", src + "_sc.npy", "q_" + src + ".npy")
        )
        used_hash = sha256()
        bank = np.empty((N, WIDTH + OFFERS * len(METHODS), LENGTH), np.float16)
        proposal = np.empty((N, len(METHODS), OFFERS), np.int32)
        if direct.shape != (N, 400):
            raise ValueError("Expected direct ALS scores on 400 native songs")
        for start in range(0, N, 128):
            pack = []
            for i in range(start, min(start + 128, N)):
                seed = p["seeds"][i]
                row = p["rows"][i]
                original = native_ids[row]
                valid = (
                    (original >= 0) & (original < CATALOG) & ~np.isin(original, seed)
                )
                native = original[valid][:400]
                sc = native_scores[row][valid][:400]
                if len(native) != 400:
                    raise ValueError("400 original native logits unavailable")
                used_hash.update(native.astype("<i4", copy=False).tobytes())
                ka = (
                    (ai[i] >= 0)
                    & (ai[i] < CATALOG)
                    & np.isfinite(av[i])
                    & ~np.isin(ai[i], seed)
                )
                kt = (
                    (ti[i] >= 0)
                    & (ti[i] < CATALOG)
                    & np.isfinite(tv[i])
                    & ~np.isin(ti[i], seed)
                )
                at, aps, tt, tps = ai[i, ka], av[i, ka], ti[i, kt], tv[i, kt]
                ids, x = donors.row(
                    p["scenario"][i],
                    p["aliases"][i],
                    seed,
                    native,
                    sc,
                    queries[row],
                    (titles[row] or "") if split == "test" else None,
                    np.r_[at, tt, p["parent"][i]],
                )
                extra = source_features(ids, native, direct[i], at, aps, tt, tps)
                pack.append((ids, np.column_stack((x, extra)).astype(np.float16)))
            features = np.concatenate([v for _, v in pack])
            primary = ordinary.inplace_predict(
                np.ascontiguousarray(features[:, : len(FEATURES)]),
                validate_features=False,
            )
            expanded = full.inplace_predict(features, validate_features=False)
            at = 0
            for j, (ids, x) in enumerate(pack):
                i = start + j
                v = primary[at : at + len(ids)]
                u = expanded[at : at + len(ids)]
                at += len(ids)
                old = (x[:, 2] > 0) | (x[:, 4] > 0) | (x[:, 6] > 0)
                all_source = (
                    old | (x[:, len(FEATURES) + 2] > 0) | (x[:, len(FEATURES) + 5] > 0)
                )
                pred, available = {
                    "parent": (v, old),
                    "old_sources": (u, old),
                    "combined": (u, all_source),
                }[lock["selected"]]
                outsider = ~np.isin(ids, p["parent"][i])
                keep = [np.searchsorted(ids, p["parent"][i, PROTECT:])]
                for n, (logit, mask) in enumerate(
                    ((pred, available), (u, all_source), (v, x[:, 2] > 0))
                ):
                    ix = np.flatnonzero(outsider & mask)
                    chosen = ix[np.lexsort((ids[ix], -logit[ix]))[:OFFERS]]
                    if len(chosen) != OFFERS:
                        raise ValueError("Unequal source proposal budgets")
                    proposal[i, n] = ids[chosen]
                    keep.append(chosen)
                ix = np.concatenate(keep)
                bank[i] = np.column_stack((x[ix], v[ix], u[ix]))
            if (start // 128 + 1) % 28 == 0:
                print("rendered", split, min(start + 128, N), flush=True)
        if (
            used_hash.hexdigest()
            != als_manifest["files"][alias]["native_400_id_sha256"]
        ):
            raise ValueError("Native ALS alignment failed")
        np.savez(dest, rows=p["rows"], bank=bank, proposals=proposal)
        sources["panels"][split] = dict(
            rows=[int(p["rows"][0]), int(p["rows"][-1]) + 1],
            artist_sha256=digest(tf),
            als_sha256=digest(af),
            evidence_sha256=digest(dest),
        )
        write(OUT / "sources.json", sources)
        print("packed", split, N, flush=True)


def evidence(split):
    with np.load(OUT / (split + "_evidence.npz")) as f:
        return {k: f[k] for k in f}


def pair_data(panel, features, source, rows, labels=False):
    cells = features["bank"][rows].astype(np.float32)
    n = len(rows)
    offset = WIDTH + source * OFFERS
    challenger = cells[:, offset : offset + OFFERS]
    incumbent = cells[:, :WIDTH]
    left = np.repeat(challenger, WIDTH, axis=1)
    right = np.tile(incumbent, (1, OFFERS, 1))
    ranks = np.tile(np.arange(PROTECT + 1, 51, dtype=np.float32), OFFERS)
    pos = np.repeat(np.arange(1, OFFERS + 1, dtype=np.float32), WIDTH)
    shape = (n, OFFERS * WIDTH, 1)
    # Parent candidate already survived previous rankers. Include the top-tail consensus spread.
    context = [
        np.broadcast_to(w, shape)
        for w in (
            ranks[None, :, None],
            pos[None, :, None],
            incumbent[:, :, -2].max(axis=1)[:, None, None],
            incumbent[:, :, -1].min(axis=1)[:, None, None],
            np.std(incumbent[:, :, -2], axis=1)[:, None, None],
            np.std(challenger[:, :, -1], axis=1)[:, None, None],
        )
    ]
    result = np.concatenate((left, right, left - right, *context), axis=2)
    if not labels:
        return result.reshape(-1, result.shape[-1])
    y = np.zeros((n, OFFERS, WIDTH), np.int8)
    for j, i in enumerate(rows):
        a, b = panel["hid_ptr"][i : i + 2]
        truth = panel["hid_idx"][a:b]
        adds = features["proposals"][i, source]
        y[j] = (
            1
            + np.isin(adds, truth).astype(np.int8)[:, None]
            - np.isin(panel["parent"][i, PROTECT:], truth).astype(np.int8)[None, :]
        )
    return result.reshape(-1, result.shape[-1]), y.ravel()


def actions(p, features, method, ix, model, temperature):
    best = []
    margins = []
    for start in range(0, len(ix), 160):
        val = pair_data(p, features, method, ix[start : start + 160])
        logit = model.inplace_predict(val, predict_type="margin")
        prob = softmax(logit / temperature, axis=1)
        util = (prob[:, 2] - prob[:, 0]).reshape(-1, OFFERS * WIDTH)
        pick = util.argmax(axis=1)
        best.append(pick)
        margins.append(util[np.arange(len(util)), pick])
    return np.concatenate(best), np.concatenate(margins)


def apply(p, features, source, ix, action, cut):
    ranks = p["parent"][ix].copy()
    if cut is None:
        return ranks
    choice, val = action
    hit = np.flatnonzero(val > cut)
    pair = choice[hit]
    ranks[hit, PROTECT + pair % WIDTH] = features["proposals"][
        ix[hit], source, pair // WIDTH
    ]
    return ranks


def fit_and_lock():
    separate = evidence("separate")
    p = panel("separate")
    if not np.array_equal(separate["rows"], p["rows"]):
        raise ValueError("Calibration rows changed")
    train = np.flatnonzero((p["rows"] >= 70000) & (p["rows"] < 75000))
    calibration = np.flatnonzero((p["rows"] >= 75000) & (p["rows"] < 76000))
    threshold = np.flatnonzero((p["rows"] >= 76000) & (p["rows"] < 77000))
    settings = dict(
        objective="multi:softprob",
        num_class=3,
        tree_method="hist",
        device="cuda",
        eta=0.045,
        max_depth=4,
        min_child_weight=50,
        reg_lambda=23.0,
        subsample=0.85,
        colsample_bytree=0.8,
        max_bin=64,
        nthread=2,
        seed=429817,
    )
    result = dict(
        supervised_checksum=sha256(
            p["rows"][train].astype("<i8").tobytes()
        ).hexdigest(),
        supervised_groups=len(train),
        pairs_per_arm=len(train) * OFFERS * WIDTH,
        settings=settings,
        fit=[70000, 75000],
        temperature=[75000, 76000],
        threshold=[76000, 77000],
        untouched_for_admission=[77000, 80000],
        budget="Six outsiders per source, 15 incumbents (original ranks 36 through 50), at most one replacement",
        forced_rule="One highest conditional win-minus-loss action per query; independent of calibrated threshold",
        source_model="Fresh selection fixed parent/ordinary on native, playlist-neighbor and title candidates",
        weights={},
        temperatures={},
    )
    models = []
    for j, arm in enumerate(METHODS):
        x, y = pair_data(p, separate, j, train, labels=True)
        matrix = xgb.QuantileDMatrix(x, label=y, max_bin=64, nthread=2)
        model = xgb.train(settings, matrix, num_boost_round=112)
        del x, y, matrix
        path = OUT / (arm + "_admission.ubj")
        model.save_model(path)
        model.set_param({"device": "cpu", "nthread": 2})
        result["weights"][arm] = digest(path)
        cx, cy = pair_data(p, separate, j, calibration, labels=True)
        m = model.inplace_predict(cx, predict_type="margin")

        def nll(t):
            return -np.log(
                np.maximum(softmax(m / t, axis=1)[np.arange(len(cy)), cy], 1e-10)
            ).mean()

        result["temperatures"][arm] = float(
            minimize_scalar(nll, bounds=(0.65, 2.0), method="bounded").x
        )
        models.append(model)
    first = actions(
        p, separate, 0, threshold, models[0], result["temperatures"]["locked"]
    )
    trials = {}
    for cut in (None, *GATES):
        ranks = apply(p, separate, 0, threshold, first, cut)
        trials[cut] = measure(p, threshold, ranks, p["parent"][threshold])
    # Primary release criterion matches the locked source selection criterion: unweighted macro Recall@50.
    selected = max(
        trials,
        key=lambda k: (
            trials[k]["plain"]["recall"],
            k is None,
            -trials[k]["swaps"]["all"]["slots"],
        ),
    )
    # A threshold producing zero actions is explicitly recorded as no-op.
    if not trials[selected]["swaps"]["all"]["slots"]:
        selected = None
    result.update(
        selected=selected,
        threshold_trials={str(k): v for k, v in trials.items()},
        frozen=True,
    )
    write(OUT / "admission_lock.json", result)
    print("locked gate", selected, "temperature", result["temperatures"], flush=True)


def evaluate_transfer():
    lock = json.loads((OUT / "admission_lock.json").read_text())
    models = []
    for arm in METHODS:
        path = OUT / (arm + "_admission.ubj")
        if digest(path) != lock["weights"][arm]:
            raise ValueError("Admission fit changed after locking")
        models.append(
            xgb.Booster(model_file=str(path), params={"device": "cpu", "nthread": 2})
        )
    sources = json.loads((OUT / "sources.json").read_text())
    report = dict(
        source=sources,
        lock=lock,
        independence="77000–80000 is independent of this transfer fit, temperature, and threshold. The historical R16 library used some of these playlists in earlier studies; original fixed and reserve have also been evaluated before.",
    )
    for part in PARTS:
        cache = OUT / (part + "_evidence.npz")
        if digest(cache) != sources["panels"][part]["evidence_sha256"]:
            raise ValueError("Source candidates changed")
        f = evidence(part)
        p = panel(part)
        if not np.array_equal(f["rows"], p["rows"]):
            raise ValueError("R16 transfer row mismatch")
        subsets = {
            "separate": {"holdback": p["rows"] >= 77000},
            "development": {
                "development_a": p["rows"] < 63500,
                "confirmation": p["rows"] >= 63500,
            },
        }.get(part, {part: np.ones(len(p["rows"]), bool)})
        for key, mask in subsets.items():
            ix = np.flatnonzero(mask)
            base = p["parent"][ix]
            out = {"parent": base}
            for j, arm in enumerate(METHODS):
                action = actions(p, f, j, ix, models[j], lock["temperatures"][arm])
                out[arm] = apply(p, f, j, ix, action, lock["selected"])
                out[arm + "_forced"] = apply(p, f, j, ix, action, -np.inf)
            for ranking in out.values():
                if (
                    not np.array_equal(ranking[:, :PROTECT], base[:, :PROTECT])
                    or np.any(ranking < 0)
                    or np.any(ranking >= CATALOG)
                ):
                    raise ValueError(
                        "Ineligible track or disturbance to protected prefix"
                    )
                if np.any(np.diff(np.sort(ranking, axis=1), axis=1) == 0) or any(
                    np.isin(row, p["seeds"][idx]).any()
                    for row, idx in zip(ranking, ix, strict=True)
                ):
                    raise ValueError("Duplicate or visible prediction")
            if part == "test":
                report[key] = {
                    k: {
                        "changed_playlists": int(np.any(v != base, 1).sum()),
                        "new_slots": int((v != base).sum()),
                    }
                    for k, v in out.items()
                }
            else:
                report[key] = {k: measure(p, ix, v, base) for k, v in out.items()}
            np.savez_compressed(OUT / (key + "_ranks.npz"), rows=p["rows"][ix], **out)
            write(OUT / "metrics.json", report)
            print(
                "evaluated",
                key,
                report[key]["locked"].get("plain", report[key]["locked"]),
                flush=True,
            )
    report["meets_all_checks"] = bool(
        lock["selected"] is not None
        and all(
            report[k]["locked"]["plain"]["recall"]
            > report[k]["parent"]["plain"]["recall"]
            and report[k]["locked"]["official_mix"]["score"]
            > report[k]["parent"]["official_mix"]["score"]
            for k in ("holdback", "confirmation", "fixed", "reserve")
        )
    )
    write(OUT / "metrics.json", report)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("stage", choices=("render", "fit", "evaluate"))
    {"render": render, "fit": fit_and_lock, "evaluate": evaluate_transfer}[
        a.parse_args().stage
    ]()
