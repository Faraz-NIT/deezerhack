"""Render frozen pair and combined baselines, then commit predictions before unsealing."""

import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import xgboost as xgb

from build import COMBINED, ORDINARY, PAIR, SINGLE
from cohort import digest
from train_remasked_recall_union import FEATURES, top


def load_script(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def pair(args, v):
    old = args.previous
    out = args.run
    prev = load_script(old.parent / "train.py", "old_fresh_pair_train")
    source = json.loads((old / "features_provenance.json").read_text())
    assert source["cpp_sha256"] == digest(args.cpp)
    assert source["triplets_sha256"] == digest(args.cpp.with_name("triplets.cpp"))
    ptr, songs, x, ev, depth = prev.prepare(
        SimpleNamespace(root=args.root, out=out, cpp=args.cpp), v
    )
    evidence = json.loads((out / "features_provenance.json").read_text())
    for k in (
        "heldout_digest",
        "donors_digest",
        "donors",
        "gallery_edges",
        "cpp_sha256",
        "triplets_sha256",
    ):
        assert evidence[k] == source[k], k
    frozen = json.loads((old / "lock.json").read_text())
    basepath = args.work / "union/ordinary.ubj"
    assert digest(basepath) == frozen["ordinary_sha256"] == ORDINARY
    original = xgb.Booster(
        model_file=str(basepath), params={"nthread": 3, "device": "cpu"}
    )
    old_scores = np.empty(len(songs), np.float32)
    for j in range(0, len(songs), 100000):
        sl = slice(j, j + 100000)
        old_scores[sl] = original.predict(
            xgb.DMatrix(x[sl], feature_names=list(FEATURES), nthread=3)
        )
    available = (x[:, 2] > 0) | (x[:, 4] > 0) | (x[:, 6] > 0)
    margins = np.log(old_scores.clip(1e-6, 1 - 1e-6) / (1 - old_scores).clip(1e-6))
    base = np.stack(
        [
            top(songs[a:b][available[a:b]], old_scores[a:b][available[a:b]], 50)[0]
            for a, b in zip(ptr[:-1], ptr[1:])
        ]
    )
    output = {"ordinary": base}
    for arm, expected, w in (("pair", PAIR, 0.25), ("single", SINGLE, 0.75)):
        assert (
            digest(old / (arm + ".ubj")) == frozen["models"][arm] == expected
            and frozen["selected"][arm] == w
        )
        model = xgb.Booster(
            model_file=str(old / (arm + ".ubj")), params={"device": "cpu", "nthread": 3}
        )
        new = np.empty_like(old_scores)
        for j in range(0, len(new), 120000):
            sl = slice(j, j + 120000)
            batch = prev.assemble(x[sl], ev[sl], old_scores[sl], arm)
            new[sl] = model.predict(
                xgb.DMatrix(batch, base_margin=margins[sl], nthread=3)
            )
        eligible = available | (ev[:, 0 if arm == "pair" else 3] > 0)
        result = base.copy()
        for i in np.flatnonzero(depth):
            a, b = ptr[i : i + 2]
            score = old_scores[a:b].copy()
            legal = eligible[a:b]
            inherited = available[a:b]
            anchor = score[inherited]
            score[~inherited] = 0.5 * np.partition(anchor, -50)[-50]
            result[i] = top(
                songs[a:b][legal], ((1 - w) * score + w * new[a:b])[legal], 50
            )[0]
        output[arm] = result
    np.savez_compressed(
        out / "pair_ranks.npz", rows=v["rows"], aliases=v["aliases"], **output
    )
    print("Committed pair/ordinary", digest(out / "pair_ranks.npz"), flush=True)


def stronger(args, v):
    old = args.previous
    run = args.run
    out = run / "stronger"
    out.mkdir(exist_ok=True)
    prev = load_script(old.parent / "stronger.py", "previous_als_artist")
    frozen = json.loads((old / "stronger/protocol.json").read_text())["models"]
    ordinary = args.work / "union/ordinary.ubj"
    combo = args.work / "combined/combined.ubj"
    actual = dict(
        ordinary=digest(ordinary),
        combined=digest(combo),
        als=digest(args.als),
        artist=digest(prev.WORK / "artist_album.ubj"),
    )
    assert (
        actual == frozen
        and actual["ordinary"] == ORDINARY
        and actual["combined"] == COMBINED
    )
    np.savez_compressed(out / "panels.npz", **v)
    for fname in ("native.npz", "queries.npy"):
        dest = out / fname
        if not dest.exists():
            dest.symlink_to((run / fname).resolve())
    prev.render_als(
        SimpleNamespace(
            root=args.root,
            lockbox=out,
            model=args.als,
            output=out / "als.npz",
            count=len(v["rows"]),
            row_start=80000,
            row_stop=110000,
        )
    )
    prev.render_artist(out / "panels.npz", out / "artist.npz", len(v["rows"]))
    prev.prepare(
        SimpleNamespace(
            root=args.root,
            fresh=out,
            out=out,
            artist=out / "artist.npz",
            als=out / "als.npz",
        )
    )
    a = xgb.Booster(model_file=str(ordinary), params={"device": "cpu", "nthread": 3})
    b = xgb.Booster(model_file=str(combo), params={"device": "cpu", "nthread": 3})
    x, it, ptr = [
        np.load(out / (k + ".npy"), mmap_mode="r")
        for k in ("features", "ids", "offsets")
    ]
    ordinary_r = []
    equal_r = []
    for st in range(0, len(v["rows"]), 128):
        end = min(st + 128, len(v["rows"]))
        chunk = x[ptr[st] : ptr[end]]
        raw = a.predict(
            xgb.DMatrix(
                np.ascontiguousarray(chunk[:, : len(FEATURES)]),
                feature_names=list(FEATURES),
                nthread=3,
            )
        )
        comb = b.inplace_predict(chunk, validate_features=False)
        for i in range(st, end):
            tracks = it[ptr[i] : ptr[i + 1]]
            sl = slice(ptr[i] - ptr[st], ptr[i + 1] - ptr[st])
            keep = np.any(chunk[sl][:, (2, 4, 6)] > 0, axis=1)
            merged = np.where(keep, 0.5 * (raw[sl] + comb[sl]), comb[sl])
            ordinary_r.append(top(tracks[keep], raw[sl][keep], 50)[0])
            equal_r.append(top(tracks, merged, 50)[0])
    np.savez_compressed(
        out / "ranks.npz",
        rows=v["rows"],
        aliases=v["aliases"],
        ordinary=np.stack(ordinary_r),
        equal_blend=np.stack(equal_r),
    )
    (out / "protocol.json").write_text(
        json.dumps(
            dict(
                models=actual,
                previous_protocol_sha=digest(old / "stronger/protocol.json"),
                ranks_sha=digest(out / "ranks.npz"),
            ),
            indent=2,
        )
    )
    print("Committed previous combined baseline", digest(out / "ranks.npz"), flush=True)


def lock(args, v):
    run = args.run
    with np.load(run / "pair_ranks.npz") as z:
        data = dict(z)
    with np.load(run / "stronger/ranks.npz") as z:
        for k in ("rows", "aliases", "ordinary"):
            np.testing.assert_array_equal(data[k], z[k])
        data["equal_blend"] = z["equal_blend"]
    for k in ("rows", "aliases"):
        np.testing.assert_array_equal(data[k], v[k])
    for method in ("ordinary", "pair", "equal_blend", "single"):
        rank = data[method]
        assert rank.shape == (7000, 50) and rank.min() >= 0 and rank.max() < 8249131
        assert not (np.diff(np.sort(rank, axis=1), axis=1) == 0).any()
        assert not any(
            np.isin(a, s[s >= 0]).any() for a, s in zip(rank, v["seeds"], strict=True)
        )
    np.savez_compressed(run / "blind_ranks.npz", **data)
    rec = {
        k: digest(run / k)
        for k in (
            "blind_ranks.npz",
            "candidate_lists.npz",
            "protocol.json",
            "roster.json",
            "visible.npz",
            "native.npz",
            "queries.npy",
            "pair_ranks.npz",
            "stronger/ranks.npz",
            "stronger/protocol.json",
        )
    }
    (run / "lock.json").write_text(
        json.dumps(
            dict(
                artifacts=rec,
                previous_lock=digest(args.previous / "lock.json"),
                pair_weight=0.25,
                single_weight=0.75,
            ),
            indent=2,
        )
    )
    print("ALL RANKINGS LOCKED", rec["blind_ranks.npz"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("pair", "stronger", "lock"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument(
        "--cpp", type=Path, default=Path("/dev/shm/deezer_recent_round/cf/outside.cpp")
    )
    p.add_argument(
        "--work", type=Path, default=Path("/dev/shm/deezer_public_recall_resume")
    )
    p.add_argument(
        "--als", type=Path, default=Path("/dev/shm/dz-exposure-remask-als/model.npz")
    )
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    a = p.parse_args()
    roster = json.loads((a.run / "roster.json").read_text())
    assert roster["visible"] == digest(a.run / "visible.npz") and roster[
        "protocol"
    ] == digest(a.run / "protocol.json")
    with np.load(a.run / "visible.npz") as z:
        visible = dict(z)
    {"pair": pair, "stronger": stronger, "lock": lock}[a.mode](a, visible)
