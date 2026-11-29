"""Create one sealed 7,000-playlist replication roster before scoring."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq

from cohort import ORDINARY, digest
from remask_recall_benchmark import COUNTS, K, TITLE, native, scenario_roster


SEED = 2026112951
OLD_VISIBLE = "31cfed6887bbe1a0ffc5551f19407f7d58320bedbd43d8fefbba8daa5d4a7cee"
PRIOR = "2d32852b32a6d10b49d0295e4c3af306432c830f785de60eeda70d765578a287"
PAIR = "34fa8a5abc85056b51dad70de5fd5a0789b469a05b5522ac86546848ed1be970"
SINGLE = "326e477cf310a1edba0d35eab0db25949a011a321abd9190dc08acaf1f979e64"
COMBINED = "6b953725969c01818c96599743d91b32a5336a2c62919564c60bd4ee140ed21e"


def main(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    old = args.previous
    prior_file = old.parent / "prior_aliases.npz"
    frozen = json.loads((old / "lock.json").read_text())
    assert digest(old / "visible.npz") == OLD_VISIBLE and digest(prior_file) == PRIOR
    assert frozen["ordinary_sha256"] == ORDINARY and digest(args.ordinary) == ORDINARY
    assert frozen["models"]["pair"] == digest(old / "pair.ubj") == PAIR
    assert frozen["models"]["single"] == digest(old / "single.ubj") == SINGLE
    assert frozen["selected"]["pair"] == 0.25 and frozen["selected"]["single"] == 0.75
    with np.load(old / "visible.npz") as z:
        used = z["aliases"]
    with np.load(prior_file) as z:
        prior = np.concatenate([z[k] for k in z.files])
    excluded = np.r_[prior, used]
    assert (
        len(prior) == 22800 and len(used) == 10500 and len(np.unique(excluded)) == 33300
    )
    proto = dict(
        primary="frozen pair vs frozen ordinary on one additional 7,000-query panel",
        secondaries=[
            "frozen pair vs frozen previously combined 50/50 ALS and artist blend",
            "frozen pair vs previous single-seed (.75), unequal selected weights",
        ],
        seed=SEED,
        count=7000,
        row_range=[80000, 110000],
        official_counts=COUNTS.tolist(),
        ordinary=ORDINARY,
        pair=PAIR,
        single=SINGLE,
        combined=COMBINED,
        weights={"pair": 0.25, "single": 0.75},
        prior_file_sha=PRIOR,
        prior_visible_sha=OLD_VISIBLE,
        original_recipe_sha=digest(old / "lock.json"),
        infer="Pairwise scenario-stratified bootstrap, 4,000 draws, percentile intervals and fraction above zero. Complete hidden tracks used in recall denominator.",
        candidate_depth=64,
        scope="Independent new identities for these remasked experiments. Frozen ordinary benchmark, not R16 or the public leaderboard.",
    )
    (out / "protocol.json").write_text(json.dumps(proto, indent=2))
    proc = args.root / "proc"
    with np.load(proc / "holdout.npz") as z:
        h = {k: z[k] for k in ("pl", "scenario", "seed_ptr", "seed_idx")}
    aliases = h["pl"]
    assert len(aliases) == len(np.unique(aliases)) == 110000
    ptr = np.load(proc / "train_indptr.npy", mmap_mode="r")
    tracks = np.load(proc / "train_indices.npy", mmap_mode="r")
    names = pq.read_table(proc / "train_meta.parquet", columns=["title"])[
        "title"
    ].to_pylist()
    lengths = np.diff(ptr)[aliases]
    has = np.array([bool(names[j]) for j in aliases])
    eligible = (np.arange(len(aliases)) >= 80000) & (~np.isin(aliases, excluded))
    assert eligible.sum() == 17400
    rng = np.random.default_rng(SEED)
    scenes = scenario_roster(7000)
    rng.shuffle(scenes)
    pools = [
        iter(
            rng.permutation(
                np.flatnonzero(
                    eligible
                    & (lengths > K[s])
                    & ((~TITLE[s]) | has)
                    & (h["scenario"] != s)
                )
            )
        )
        for s in range(6)
    ]
    selected = set()
    rows = []
    seeds = []
    truth = []
    titles = []
    for sc in scenes:
        for r in pools[sc]:
            if r in selected:
                continue
            a = aliases[r]
            songs = tracks[ptr[a] : ptr[a + 1]]
            obs = (
                songs[np.sort(rng.choice(len(songs), 25, replace=False))]
                if sc == 5
                else songs[: K[sc]]
            )
            gold = np.setdiff1d(songs, obs)
            if not len(gold):
                continue
            selected.add(r)
            rows.append(r)
            seeds.append(obs)
            truth.append(gold)
            titles.append(names[a] if TITLE[sc] else None)
            break
        else:
            raise ValueError(
                "Insufficient eligible unused playlists for scenario " + str(sc)
            )
    rows = np.array(rows)
    seeds_packed = np.full((len(rows), 25), -1, np.int32)
    for j, x in enumerate(seeds):
        seeds_packed[j, : len(x)] = x
    assert (
        len(np.unique(aliases[rows])) == 7000
        and not np.intersect1d(aliases[rows], excluded).size
    )
    assert (h["scenario"][rows] != scenes).all()
    np.testing.assert_array_equal(np.bincount(scenes, minlength=6), COUNTS)
    np.savez_compressed(
        out / "visible.npz",
        rows=rows,
        aliases=aliases[rows],
        seeds=seeds_packed,
        scenario=scenes,
        role=np.full(len(rows), "replication"),
    )
    np.savez_compressed(
        out / "sealed.npz",
        rows=rows,
        hid_ptr=np.r_[0, np.cumsum(list(map(len, truth)))],
        hid_idx=np.concatenate(truth),
    )
    roster = dict(
        protocol=digest(out / "protocol.json"),
        visible=digest(out / "visible.npz"),
        sealed=digest(out / "sealed.npz"),
        rows=7000,
        prior_aliases=len(excluded),
        overlap=0,
        eligible_pre_mask=int(eligible.sum()),
    )
    (out / "roster.json").write_text(json.dumps(roster, indent=2))
    print("Committed roster", roster, flush=True)
    native(
        SimpleNamespace(root=args.root, out=out, queries_only=False),
        seeds_packed,
        titles,
        h,
        names,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--ordinary", type=Path, required=True)
    main(p.parse_args())
