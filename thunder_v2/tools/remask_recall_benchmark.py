"""Make disjoint, freshly masked playlist splits and rerun the frozen native retriever."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq
import torch


COUNTS = np.array([702, 682, 710, 722, 3500, 684])
K = np.array([0, 1, 5, 10, 10, 25])
TITLE = np.array([True, True, False, False, True, True])
SPLITS = (
    ("fit", 10000, 50000, 8400),
    ("selection", 70000, 80000, 2100),
    ("audit", 90000, 110000, 4200),
)
CATALOG = 8_249_131


def scenario_roster(n):
    expected = n * COUNTS / COUNTS.sum()
    counts = expected.astype(int)
    counts[np.argsort(-(expected - counts), kind="stable")[: n - counts.sum()]] += 1
    return np.repeat(np.arange(6), counts)


def build_masks(root, out, splits=SPLITS):
    proc = root / "proc"
    aliases = np.load(proc / "holdout.npz")
    ptr = np.load(proc / "train_indptr.npy", mmap_mode="r")
    idx = np.load(proc / "train_indices.npy", mmap_mode="r")
    titles = (
        pq.read_table(proc / "train_meta.parquet", columns=["title"])
        .column(0)
        .to_pylist()
    )
    orig, old = aliases["pl"], aliases["scenario"]
    train_len = np.diff(ptr)[orig]
    has_title = np.array([bool(titles[p]) for p in orig])
    rng = np.random.default_rng(810781)
    roster, scenes, seeds, hidden, query_titles, roles = [], [], [], [], [], []
    for label, lo, hi, size in splits:
        chosen = set()
        scenarios = scenario_roster(size)
        rng.shuffle(scenarios)
        pools = []
        for s in range(6):
            ok = (
                (train_len[lo:hi] > K[s])
                & (~TITLE[s] | has_title[lo:hi])
                & (old[lo:hi] != s)
            )
            pools.append(iter(rng.permutation(np.flatnonzero(ok) + lo)))
        for s in scenarios:
            for row in pools[s]:
                if row in chosen:
                    continue
                alias = orig[row]
                sequence = idx[ptr[alias] : ptr[alias + 1]]
                if s == 5:
                    pos = np.sort(rng.choice(len(sequence), K[s], replace=False))
                    visible = sequence[pos]
                else:
                    visible = sequence[: K[s]]
                truth = np.setdiff1d(sequence, visible)
                if not len(truth):
                    continue
                chosen.add(row)
                roster.append(row)
                scenes.append(s)
                roles.append(label)
                seeds.append(visible.copy())
                hidden.append(truth.astype(np.int32))
                query_titles.append(titles[alias] if TITLE[s] else None)
                break
            else:
                raise ValueError(f"Insufficient eligible disjoint rows in {label}/{s}")
    roster = np.array(roster)
    scenes = np.asarray(scenes)
    if len(np.unique(orig[roster])) != len(roster) or (old[roster] == scenes).any():
        raise ValueError("Duplicate source playlists or reused scenario")
    packed = np.full((len(seeds), 25), -1, np.int32)
    for i, observed in enumerate(seeds):
        packed[i, : len(observed)] = observed
    offsets = np.r_[0, np.cumsum([len(x) for x in hidden])]
    np.savez_compressed(
        out / "panels.npz",
        rows=roster,
        aliases=orig[roster],
        role=np.array(roles),
        scenario=scenes,
        seeds=packed,
        hid_ptr=offsets,
        hid_idx=np.concatenate(hidden),
    )
    manifest = {
        "seed": 810781,
        "splits": splits,
        "catalog": CATALOG,
        "expected_counts": COUNTS.tolist(),
        "roster_sha256": sha256(roster.astype("<i8").tobytes()).hexdigest(),
        "uses_all_unique_hidden_tracks_in_denominator": True,
        "scope": "native retrieval and new rankers only",
    }
    (out / "split.json").write_text(json.dumps(manifest, indent=2))
    print("Locked query roster", manifest["roster_sha256"], flush=True)
    return seeds, query_titles, packed, aliases, titles


@torch.inference_mode()
def encode(lib, net, seeds, titles):
    tokens, present = lib.title_matrix(titles)
    result = []
    for start in range(0, len(seeds), 384):
        sl = slice(start, start + 384)
        seen = torch.as_tensor(seeds[sl], device="cuda")
        mask = seen >= 0
        with lib.AC():
            q = net.encode(
                seen.clamp_min(0).long(),
                mask,
                torch.as_tensor(tokens[sl], device="cuda"),
                torch.as_tensor(present[sl], device="cuda"),
                mask.sum(1) == 25,
            )
        result.append(q.float().cpu().numpy())
    return np.vstack(result)


@torch.inference_mode()
def native(args, packed, names, aliases, titles):
    base = args.root / "nn/out_v2"
    sys.path.insert(0, str(base))
    import nnlib as lib

    fixture = np.concatenate(
        [np.flatnonzero(aliases["scenario"][:1000] == s)[:5] for s in range(6)]
    )
    raw = np.full((len(fixture), 25), -1, np.int32)
    ptr, idx = aliases["seed_ptr"], aliases["seed_idx"]
    for i, row in enumerate(fixture):
        obs = idx[ptr[row] : ptr[row + 1]]
        raw[i, : len(obs)] = obs
    fixture_names = [
        titles[aliases["pl"][i]] if TITLE[aliases["scenario"][i]] else None
        for i in fixture
    ]
    reference = np.load(base / "q_holdout.npy", mmap_mode="r")[fixture]
    columns = 0
    blocks = []
    proof = []
    for member in range(2):
        ck = lib.load_ckpt(str(base / f"model_{member}.pt"))
        config = ck["args"]
        data = lib.prep(
            idmin=config["idmin"], entmin=config.get("entmin", 3), train=False
        )
        net = (
            lib.Model(
                data, config["d"], config["layers"], config["heads"], config["dropout"]
            )
            .cuda()
            .eval()
        )
        net.load_state_dict(ck["model"])
        del ck
        check = encode(lib, net, raw, fixture_names)
        expected = reference[:, columns : columns + config["d"]]
        rel = np.linalg.norm(check - expected, axis=1) / np.maximum(
            np.linalg.norm(expected, axis=1), 0.01
        )
        if rel.max() > 0.02:
            raise ValueError(f"Archived native query mismatch in member {member}")
        proof.append(float(rel.max()))
        blocks.append(encode(lib, net, packed, names))
        columns += config["d"]
        del net, data
        torch.cuda.empty_cache()
    queries = np.concatenate(blocks, axis=1)
    np.save(args.out / "queries.npy", queries)
    if args.queries_only:
        print("Saved native queries", queries.shape, proof, flush=True)
        return
    q = torch.as_tensor(queries, device="cuda")
    emb = np.load(base / "item_emb.npy", mmap_mode="r")
    bias = np.load(base / "item_bias.npy", mmap_mode="r")
    gallery = torch.empty((CATALOG, columns + 1), dtype=torch.float16, device="cuda")
    for lo in range(0, CATALOG, 65536):
        sl = slice(lo, min(CATALOG, lo + 65536))
        gallery[sl, :columns] = torch.from_numpy(emb[sl].copy()).cuda()
        gallery[sl, columns] = torch.from_numpy(bias[sl].copy()).cuda()
    seed_lists = [s[(s >= 0) & (s < CATALOG)] for s in packed]
    ids, scores = lib.retrieve(
        q,
        gallery,
        torch.from_numpy(bias[:CATALOG].copy()).cuda(),
        seed_lists,
        400,
        bs=96,
    )
    np.savez_compressed(
        args.out / "native.npz", ids=ids, scores=scores, smoke_relative_error=proof
    )
    print(
        "Fresh native rankings",
        ids.shape,
        "reference relative errors",
        proof,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--queries-only", action="store_true")
    p.add_argument(
        "--additional-audit",
        action="store_true",
        help="Reserve 2,100 newly masked identities from a fourth, disjoint window.",
    )
    args = p.parse_args()
    if args.queries_only:
        aliases = np.load(args.root / "proc/holdout.npz")
        titles = (
            pq.read_table(args.root / "proc/train_meta.parquet", columns=["title"])
            .column(0)
            .to_pylist()
        )
        with np.load(args.out / "panels.npz") as panel:
            names = [
                titles[i] if TITLE[s] else None
                for i, s in zip(panel["aliases"], panel["scenario"], strict=True)
            ]
            packed = panel["seeds"]
    else:
        args.out.mkdir(exist_ok=False, parents=True)
        splits = (("lockbox", 80000, 90000, 2100),) if args.additional_audit else SPLITS
        _, names, packed, aliases, titles = build_masks(args.root, args.out, splits)
    native(args, packed, names, aliases, titles)
