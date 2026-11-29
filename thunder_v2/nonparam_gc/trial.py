"""Evaluate k=2 frozen-pair re-ranking on the exact released Deezer R16 top 120."""

import argparse
import ctypes
import json
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np
from scipy import sparse
from scipy.special import expit

from r16_frozen_head_fusion import read_heads


LIMIT = 8_249_131
MIX = np.array([702, 682, 710, 722, 3500, 684]) / 7000
DISCOUNT = 1 / np.log2(np.arange(2, 52))
IDEAL = np.r_[0.0, DISCOUNT.cumsum()]
WEIGHTS = (0.0, 0.01, 0.025, 0.05, 0.1)


def write(path, data):
    stage = path.with_suffix(".tmp")
    stage.write_text(json.dumps(data, indent=2) + "\n")
    stage.replace(path)


def graphs(root):
    proc = root / "proc"
    hold = np.load(proc / "holdout.npz")["pl"]
    ptr = np.load(proc / "train_indptr.npy")
    idx = np.load(proc / "train_indices.npy")
    keep = np.ones(len(ptr) - 1, bool)
    keep[hold] = False
    donor_ids = np.flatnonzero(keep)
    raw = sparse.csr_matrix(
        (np.ones(len(idx), np.float32), idx, ptr), shape=(len(keep), int(idx.max()) + 1)
    )
    graph = raw[keep, :LIMIT].tocsr()
    graph.sum_duplicates()
    graph.data.fill(1.0)
    inv = graph.T.tocsr()
    seed_degree = np.diff(inv.indptr)
    item_degrees = np.asarray(inv @ np.diff(graph.indptr).astype(np.float64))
    donor_degrees = np.asarray(graph @ seed_degree.astype(np.float64))
    return graph, inv, seed_degree, item_degrees, donor_degrees, donor_ids


def two_hop(lib, query_ids, qptr, qidx, target, degrees, seed_degree, fold, threads):
    rows = np.ascontiguousarray(query_ids, np.int32)
    raw = [rows, qptr, qidx, target.indptr, target.indices]
    raw = [np.ascontiguousarray(a, np.int32) for a in raw]
    ids = np.empty((len(rows), 2), np.int32)
    weights = np.empty((len(rows), 2), np.float32)
    arrays = [
        *raw,
        np.ascontiguousarray(degrees, np.float64),
        np.ascontiguousarray(seed_degree, np.int32),
        ids,
        weights,
    ]
    lib.neighbors(
        len(rows),
        len(degrees),
        threads,
        int(fold),
        *[ctypes.c_void_p(a.ctypes.data) for a in arrays],
    )
    if (
        not np.all((weights >= 0) & (weights <= 1))
        or ids.min() < 0
        or ids.max() >= len(degrees) + int(fold)
    ):
        raise ValueError("Invalid two-hop ids or weights")
    return ids, weights[:, 1]


def neighbors_for_playlists(lib, frame, graph, seed_degree, donor_degree, threads):
    seeds = [np.unique(row[(row >= 0) & (row < LIMIT)]) for row in frame["seeds"]]
    ptr = np.r_[0, np.cumsum([len(row) for row in seeds])]
    ids, weights = two_hop(
        lib,
        np.arange(len(seeds)),
        ptr,
        np.concatenate(seeds),
        graph,
        donor_degree,
        seed_degree,
        True,
        threads,
    )
    return ids, weights


def score(frame, fbank, aliases, node_ids, iw, all_items, uids, uw, platt=None):
    query, train_q, embedding, bias = fbank
    native_rows = frame["rows"]
    heads = frame["broad_ids"]
    ret = {
        name: np.empty(heads.shape, np.float64)
        for name in (
            "native",
            "joint",
            "user",
            "item",
            "native_prob",
            "joint_prob",
            "user_prob",
            "item_prob",
            "anchored_prob",
        )
    }
    if platt is not None:
        ret["platt_native"] = np.empty(heads.shape, np.float64)
        ret["platt_joint"] = np.empty(heads.shape, np.float64)
    sentinel = len(aliases)
    for st in range(0, len(heads), 64):
        sl = slice(st, min(st + 64, len(heads)))
        q = query[native_rows[sl]].astype(np.float32)
        songs = heads[sl]
        pos = np.searchsorted(all_items, songs)
        i0, i1 = node_ids[pos, 0], node_ids[pos, 1]
        a, b = uw[sl, None], iw[pos]
        qn = []
        for side in range(2):
            ids = uids[sl, side]
            qq = q.copy()
            take = ids != sentinel
            qq[take] = train_q[aliases[ids[take]]]
            qn.append(qq)
        e0, e1 = (embedding[ix].astype(np.float32) for ix in (i0, i1))

        def logits(x, y, track):
            return np.einsum("ij,ikj->ik", x, y) + bias[track]

        f00, f01 = logits(qn[0], e0, i0), logits(qn[0], e1, i1)
        f10, f11 = logits(qn[1], e0, i0), logits(qn[1], e1, i1)
        anchor = embedding[songs].astype(np.float32)
        native = logits(q, anchor, songs)
        ret["native"][sl] = native
        # Eq. 12. The sum of the four adjusted pair weights is k^2-1 = 3.
        ret["joint"][sl] = (
            f00 + (a * (f10 - f00) + b * (f01 - f00) + a * b * (f11 - f00)) / 3.0
        )
        gu0, gu1 = logits(qn[0], anchor, songs), logits(qn[1], anchor, songs)
        gi0, gi1 = logits(q, e0, i0), logits(q, e1, i1)
        ret["user"][sl] = gu0 + a * (gu1 - gu0) / 3.0
        ret["item"][sl] = gi0 + b * (gi1 - gi0) / 3.0
        # p-1 preserves ordering and normalized weighted differences, including
        # scores whose direct sigmoid would round to one in double precision.
        ret["native_prob"][sl] = -expit(-native.astype(np.float64))
        uself = uids[sl, 0, None] == sentinel
        iself = i0 == songs
        anchored_user = np.where(uself, gu1, gu0)
        anchored_item = np.where(iself, gi1, gi0)
        anchored_both = np.where(
            uself, np.where(iself, f11, f10), np.where(iself, f01, f00)
        )
        for label, pri, p01, p10, p11, wa, wb in (
            ("joint_prob", f00, f01, f10, f11, a, b),
            ("user_prob", gu0, gu0, gu1, gu0, a, b),
            ("item_prob", gi0, gi1, gi0, gi0, a, b),
            (
                "anchored_prob",
                native,
                anchored_item,
                anchored_user,
                anchored_both,
                np.where(uself, a, 1.0),
                np.where(iself, b, 1.0),
            ),
        ):
            z0, z1, z2, z3 = [
                -expit(-z.astype(np.float64)) for z in (pri, p01, p10, p11)
            ]
            aa, bb = wa.astype(np.float64), wb.astype(np.float64)
            ret[label][sl] = (
                (3 - aa - bb - aa * bb) * z0 + aa * z2 + bb * z1 + aa * bb * z3
            ) / 3
        if platt is not None:
            slope, intercept = platt

            def probability_minus_one(z):
                return -expit(-(slope * z.astype(np.float64) + intercept))

            ret["platt_native"][sl] = probability_minus_one(native)
            z0, z1, z2, z3 = map(probability_minus_one, (f00, f01, f10, f11))
            aa, bb = a.astype(np.float64), b.astype(np.float64)
            ret["platt_joint"][sl] = (
                (3 - aa - bb - aa * bb) * z0 + aa * z2 + bb * z1 + aa * bb * z3
            ) / 3
    if any(not np.isfinite(x).all() for x in ret.values()):
        raise ValueError("Nonfinite pair scores")
    return ret


def order(frame, values):
    take = np.argsort(-values, axis=1, kind="stable")[:, :50]
    return np.take_along_axis(frame["broad_ids"], take, axis=1)


def integrate(frame, base, new, weight):
    if weight == 0:
        return frame["final_ids"]
    broad = frame["broad_scores"]
    spread = (broad[:, 0] - broad[:, 49]).clip(min=1e-5)
    q10, q90 = np.quantile(base, [0.1, 0.9], axis=1)
    delta = (new - base) / np.where(q90 > q10, q90 - q10, 1.0)[:, None]
    return order(frame, broad + weight * spread[:, None] * np.clip(delta, -3.0, 3.0))


def measure(frame, selected, answer, ref=None):
    ref = frame["final_ids"] if ref is None else ref
    rows = np.flatnonzero(selected)
    case = frame["scenario"][rows]
    vals = np.zeros((len(rows), 2))
    gains = loss = slots = changes = 0
    ptr, hidden = frame["hid_ptr"], frame["hid_idx"]
    for j, i in enumerate(rows):
        y = hidden[ptr[i] : ptr[i + 1]]
        hit = np.isin(answer[i], y)
        vals[j] = (hit @ DISCOUNT / IDEAL[min(len(y), 50)], hit.sum() / len(y))
        same = np.isin(answer[i], ref[i])
        if not same.all():
            new = answer[i, ~same]
            dropped = ref[i, ~np.isin(ref[i], answer[i])]
            gains += np.isin(new, y).sum()
            loss += np.isin(dropped, y).sum()
            slots += len(new)
            changes += 1
    ndcg, rec = MIX @ np.stack([vals[case == s].mean(axis=0) for s in range(6)])
    return dict(
        playlists=len(rows),
        harmonic=2 * ndcg * rec / (ndcg + rec),
        ndcg=ndcg,
        recall=rec,
        plain_recall=vals[:, 1].mean(),
        correct_added=int(gains),
        correct_displaced=int(loss),
        membership_slots=int(slots),
        changed_playlists=int(changes),
    )


def run(args):
    start = monotonic()
    args.out.mkdir(parents=True, exist_ok=False)
    libfile = args.out / "two_hop.so"
    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-fopenmp",
            str(Path(__file__).with_name("two_hop.cpp")),
            "-o",
            str(libfile),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(libfile))
    lib.neighbors.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 9
    lib.neighbors.restype = None
    frames = {}
    for split in ("development", "fixed", "reserve"):
        frames[split] = read_heads(args, split)[0]
        if args.export_heads:
            target = args.out / "heads"
            target.mkdir(exist_ok=True)
            keys = ("rows", "broad_ids", "broad_scores", "final_ids", "scenario")
            np.savez(target / f"{split}.npz", **{k: frames[split][k] for k in keys})
    all_items = np.unique(
        np.concatenate([f["broad_ids"].ravel() for f in frames.values()])
    )
    print("Replayed exact R16; unique item queries", len(all_items), flush=True)
    mat, inv, freq, idg, udg, aliases = graphs(args.root)
    print("Matrix", mat.shape, mat.nnz, "degree rows ready", flush=True)
    if args.reuse_items:
        with np.load(args.reuse_items) as saved:
            if not np.array_equal(saved["items"], all_items):
                raise ValueError("Cached graph item roster mismatch")
            ids, iw = saved["neighbors"], saved["second_weight"]
    else:
        ids, iw = two_hop(
            lib, all_items, inv.indptr, inv.indices, mat, idg, freq, False, args.threads
        )
    np.savez_compressed(
        args.out / "item_nbrs.npz", items=all_items, neighbors=ids, second_weight=iw
    )
    print("Track graph complete", monotonic() - start, flush=True)
    nn = args.root / "nn/out_v2"
    fbank = tuple(
        np.load(nn / key, mmap_mode="r")
        for key in (
            "q_holdout.npy",
            "p_train_full.npy",
            "item_emb.npy",
            "item_bias.npy",
        )
    )
    result = dict(
        method="k2, two-hop cooccurrence D^(-1/2), paper max normalization, Eq12, sigmoid of frozen B+C logits, raw-logit matched diagnostic",
        eligible_catalog=LIMIT,
        donors=len(aliases),
        edges=mat.nnz,
        unique_head_items=len(all_items),
        degree_normalization="row sums of X@X.T and X.T@X (diagonals included)",
        self_top1_items=float((ids[:, 0] == all_items).mean()),
        supported_item_pairs=int((iw > 0).sum()),
        requested_item_is_either_neighbor=float(
            (ids == all_items[:, None]).any(axis=1).mean()
        ),
        zero_id_policy="unsupported item or playlist falls back to its actual vector at weight 1, second weight 0",
        slate=120,
        selection_window=[62000, 63500],
        grid=WEIGHTS,
        query_rosters={},
    )
    chosen = None
    for part in ("development", "fixed", "reserve"):
        frame = frames[part]
        ui, uw = neighbors_for_playlists(lib, frame, inv, freq, udg, args.threads)
        raw = score(frame, fbank, aliases, ids, iw, all_items, ui, uw, args.platt)
        native = raw["native_prob"]
        if not np.array_equal(order(frame, native), order(frame, raw["native"])):
            raise ValueError("Stable probability representation lost base ordering")
        result["query_rosters"][part] = dict(
            queries=len(ui),
            no_seed=int((frame["seeds"][:, 0] < 0).sum()),
            self_strongest=float((ui[:, 0] == len(aliases)).mean()),
            actual_query_is_either=float((ui == len(aliases)).any(axis=1).mean()),
        )
        if part == "development":
            select = frame["rows"] < 63500
            fits = {
                w: measure(
                    frame, select, integrate(frame, native, raw["joint_prob"], w)
                )
                for w in WEIGHTS
            }
            chosen = max(WEIGHTS, key=lambda w: (fits[w]["harmonic"], -w))
            write(args.out / "lock.json", dict(chosen=chosen, selection=fits))
            print("Locked mixing weight", chosen, flush=True)
            result["selection"] = fits
            result["chosen_weight"] = chosen
        use = (
            frame["rows"] >= 63500 if part == "development" else np.ones(len(ui), bool)
        )
        role = "confirmation" if part == "development" else part
        ans = {
            "parent": frame["final_ids"],
            "locked": integrate(frame, native, raw["joint_prob"], chosen),
        }
        diagnostic = chosen or 0.025
        for arm in ("joint", "user", "item"):
            ans[arm + "_diagnostic"] = integrate(
                frame, native, raw[arm + "_prob"], diagnostic
            )
        ans["joint_logits_diagnostic"] = integrate(
            frame, raw["native"], raw["joint"], diagnostic
        )
        ans["anchored_025"] = integrate(frame, native, raw["anchored_prob"], 0.025)
        if args.platt is not None:
            result["platt"] = args.platt
            ans["platt_025"] = integrate(
                frame, raw["platt_native"], raw["platt_joint"], 0.025
            )
        stand = order(frame, native)
        result[role] = {k: measure(frame, use, v) for k, v in ans.items()}
        for arm, val in raw.items():
            result[role]["base_" + arm] = measure(
                frame, use, order(frame, val), ref=stand
            )
        result["diagnostic_weight"] = diagnostic
        np.savez_compressed(
            args.out / (role + "_ranks.npz"),
            rows=frame["rows"][use],
            parent=ans["parent"][use],
            locked=ans["locked"][use],
            joint=ans["joint_diagnostic"][use],
            anchored=ans["anchored_025"][use],
            native_head=stand[use],
            graph_head=order(frame, raw["joint_prob"])[use],
        )
        print(
            role, result[role]["locked"], result[role]["joint_diagnostic"], flush=True
        )
        result["seconds"] = monotonic() - start
        write(args.out / "metrics.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path.home() / "dz")
    cli.add_argument(
        "--heads", type=Path, default=Path("/dev/shm/deezer_native_cutoff_pairs/r16")
    )
    cli.add_argument(
        "--r16", type=Path, default=Path("/dev/shm/dz-paired-taste-r16/results")
    )
    cli.add_argument(
        "--parent",
        type=Path,
        default=Path("/dev/shm/deezer_native_sl001_round13_heads"),
    )
    cli.add_argument("--reserve", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--threads", type=int, default=6)
    cli.add_argument("--export-heads", action="store_true", help="Save exact R16 score panels for the direct item-only control.")
    cli.add_argument("--reuse-items", type=Path)
    cli.add_argument("--platt", type=float, nargs=2, metavar=("SLOPE", "INTERCEPT"))
    run(cli.parse_args())
