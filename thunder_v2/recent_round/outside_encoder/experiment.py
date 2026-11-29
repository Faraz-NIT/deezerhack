"""Calibrate a verified frozen, tabular-free attention model on previously unscored tracks."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
import torch
import xgboost as xgb


def deps():
    base = Path.home() / "dz/experiment_parallel/research_next"
    sys.path[:0] = [str(base / "outsider_attention"), str(base / "bag_interest")] + [
        str(p) for p in sorted(base.iterdir()) if p.is_dir()
    ]
    sys.path.insert(0, "/dev/shm/deezer_recent_round/cascade")
    from outsider_attention_reranker import Catalog, Reranker, forward
    from train import load_panel, DISC, IDEAL, MIX

    return Catalog, Reranker, forward, load_panel, DISC, IDEAL, MIX


def seed_matrix(h, rows):
    x = np.full((len(rows), 25), -1, np.int32)
    for i, r in enumerate(rows):
        seeds = h["seed_idx"][slice(*h["seed_ptr"][r : r + 2])]
        x[i, : len(seeds)] = seeds
    return x


@torch.inference_mode()
def run_net(model, catalog, inputs, what):
    ids, seed, q, sc = inputs
    arr = [
        torch.as_tensor(v, device="cuda")
        for v in (ids.astype("int64"), seed.astype("int64"), q, sc.astype("int64"))
    ]
    total, delta, base, valid = what(model, catalog, *arr)
    return np.stack(
        [base.cpu().numpy(), delta.cpu().numpy(), total.cpu().numpy()], axis=-1
    )


def audit_replay(args, store, fn, h):
    model, catalog, queries = store
    with np.load(args.proof) as z:
        required = {"rows", "ids", "base", "expanded_attention"}
        if not required <= set(z.files):
            raise ValueError("Reference lacks archived native scores")
        rows = z["rows"][:32]
        ids = z["ids"][:32]
        archived = np.stack([z["base"][:32], z["expanded_attention"][:32]], axis=-1)
    scores = run_net(
        model,
        catalog,
        (ids, seed_matrix(h, rows), queries[rows], h["scenario"][rows]),
        fn,
    )
    valid = ids >= 0
    proof = {}
    for j, kind in enumerate(("normalised_native", "candidate_attention")):
        pred = scores[:, :, j][valid]
        gold = archived[:, :, j][valid]
        corr = float(np.corrcoef(pred, gold)[0, 1])
        mae = float(np.abs(pred - gold).mean())
        proof[kind] = dict(
            correlation=corr,
            mean_absolute_error=mae,
            max_absolute_error=float(np.abs(pred - gold).max()),
        )
        if corr < 0.998 or mae > 0.015:
            raise ValueError(f"Frozen {kind} diverges: {proof}")
    proof.update(
        rows=rows.tolist(), valid_pairs=int(valid.sum()), source=str(args.proof)
    )
    (args.out / "attention_replay.json").write_text(json.dumps(proof, indent=2))
    print("Arbitrary-track scorer replay", proof, flush=True)


def features(p, h, store, fn, extra):
    model, catalog, queries = store
    rows, sc, sources, parent, strength = p
    original, pop, art, alb = extra
    seeds = seed_matrix(h, rows)
    rosters = []
    metadata = []
    labels = []
    rejected = 0
    for j, r in enumerate(rows):
        added = np.setdiff1d(
            np.concatenate([values[j] for values in sources.values()]),
            np.r_[parent[j], original[r], seeds[j], -1],
        )
        if np.intersect1d(added, original[r]).size:
            raise ValueError("not a genuine outsider")
        ids = np.r_[parent[j], added]
        n = len(ids)
        tail = np.r_[np.arange(120), np.repeat(121, len(added))]
        feats = [
            np.full(n, sc[j]),
            np.log1p(tail),
            np.r_[strength[j], np.full(len(added), np.nan)],
            np.log1p(np.maximum(0, pop[ids])),
            (tail > 120),
        ]
        for which in sorted(sources):
            ranks = {
                int(v): idx + 1 for idx, v in enumerate(sources[which][j]) if v >= 0
            }
            feats.append(
                np.array([1 / np.sqrt(ranks[v]) if v in ranks else 0.0 for v in ids])
            )
        known = seeds[j][seeds[j] >= 0]
        for column in (art, alb):
            group = column[ids]
            feats.append(
                (
                    (group[:, None] == column[known][None, :]) & (group[:, None] >= 0)
                ).sum(1)
            )
        qmask = h["hid_idx"][slice(*h["hid_ptr"][r : r + 2])]
        keep = np.r_[np.arange(38, 50), np.arange(120, n)]
        metadata.append(np.column_stack(feats)[keep])
        labels.append(np.isin(ids[keep], qmask))
        rosters.append(ids)
    examples = []
    for j in range(0, len(rows), 40):
        lists = rosters[j : j + 40]
        ids = np.full((len(lists), max(map(len, lists))), -1, np.int32)
        for k, v in enumerate(lists):
            ids[k, : len(v)] = v
        r = rows[j : j + len(lists)]
        scores = run_net(
            model,
            catalog,
            (ids, seeds[j : j + len(lists)], queries[r], sc[j : j + len(lists)]),
            fn,
        )
        for k, full in enumerate(lists):
            keep = np.r_[np.arange(38, 50), np.arange(120, len(full))]
            base, delta, combined = scores[k, keep].T
            cutoff = scores[k, 49]
            x = np.column_stack(
                (
                    metadata[j + k],
                    base,
                    base - cutoff[0],
                    delta,
                    delta - cutoff[1],
                    combined,
                    combined - cutoff[2],
                )
            ).astype(np.float32)
            examples.append((full[keep], x, labels[j + k]))
    return examples


def frame(x, arm):
    if arm == "missing":
        x = x.copy()
        x[12:, -4:] = np.nan
    return x


def calibrate(examples, rows, out):
    fit = [i for i, r in enumerate(rows) if r % 5 != 0 and len(examples[i][0]) > 12]
    cal = [i for i, r in enumerate(rows) if r % 5 == 0 and len(examples[i][0]) > 12]
    models = {}
    calibrators = {}
    for arm in ("missing", "real"):
        x = np.concatenate([frame(examples[i][1], arm) for i in fit])
        y = np.concatenate([examples[i][2] for i in fit])
        model = xgb.train(
            dict(
                objective="binary:logistic",
                tree_method="hist",
                max_depth=3,
                eta=0.05,
                min_child_weight=20,
                reg_lambda=12,
                max_bin=96,
                seed=9102,
                nthread=3,
            ),
            xgb.DMatrix(x, label=y),
            num_boost_round=90,
        )
        model.save_model(out / (arm + ".ubj"))
        raw = model.inplace_predict(
            np.concatenate([frame(examples[i][1], arm) for i in cal]),
            predict_type="margin",
        )
        y = np.concatenate([examples[i][2] for i in cal])
        ext = np.concatenate([np.arange(len(examples[i][0])) >= 12 for i in cal])
        params = []
        for m in (~ext, ext):
            if len(np.unique(y[m])) < 2:
                raise ValueError("Insufficient calibration positives")
            lr = LogisticRegression(C=1.0, random_state=0).fit(raw[m, None], y[m])
            params.append((float(lr.coef_[0, 0]), float(lr.intercept_[0])))
        models[arm] = model
        calibrators[arm] = params
    return models, calibrators, cal


def choices(examples, model, params, arm):
    packed = [frame(x, arm) for ids, x, y in examples]
    pred = model.inplace_predict(np.concatenate(packed), predict_type="margin")
    edges = np.r_[0, np.cumsum([len(v) for v in packed])]
    ans = []
    for i, (ids, x, y) in enumerate(examples):
        logits = pred[edges[i] : edges[i + 1]]
        if len(ids) == 12:
            ans.append((np.empty(0, int), np.empty(0, int), np.empty(0, float)))
            continue
        resident = logits[:12] * params[0][0] + params[0][1]
        outsider = logits[12:] * params[1][0] + params[1][1]
        incoming = np.argsort(-outsider, kind="stable")[:4]
        outgoing = np.argsort(resident, kind="stable")[: len(incoming)]
        ans.append(
            (ids[12 + incoming], 38 + outgoing, outsider[incoming] - resident[outgoing])
        )
    return ans


def main(args):
    Catalog, Reranker, forward, load_panel, disc, ideal, mix = deps()
    args.out.mkdir(exist_ok=True, parents=True)
    with np.load(args.root / "proc/holdout.npz") as z:
        h = dict(z)
    with (args.model.parent / "training.json").open() as f:
        train_info = json.load(f)
    ck = torch.load(args.model, map_location="cpu", weights_only=True)
    if (
        ck["arm"] != "expanded_attention"
        or ck["fit_rows_sha256"] != train_info["fit_rows_sha256"]
    ):
        raise ValueError("Model identity")
    model = Reranker(True).cuda()
    model.load_state_dict(ck["state"])
    catalog = Catalog(args.root, torch.device("cuda"))
    query = np.load(args.root / "nn/out_v2/q_holdout.npy", mmap_mode="r")
    store = (model.eval(), catalog, query)
    audit_replay(args, store, forward, h)
    extra = [
        np.load(args.root / k, mmap_mode="r")
        for k in (
            "feat/v3_holdout_cand.npy",
            "proc/track_poprank.npy",
            "proc/track_artist.npy",
            "proc/track_album.npy",
        )
    ]
    report = {}
    for name in ("fit", "select", "confirmation", "fixed", "reserve", "replication"):
        panel = load_panel(args, name, h)
        rows, sc, _, head, _ = panel
        for a, b in train_info["fit_windows"]:
            if ((rows >= a) & (rows < b)).any():
                raise ValueError("Frozen adaptation trained on panel")
        data = features(panel, h, store, forward, extra)
        if name == "fit":
            models, params, cal = calibrate(data, rows, args.out)
            cut = {}
            for arm in models:
                decision = choices(
                    [data[i] for i in cal], models[arm], params[arm], arm
                )
                values = [d[2][0] for d in decision if len(d[2])]
                cut[arm] = [
                    1e9,
                    float(np.quantile(values, 0.98)),
                    float(np.quantile(values, 0.9)),
                    float(np.quantile(values, 0.75)),
                    0.0,
                    -0.30,
                    -0.70,
                ]
            continue
        actions = {a: choices(data, m, params[a], a) for a, m in models.items()}

        def render(arm, index):
            rank = head[:, :50].copy()
            gained = lost = swaps = 0
            stats = []
            for j, (incoming, slots, adv) in enumerate(actions[arm]):
                n = int((adv >= cut[arm][index]).sum())
                gold = h["hid_idx"][slice(*h["hid_ptr"][rows[j] : rows[j] + 2])]
                if n:
                    through = np.sort(slots[:n])
                    lost += np.isin(rank[j, through], gold).sum()
                    gained += np.isin(incoming[:n], gold).sum()
                    rank[j, through] = incoming[:n]
                    swaps += n
                hit = np.isin(rank[j], gold)
                stats.append(
                    (hit @ disc / ideal[min(50, len(gold))], hit.sum() / len(gold))
                )
            stats = np.array(stats)
            ndcg, recall = mix @ np.stack([stats[sc == k].mean(0) for k in range(6)])
            return rank, dict(
                harmonic=float(2 * ndcg * recall / (ndcg + recall)),
                ndcg=float(ndcg),
                recall=float(recall),
                gained=int(gained),
                displaced=int(lost),
                slots=int(swaps),
            )

        if name == "select":
            grid = {a: [render(a, k)[1] for k in range(len(cut[a]))] for a in models}
            lock = {
                a: int(np.argmax([r["harmonic"] for r in g])) for a, g in grid.items()
            }
            (args.out / "lock.json").write_text(
                json.dumps(
                    dict(grid=grid, cutoffs=cut, chosen=lock, calibration=params),
                    indent=2,
                )
            )
        ranks = {}
        out = {}
        for k, (arm, j) in dict(
            parent=("real", 0),
            real_locked=("real", lock["real"]),
            missing_locked=("missing", lock["missing"]),
            missing_matched=("missing", lock["real"]),
            real_active=("real", 2),
            missing_active=("missing", 2),
        ).items():
            ranks[k], out[k] = render(arm, j)
        report[name] = out
        counts = [len(ids) - 12 for ids, _, _ in data]
        out["genuine_outside_600"] = {
            "proposals": sum(counts),
            "playlists": sum(v > 0 for v in counts),
            "positives": int(sum(y[12:].sum() for _, _, y in data)),
        }
        np.savez_compressed(args.out / (name + "_ranks.npz"), rows=rows, **ranks)
        (args.out / "metrics.json").write_text(json.dumps(report, indent=2))
        print(
            name,
            out["real_locked"],
            out["missing_matched"],
            out["genuine_outside_600"],
            flush=True,
        )


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--root", type=Path, default=Path.home() / "dz")
    q.add_argument(
        "--heads", type=Path, default=Path("/dev/shm/deezer_nonparam_gc/heads")
    )
    q.add_argument(
        "--sources",
        type=Path,
        default=Path("/dev/shm/deezer_recent_round/cf/source_run"),
    )
    q.add_argument(
        "--model",
        type=Path,
        default=Path("/dev/shm/dz-outsider-r10-runs/expanded_attention.pt"),
    )
    q.add_argument("--proof", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    main(q.parse_args())
