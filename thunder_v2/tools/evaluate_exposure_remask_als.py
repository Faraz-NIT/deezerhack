"""Test actual Recall@50 from matched collaborative candidate expansion on fresh masks."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import xgboost as xgb

from exposure_weighted_remask_als import ARMS, CATALOG, DEPTH, load
from train_remasked_recall_union import outcome, summary


CHOICES = ("native_only", *ARMS)
MIX = (.50, .80, 1.)
PENALTY = (0., .04)
COLS = ("native_logit", "native_relative_to_cutoff", "native_rank", "inside_native", "training_count", "popularity",
        "scenario", "visible_count", "seed_artist_overlap", "seed_album_overlap", "support_sources", *(
            f"{arm}_{c}" for arm in ARMS for c in ("score", "relative", "novel_rank")))


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def write(path, data):
    p = path.with_suffix(".part.json")
    p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    p.replace(path)


def input_maps(fresh, candidates):
    p, native, proposals = (load(path) for path in (fresh / "panels.npz", fresh / "native.npz", candidates / "proposals.npz"))
    if not np.array_equal(p["rows"], proposals["rows"]) or tuple(proposals["names"]) != ARMS:
        raise ValueError("The remasked membership, native and proposal sources must share the frozen row order.")
    if len(np.unique(p["aliases"])) != len(p["rows"]) or native["ids"].shape != (len(p["rows"]), 400):
        raise ValueError("The remasked split must contain exactly distinct source playlists and a full native list.")
    role = p["role"]
    if any((role == key).sum() != n for key, n in (("fit", 8400), ("selection", 2100), ("audit", 4200))):
        raise ValueError("The predetermined remasked role counts changed.")
    return p, native, proposals


def choose_pool(native, proposals, seeds, row):
    base = native["ids"][row]
    visible = seeds[seeds >= 0]
    if len(np.unique(base)) != 400 or np.isin(base, visible).any():
        raise ValueError("Native reference has duplicates or a visible track.")
    arms = [ids[(ids >= 0) & (ids < CATALOG) & ~np.isin(ids, np.r_[base, visible])] for ids in proposals["ids"][:, row]]
    width = min(map(len, arms))
    arms = [values[:width] for values in arms]
    ids = np.unique(np.r_[base, *arms])
    columns = [np.searchsorted(ids, base), *(np.searchsorted(ids, value) for value in arms)]
    return ids, columns, arms


@torch.inference_mode()
def prepare(args, p, native, proposals):
    started = monotonic()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.mem_get_info()[0] < 24 * 1024 ** 3:
        raise RuntimeError("Require 24 GiB free before building exact native dot-product features.")
    raw = np.load(args.root / "nn/out_v2/item_emb.npy", mmap_mode="r")
    bias = np.load(args.root / "nn/out_v2/item_bias.npy", mmap_mode="r")
    q = torch.as_tensor(np.load(args.fresh / "queries.npy"), device="cuda", dtype=torch.float32)
    if q.shape != (len(p["rows"]), raw.shape[1]):
        raise ValueError("The remasked native query vectors do not match the development roles.")
    pools = [choose_pool(native, proposals, seed, i) for i, seed in enumerate(p["seeds"])]
    ids_all = np.unique(np.concatenate([r[0] for r in pools]))
    mapping = np.full(CATALOG, -1, dtype=np.int32)
    mapping[ids_all] = np.arange(len(ids_all), dtype=np.int32)
    bank = torch.empty((len(ids_all), raw.shape[1]), dtype=torch.float16, device="cuda")
    for lo in range(0, len(ids_all), 32768):
        sl = slice(lo, lo + 32768)
        bank[sl] = torch.as_tensor(raw[ids_all[sl]], device="cuda")
    b = torch.as_tensor(bias[ids_all], device="cuda", dtype=torch.float32)
    artist = np.load(args.root / "proc/track_artist.npy", mmap_mode="r")
    album = np.load(args.root / "proc/track_album.npy", mmap_mode="r")
    pop = np.load(args.root / "proc/track_poprank.npy", mmap_mode="r")
    freq = load(args.root / "feat/item_stats.npz")["cnt"]
    ptr = np.r_[0, np.cumsum([len(r[0]) for r in pools])]
    matrix = np.full((ptr[-1], len(COLS)), np.nan, dtype=np.float32)
    score_error = 0.
    for lo in range(0, len(pools), 96):
        hi = min(lo + 96, len(pools))
        part = pools[lo:hi]
        local = np.zeros((hi-lo, max(len(r[0]) for r in part)), dtype=np.int32)
        for t, (ids, _, _) in enumerate(part):
            local[t,:len(ids)] = mapping[ids]
        which = torch.as_tensor(local, device="cuda", dtype=torch.long)
        exact = (torch.bmm(bank[which].float(), q[lo:hi, :, None]).squeeze(2)+b[which]).cpu().numpy()
        for t, (ids, columns, arms) in enumerate(part):
            row = lo + t
            block = matrix[ptr[row]:ptr[row+1]]
            base = columns[0]
            native_scores = native["scores"][row]
            values = exact[t, :len(ids)].copy()
            score_error = max(score_error, float(np.abs(values[base]-native_scores).max()))
            values[base] = native_scores
            span = max(float(native_scores[0] - native_scores[199]), .01)
            block[:, 0] = values
            block[:, 1] = (values - native_scores[49]) / span
            block[base, 2] = np.log1p(np.arange(len(base)))
            block[:, 3] = 0.
            block[base, 3] = 1.
            block[:, 4] = np.log1p(freq[ids])
            block[:, 5] = np.log1p(np.maximum(pop[ids], 0))
            block[:, 6] = p["scenario"][row]
            seeds = p["seeds"][row]
            seeds = seeds[seeds >= 0]
            block[:, 7] = len(seeds)
            for k, attr in ((8, artist), (9, album)):
                vals = attr[seeds]
                block[:, k] = np.isin(attr[ids], vals[vals >= 0])
            block[:, 10] = 0.
            for a, (slots, refs) in enumerate(zip(columns[1:], arms, strict=True)):
                k = 11 + 3 * a
                block[base, k] = proposals["on_native"][a, row]
                if len(refs):
                    proposals_map = dict(zip(proposals["ids"][a,row], proposals["scores"][a,row], strict=True))
                    block[slots, k] = [proposals_map[item] for item in refs]
                    block[slots, k+2] = np.log1p(np.arange(len(slots)))
                safe = np.isfinite(block[:, k])
                if safe.any():
                    strength = block[safe, k]
                    block[safe, k+1] = strength / max(float(np.max(np.abs(strength))), 1e-8)
                block[:, 10] += safe
    del bank, b, q
    if score_error > .02:
        raise ValueError("Fresh native scores do not reproduce using the original raw item and query dot product.")
    print(f"Scored {int(ptr[-1]):,} pair features from {len(ids_all):,} native/ALS/spectral items in {monotonic()-started:.1f}s", flush=True)
    return pools, ptr, matrix, score_error


def truth(p, i):
    return p["hid_idx"][p["hid_ptr"][i]:p["hid_ptr"][i+1]]


def soft(values):
    return 1 / (1 + np.exp(-np.clip(values, -24, 24)))


def prediction_pool(pools, ptr, x, pred, rows, arm, strength, penalty):
    output = np.empty((len(rows), 50), dtype=np.int32)
    for j, row in enumerate(rows):
        ids, slots, _ = pools[row]
        native = slots[0]
        lo, hi = ptr[row:row+2]
        base = soft(4 * x[lo:hi, 1])
        model = pred[lo:hi]
        cut = np.partition(model[native], -50)[-50]
        center = np.percentile(model[native], (10, 90))
        calibrated = soft(4*(model-cut)/max(float(center[1]-center[0]), .05))
        value = (1-strength) * base + strength * calibrated
        use = native if not arm else np.r_[native, slots[arm]]
        local = value[use].copy()
        if arm:
            local[len(native):] -= penalty
        order = np.argsort(-local, kind="stable")[:50]
        output[j] = ids[use[order]]
    return output


def audit(p, rows, base, candidate, pools, arm, *, bootstrap=False):
    out = np.empty((len(rows), 9), dtype=np.int32)
    for j, r in enumerate(rows):
        _, _, sources = pools[r]
        offers = sources[arm-1] if arm else np.empty(0, dtype=np.int32)
        others = np.concatenate([z for k,z in enumerate(sources) if k != arm-1])
        actual = truth(p,r)
        added = candidate[j][~np.isin(candidate[j], base[j])]
        removed = base[j][~np.isin(base[j], candidate[j])]
        hit = np.isin(added, actual)
        source_only = added[np.isin(added,offers)]
        out[j] = (len(actual), len(added), hit.sum(), np.isin(removed,actual).sum(), len(offers), np.isin(offers,actual).sum(),
                  (np.isin(offers,actual)&~np.isin(offers,others)).sum(), len(source_only), np.isin(source_only,actual).sum())
    metrics = ("new_slots", "correct_added", "correct_removed", "offered_slots", "offered_hits", "exclusive_offered_hits",
               "admitted_outside_native_400", "admitted_correct_outside_native_400")
    result = {}
    for tag, selector in (("all", np.ones(len(rows),dtype=bool)), ("over_50", out[:,0]>50), ("over_100", out[:,0]>100)):
        vals = out[selector,1:]
        result[tag] = {"playlists":int(selector.sum()), "changed_playlists":int(np.count_nonzero(vals[:,0])),
                       **dict(zip(metrics, map(int, vals.sum(0)), strict=True))}
    if bootstrap:
        diff = (out[:,2] - out[:,3]) / np.maximum(out[:,0],1)
        rand = np.random.default_rng(30477)
        samples = [float(diff[rand.integers(0,len(diff),len(diff))].mean()) for _ in range(1000)]
        result["paired_macro_recall_delta_ci95"] = np.quantile(samples,(.025,.975)).tolist()
    return result


def run(args):
    start = monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    p, native, proposals = input_maps(args.fresh, args.candidates)
    pools, ptr, x, native_replay_error = prepare(args,p,native,proposals)
    fit = np.flatnonzero(p["role"] == "fit")
    if not np.array_equal(fit, np.arange(len(fit))):
        raise ValueError("Remasked training must be the leading uninterrupted block.")
    cap = ptr[len(fit)]
    labels = np.concatenate([np.isin(pools[r][0], truth(p,r)) for r in fit])
    lengths = np.diff(p["hid_ptr"])[fit]
    weights = 1. / (8 + lengths)
    weights /= weights.mean()
    torch.cuda.empty_cache()
    xgb.set_config(verbosity=1)
    train = xgb.QuantileDMatrix(x[:cap],label=labels,weight=np.repeat(weights,np.diff(ptr)[:len(fit)]),
                                feature_names=list(COLS), max_bin=96, nthread=2)
    params = dict(objective="binary:logistic",eta=.08,max_depth=5,min_child_weight=35,max_bin=96,
                  reg_lambda=6.,subsample=.9,colsample_bytree=.85,nthread=2,device="cuda",tree_method="hist",seed=21591)
    booster = xgb.train(params, train, num_boost_round=100)
    booster.save_model(args.output / "scorer.ubj")
    del train
    raw = np.zeros(len(x),dtype=np.float32)
    for lo in range(cap,len(x),200000):
        hi = min(lo+200000,len(x))
        raw[lo:hi] = booster.inplace_predict(x[lo:hi],predict_type="margin")
    print(f"Fitted recall-weighted shared union scorer in {monotonic()-start:.1f}s", flush=True)
    select = np.flatnonzero(p["role"]=="selection")
    observed = {"pure_native":summary(p,select,outcome(p,select,native["ids"][select,:50]))}
    table = {}
    for arm, table_name in enumerate(CHOICES):
        grid = [(w,m) for w in MIX for m in (PENALTY if arm else (0.,))]
        table[table_name] = {}
        for w,m in grid:
            answer = prediction_pool(pools,ptr,x,raw,select,arm,w,m)
            table[table_name][(w,m)] = summary(p,select,outcome(p,select,answer))
    locked = {a:max(s,key=lambda c:(s[c]["plain"]["recall"],s[c]["official_mix"]["score"],c[1])) for a,s in table.items()}
    selection = {a:{f"{w:.2f}/{m:.2f}":value for (w,m),value in s.items()} for a,s in table.items()}
    lock = {"predeclared_metric":"unweighted macro Recall@50", "choices":locked,
            "selection_baseline":observed, "selection":selection, "train_uses_fit_only":True,
            "label_scope":"Audit labels accessed for metrics after lock; hidden counts used only for fit weights and post-lock diagnostics.",
            "ranker_sha256":digest(args.output / "scorer.ubj")}
    write(args.output / "locked.json", lock)
    report = {**lock,"split":json.loads((args.fresh / "split.json").read_text()),
              "train_source":json.loads((args.candidates / "recipe.json").read_text()),"metric_examples":{},"role_ranks":{},
              "feature_names":COLS,"native_width":400,"equal_per_row_novel_width_cap":DEPTH,
              "maximum_replayed_native_logit_absolute_error":native_replay_error}
    for role in ("selection","audit"):
        rows = np.flatnonzero(p["role"]==role)
        premade = native["ids"][rows,:50]
        ranks = {"pure_native":premade}
        profiles = {"pure_native":summary(p,rows,outcome(p,rows,premade))}
        for arm,name in enumerate(CHOICES):
            w,m = locked[name]
            current = prediction_pool(pools,ptr,x,raw,rows,arm,w,m)
            same = prediction_pool(pools,ptr,x,raw,rows,0,w,0.)
            ranks[name], ranks[name+"_same_budget_no_expansion"] = current, same
            sample = summary(p,rows,outcome(p,rows,current))
            profiles[name] = {**sample,"same_model_native_400_only":summary(p,rows,outcome(p,rows,same)),
                 "new_members_vs_same_model":audit(p,rows,same,current,pools,arm,bootstrap=role=="audit"),
                 "new_members_vs_raw_native":audit(p,rows,premade,current,pools,arm,bootstrap=role=="audit")}
        path = args.output / f"{role}_top50.npz"
        np.savez_compressed(path,rows=p["rows"][rows],aliases=p["aliases"][rows],**ranks)
        report["metric_examples"][role] = profiles
        report["role_ranks"][role] = {"sha256":digest(path),"rows":len(rows)}
        print(role, {k:r["plain"]["recall"] for k,r in profiles.items()}, flush=True)
    report["seconds"] = monotonic()-start
    write(args.output / "metrics.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.home()/"dz")
    for key in ("fresh","candidates","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    run(parser.parse_args())
