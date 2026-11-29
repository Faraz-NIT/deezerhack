"""Test both exact retrieval and Top 50 transfer for title-plus-ten adapted retrieval."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import torch

from adapt_neural_retrieval import retrieve
from evaluate_privileged_rank_distillation import DEV, RESERVE, VAL, paired_bootstrap, panel_at, score_rows, validated_parent
from evaluate_xmodal_audio_retrieval import equal_width, stable_unique
from near_duplicate_retrieval import rank_candidates
from replay_v3t3 import read_song_ids, valid_id, write_csv
from tail_ceiling import DISCOUNT, IDEAL, load, score, summarize
from title_prefix10_finetune import ARMS, NATIVE, SCENARIO, SOURCE, Catalog, PrefixAdapter, guarded_device


WIDTH = 120
MODES = ("head", "union")
STRENGTHS = (.025, .05, .10, .20, .35)
CONTROL = ("frozen", "head", 0.)
PANELS = {"development_60000_65000": DEV, "validation": VAL, "reserve_65000_70000": RESERVE}


def restore(checkpoint, arms, device):
    models = {}
    for arm in arms:
        saved = torch.load(checkpoint / f"{arm}.pt", map_location="cpu", weights_only=True)
        if saved["arm"] != arm or saved["scenario"] != SCENARIO or saved["width"] != 512:
            raise ValueError(f"Checkpoint metadata for {arm} does not match the title+10 task.")
        model = PrefixAdapter(saved["width"]).to(device)
        model.load_state_dict(saved["state"])
        models[arm] = model.eval()
    return models


@torch.inference_mode()
def catalog_proposals(rows, seeds, queries, gallery, models, batch):
    device = gallery.device
    native = torch.as_tensor(queries[rows], dtype=torch.float32, device=device)
    visible = torch.as_tensor(seeds, device=device)
    result = {"rows": rows, "seeds": seeds, "metadata_track_count": np.array(gallery.eligible)}
    for name, model in models.items():
        offsets = []
        for lo in range(0, len(rows), batch):
            part = slice(lo, lo + batch)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                offsets.append(model(native[part], gallery.items[visible[part]]))
        offset = torch.cat(offsets)
        candidates, values = retrieve(native + offset, gallery.items[:gallery.eligible], gallery.bias[:gallery.eligible], seeds, WIDTH, batch)
        if (not np.isfinite(values).all() or np.any(candidates < 0) or np.any(candidates >= gallery.eligible)
                or np.any((candidates[:, :, None] == seeds[:, None, :]).any(2))):
            raise ValueError("Full-catalog title+10 inference returned invalid or visible tracks.")
        result[f"{name}_ids"], result[f"{name}_logits"], result[f"{name}_offset"] = candidates, values, offset.cpu().numpy()
        print(f"{name} full-catalog retrieval finished for {len(rows):,} title+10 queries", flush=True)
    return result


def select_prefix(rows, scenario, pointer, items):
    active = np.flatnonzero(scenario == SCENARIO)
    chosen = rows[active]
    seed_rows = active if len(pointer) - 1 == len(rows) else chosen
    if np.any(np.diff(pointer)[seed_rows] != 10):
        raise ValueError("Every applicable row must have exactly ten visible tracks.")
    seeds = items[pointer[seed_rows, None] + np.arange(10)]
    if np.any(seeds < 0):
        raise ValueError("Every applicable row must have a real ten-track prefix.")
    return active, chosen, seeds


@torch.inference_mode()
def infer(panel, queries, gallery, models, batch, saved=None):
    device = gallery.device
    active, chosen, seeds = select_prefix(panel["rows"], panel["scenario"], panel["seed_ptr"], panel["seed_idx"])
    if saved is None or not saved.exists():
        proposals = catalog_proposals(chosen, seeds, queries, gallery, models, batch)
    else:
        with np.load(saved, allow_pickle=False) as data:
            proposals = {field: data[field] for field in data.files}
        if (not np.array_equal(chosen, proposals["rows"]) or not np.array_equal(seeds, proposals["seeds"])
                or int(proposals["metadata_track_count"]) != gallery.eligible):
            raise ValueError("Parent-independent exact B+C retrieval uses different queries or seeds.")
        print(f"Reused exact proposals for {len(chosen):,} audited title+10 queries", flush=True)
    result = {arm: {"delta": [], "scales": [], "center": []} for arm in models}
    for lo in range(0, len(active), batch):
        part = slice(lo, lo + batch)
        i = active[part]
        native = torch.as_tensor(queries[chosen[part]], dtype=torch.float32, device=device)
        head_ids = torch.as_tensor(panel["ids"][i], device=device)
        positive = head_ids >= 0
        positions = head_ids.clamp_min(0)
        item = gallery.items[positions]
        baseline = (item @ native.half()[:, :, None]).squeeze(2).float() + gallery.bias[positions].float()
        reference = baseline.masked_fill(~positive, -torch.inf).topk(50, dim=1).values
        scale = (reference[:, 0] - reference[:, 49]).clamp_min(.5)
        for name in models:
            offset = torch.as_tensor(proposals[f"{name}_offset"][part], dtype=torch.float32, device=device)
            delta = (item @ offset.half()[:, :, None]).squeeze(2).float()
            difference = ((delta - delta[:, :50].median(1, keepdim=True).values) / scale[:, None]).clamp(-2.5, 2.5)
            result[name]["delta"].append(difference.masked_fill(~positive, 0.).cpu().numpy())
            result[name]["scales"].append(scale.cpu().numpy())
            result[name]["center"].append((baseline + delta)[:, :50].median(1).values.cpu().numpy())
    output = {}
    for name, parts in result.items():
        candidates, logits = proposals[f"{name}_ids"], proposals[f"{name}_logits"]
        adjust = ((logits - np.concatenate(parts["center"])[:, None]) / np.concatenate(parts["scales"])[:, None]).clip(-2.5, 2.5)
        if (not np.isfinite(adjust).all() or np.any(candidates < 0) or np.any(candidates >= gallery.eligible)
                or np.any((candidates[:, :, None] == seeds[:, None, :]).any(2))):
            raise ValueError("Full-catalog title+10 inference returned invalid or visible tracks.")
        output[name] = {"active": active, "ids": candidates, "extra": adjust, "delta": np.concatenate(parts["delta"])}
    return output


def render_catalog(args, gallery, models):
    queries = load(args.root, f"{NATIVE}/q_holdout.npy")
    args.proposals.mkdir(parents=True, exist_ok=False)
    with load(args.root, "proc/holdout.npz") as data:
        scenario, pointer, items = (data[key] for key in ("scenario", "seed_ptr", "seed_idx"))
    for name, rows in PANELS.items():
        _, chosen, seeds = select_prefix(rows, scenario[rows], pointer, items)
        result = catalog_proposals(chosen, seeds, queries, gallery, models, args.batch)
        np.savez_compressed(args.proposals / f"{name}.npz", **result)


def inference_for(args, name, rows, queries, gallery, models):
    panel = panel_at(args.reference / f"{name}.npz", rows)
    validate_metadata(panel, gallery.eligible)
    saved = args.proposals / f"{name}.npz" if args.proposals else None
    return panel, infer(panel, queries, gallery, models, args.batch, saved)


def validate_metadata(panel, size):
    if any(np.any(panel[name] >= size) for name in ("ids", "near_ids", "final_ids")):
        raise ValueError("The parent head must be cleaned against the official track metadata before transfer.")


def apply(panel, rendered, plan):
    arm, mode, amount = plan
    rankings = panel["final_ids"].copy()
    if not amount:
        return rankings
    output = rendered[arm]
    for position, i in enumerate(output["active"]):
        n = panel["lengths"][i]
        original = panel["scores"][i, :n]
        tracks = panel["ids"][i, :n]
        span = amount * max(original[0] - original[49], 1e-4)
        scores = original + span * output["delta"][position, :n]
        if mode == "union":
            novel = output["ids"][position]
            new = ~np.isin(novel, tracks)
            ceiling = original[min(n - 1, 83)]
            tracks = np.r_[tracks, novel[new]]
            scores = np.r_[scores, ceiling + span * output["extra"][position, new]]
        order = np.argsort(-scores, kind="stable")
        tracks, scores = tracks[order], scores[order]
        blend = panel["near_weights"][i]
        if blend:
            neighbors = panel["near_ids"][i]
            valid = neighbors >= 0
            tracks = rank_candidates(tracks, scores, neighbors[valid], panel["near_scores"][i, valid], [blend])[0]
        rankings[i] = tracks[:50]
    if not np.array_equal(rankings[panel["scenario"] != SCENARIO], panel["final_ids"][panel["scenario"] != SCENARIO]):
        raise ValueError("A title+10-only adapter changed another scenario.")
    return rankings


def choose(panel, rendered):
    _, baseline = validated_parent(panel)
    split = (slice(None, 2500), slice(2500, None))

    def scores(actual):
        return [summarize(actual[part], panel["scenario"][part])["overall"] for part in split]

    curve = {CONTROL: scores(baseline)}
    for arm in ARMS:
        for mode in MODES:
            for weight in STRENGTHS:
                key = (arm, mode, weight)
                curve[key] = scores(score_rows(panel, apply(panel, rendered, key)))
    preferred = max(curve, key=lambda p: (curve[p][0]["score"], -p[2], p[1] == "head"))
    confirmed = bool(preferred[2] and curve[preferred][1]["score"] > curve[CONTROL][1]["score"])
    return preferred, confirmed, {"/".join(map(str, key)): values for key, values in curve.items()}


def oracle_diagnostics(root, panel, rendered, catalog_size):
    active = next(iter(rendered.values()))["active"]
    key = tuple(rendered)
    anchored = load(root, "feat/v3_holdout_cand.npy")
    options = [load(root, path) for path in (f"{NATIVE}/holdout_ix.npy", "nn/out_mm/holdout_ix.npy", "nn/out_mm/tail_holdout_ix.npy")]
    standalone = {name: np.empty((len(active), 2)) for name in ("frozen_BC", *key)}
    oracle = {"reference": np.empty((len(active), 2))}
    oracle.update({f"{name}_{mode}": np.empty((len(active), 2)) for name in key for mode in ("additive", "equal_width")})
    novel = dict.fromkeys(key, 0)

    def eligible(items):
        return stable_unique(items[items < catalog_size])

    for j, i in enumerate(active):
        source_row = panel["rows"][i]
        lo, hi = panel["hid_ptr"][i:i+2]
        truth = np.unique(panel["hid_idx"][lo:hi])
        ideal = IDEAL[min(len(truth), 50)]
        stable = eligible(np.r_[anchored[source_row], panel["ids"][i], panel["near_ids"][i]])
        tail = eligible(np.concatenate([value[source_row] for value in options]))
        tail = tail[~np.isin(tail, stable)]
        search = np.r_[stable, tail]

        def metric(ids):
            hit = np.isin(ids[:50], truth)
            return hit @ DISCOUNT[:len(hit)] / ideal, hit.sum() / len(truth)

        def upper(ids):
            hits = min(np.isin(truth, ids).sum(), 50)
            return IDEAL[hits] / ideal, hits / len(truth)

        standalone["frozen_BC"][j] = metric(eligible(options[0][source_row]))
        oracle["reference"][j] = upper(search)
        for name, result in rendered.items():
            candidate = result["ids"][j]
            standalone[name][j] = metric(candidate)
            oracle[f"{name}_additive"][j] = upper(np.r_[search, candidate])
            oracle[f"{name}_equal_width"][j] = upper(equal_width(stable, tail, candidate))
            novel[name] += int(np.count_nonzero(np.isin(truth, candidate) & ~np.isin(truth, search)))
    return {"scenario": SCENARIO, "playlists": len(active), "standalone": {n: score(v.mean(0)) for n, v in standalone.items()},
            "oracle": {n: score(v.mean(0)) for n, v in oracle.items()}, "novel_hidden_tracks_in_120": novel}


def reserve_scores(args, queries, gallery, models, mode, amount):
    reserve, held = inference_for(args, "reserve_65000_70000", RESERVE, queries, gallery, models)
    _, raw = validated_parent(reserve)
    result = {"parent": summarize(raw, reserve["scenario"])}
    for arm in ARMS:
        masks = score_rows(reserve, apply(reserve, held, (arm, mode, amount)))
        result[arm] = summarize(masks, reserve["scenario"])
    return result


def compare(args, gallery, models):
    started = monotonic()
    queries = load(args.root, f"{NATIVE}/q_holdout.npy")
    args.output.mkdir(parents=True, exist_ok=False)
    dev, development = inference_for(args, "development_60000_65000", DEV, queries, gallery, models)
    plan, confirmed, curve = choose(dev, development)
    mode, amount = (plan[1], plan[2]) if plan[2] else ("head", .10)
    print(f"Frozen selection {plan}, confirmation {confirmed}, fixed diagnostic {mode}/{amount}", flush=True)
    fixed, actual = inference_for(args, "validation", VAL, queries, gallery, models)
    baseline, values = validated_parent(fixed)
    scenario = fixed["scenario"]
    before = summarize(values, scenario)
    if abs(before["overall"]["score"] - args.expected) > 1e-12:
        raise ValueError("The exact frozen validation score changed.")
    rankings = {"parent": baseline, **{arm: apply(fixed, actual, (arm, mode, amount)) for arm in ARMS}}
    values = {name: score_rows(fixed, ranks) for name, ranks in rankings.items()}
    summaries = {name: summarize(raw, scenario) for name, raw in values.items()}
    selected = plan[0]
    eligible = bool(confirmed and summaries[selected]["overall"]["score"] > args.expected)
    active = selected if eligible else "parent"
    pairs = tuple((arm, "parent") for arm in ARMS) + (("fresh_matched", "old_masks"), ("fresh_diverse", "old_masks"), ("fresh_diverse", "fresh_matched"))
    intervals = paired_bootstrap(values, scenario, pairs)
    np.savez_compressed(args.output / "validation_top50.npz", rows=VAL, selected=rankings[active], **rankings)
    report = {"paper": SOURCE, "scenario": SCENARIO, "parent": args.expected, "selected": plan, "confirmed": confirmed,
              "accepted": active, "promoted": eligible, "development_rows": [60000, 62500], "confirmation_rows": [62500, 65000],
              "reserve_rows_diagnostic_only": [65000, 70000], "validation_rows": [0, 10000], "calibration": curve,
              "fixed_matched_diagnostic": [mode, amount], "validation": summaries,
              "metadata_track_count": gallery.eligible,
              "validation_retrieval": oracle_diagnostics(args.root, fixed, actual, gallery.eligible), "paired_bootstrap_95_ci": intervals,
              "changed_playlists": {arm: int(np.count_nonzero(np.any(rankings[arm] != rankings["parent"], axis=1))) for arm in ARMS},
              "seconds": monotonic() - started}
    if (args.reference / "reserve_65000_70000.npz").exists():
        report["reserve"] = reserve_scores(args, queries, gallery, models, mode, amount)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: result["overall"] for name, result in summaries.items()}), flush=True)


def finish_reserve(args, gallery, models):
    output = args.output / "metrics.json"
    report = json.loads(output.read_text(encoding="utf-8"))
    if abs(report["parent"] - args.expected) > 1e-12:
        raise ValueError("The reserve must use the already frozen comparison parent.")
    queries = load(args.root, f"{NATIVE}/q_holdout.npy")
    report["reserve"] = reserve_scores(args, queries, gallery, models, *report["fixed_matched_diagnostic"])
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: metric["overall"] for name, metric in report["reserve"].items()}), flush=True)


def export(args, gallery):
    path = args.output / "metrics.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    if not report["promoted"]:
        raise ValueError("Official test output requires a confirmed gain on fixed validation.")
    plan = tuple(report["selected"])
    test = panel_at(args.reference / "test.npz", np.arange(7000))
    validate_metadata(test, gallery.eligible)
    validated_parent(test)
    queries = load(args.root, f"{NATIVE}/q_test.npy")
    prediction = apply(test, infer(test, queries, gallery, restore(args.checkpoint, (plan[0],), gallery.device), args.batch), plan)
    score_rows(test, prediction)
    items, codes = np.unique(prediction, return_inverse=True)
    catalog = pq.ParquetFile(args.root / "proc/track_ids.parquet")
    songs = read_song_ids(catalog, items)
    playlists = test["playlist_ids"].tolist()
    if len(set(playlists)) != 7000 or not all(map(valid_id, playlists)) or not all(map(valid_id, songs)):
        raise ValueError("Official playlist or song IDs do not match the prediction mapping.")
    checksum = write_csv(args.submission, playlists, songs, codes.reshape(7000, 50), ())
    report["submission_sha256"] = checksum
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote verified 350,000 predictions | SHA-256 {checksum}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected", type=float, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--submission", type=Path)
    mode.add_argument("--render-catalog", action="store_true", help="Cache exact candidates independently of the parent heads.")
    mode.add_argument("--reserve-only", action="store_true", help="Append the already frozen reserve diagnostics.")
    parser.add_argument("--proposals", type=Path)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--min-free-gib", type=float, default=55.)
    args = parser.parse_args()
    if args.render_catalog and not args.proposals:
        parser.error("Pass an output folder with --proposals when rendering.")
    gallery = Catalog(args.root, guarded_device(args.threads, args.min_free_gib))
    gallery.eligible = pq.ParquetFile(args.root / "proc/track_text.parquet").metadata.num_rows
    if not WIDTH <= gallery.eligible <= len(gallery.items):
        raise ValueError("Official track metadata does not align with the catalog embeddings.")
    if args.submission:
        export(args, gallery)
    else:
        models = restore(args.checkpoint, ARMS, gallery.device)
        if args.render_catalog:
            render_catalog(args, gallery, models)
        elif args.reserve_only:
            finish_reserve(args, gallery, models)
        else:
            compare(args, gallery, models)


if __name__ == "__main__":
    main()
