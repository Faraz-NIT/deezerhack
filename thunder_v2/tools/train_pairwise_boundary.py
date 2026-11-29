"""Test antisymmetric candidate comparisons inside the playlist rank boundary."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import xgboost as xgb
from torch import nn
from torch.nn import functional as F

from bag_wider_interest import scenario_weights, select_rows
from cache_interest_width_heads import digest, update_manifest, write_panel
from directional_sequence_control import export, score
from export_interest_union import load_near
from publish_bag_heads import FILES, csv_digest, replace_heads
from train_dart_interest import CatalogStore, PARENT, RESERVE, frozen, prepare_test, validate
from train_harmonic_lambdamart import DEVELOPMENT, FIT_WINDOWS, SOURCE, paired_interval, shortlist
from train_neural_union import build


ARMS = ("pointwise", "pairwise")
BANDS = ((24, 40), (40, 60), (60, 85))
START, END = BANDS[0][0], BANDS[-1][1]
WINDOW = END - START
NEIGHBOR = 12
MIXES = (.03, .07, .15, .30)
SEED = 41896
FEATURES = 52
PAIRS = 16


class Ranker(nn.Module):
    def __init__(self, center, scale, interactions):
        super().__init__()
        self.register_buffer("center", torch.as_tensor(center))
        self.register_buffer("scale", torch.as_tensor(scale))
        width = 96
        self.encoder = nn.Sequential(nn.Linear(FEATURES * 2, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.unary = nn.Linear(width, 1)
        self.interactions = nn.Linear(width, 24, bias=False) if interactions else None
        nn.init.zeros_(self.unary.weight)
        nn.init.zeros_(self.unary.bias)

    def forward(self, data):
        values = data.float()
        missing = ~values.isfinite()
        normal = torch.where(missing, 0, (values - self.center) / self.scale).clamp(-10, 10)
        hidden = self.encoder(torch.cat((normal, missing.to(normal.dtype)), dim=-1))
        unary = self.unary(hidden).squeeze(-1).float()
        cross = None if self.interactions is None else self.interactions(hidden).float().chunk(2, dim=-1)
        return unary, cross

    def pair_margin(self, data, positive, negative):
        unary, cross = self(data)
        gap = unary.gather(1, positive) - unary.gather(1, negative)
        if cross is not None:
            rows = torch.arange(len(data), device=data.device)[:, None]
            u, v = cross
            joint = (u[rows, positive] * v[rows, negative] - u[rows, negative] * v[rows, positive]).sum(dim=-1)
            gap = gap + joint / np.sqrt(12)
        return gap

    def statements(self, data):
        unary, cross = self(data)
        margin = unary.unsqueeze(-1) - unary.unsqueeze(-2)
        if cross is not None:
            u, v = cross
            product = u @ v.transpose(-1, -2)
            margin = margin + (product - product.transpose(-1, -2)).float() / np.sqrt(12)
        return margin


def comparable():
    position = np.arange(START, END)
    group = np.searchsorted([right for _, right in BANDS], position, side="right")
    distance = np.abs(position[:, None] - position[None, :])
    return (distance > 0) & (distance <= NEIGHBOR) & (group[:, None] == group[None, :])


def sample_pairs(labels, pairs, rng):
    positive = np.flatnonzero(labels & pairs[:, ~labels].any(axis=1))
    if not len(positive):
        return None
    left = rng.choice(positive, size=PAIRS, replace=len(positive) < PAIRS)
    right = np.empty(PAIRS, dtype=np.int16)
    for i, index in enumerate(left):
        candidates = np.flatnonzero(pairs[index] & ~labels)
        weight = np.where((index + START < 50) != (candidates + START < 50), 1.8, 1.) / (1 + np.abs(index - candidates))
        right[i] = rng.choice(candidates, p=weight / weight.sum())
    return left, right


def training_slates(store, source, rows):
    features = np.empty((len(rows), WINDOW, FEATURES), dtype=np.float16)
    left = np.empty((len(rows), PAIRS), dtype=np.int16)
    right = np.empty_like(left)
    prior = np.empty((len(rows), PAIRS), dtype=np.float32)
    chosen_rows = np.empty(len(rows), dtype=np.int64)
    rng = np.random.default_rng(SEED + 1)
    pairs = comparable()
    n = 0
    start = monotonic()
    for lo in range(0, len(rows), 512):
        block = rows[lo:lo + 512]
        frame, _, labels, ptr, anchor = shortlist(store, source, block, END, targets=True)
        for i, row in enumerate(block):
            begin, end = ptr[i:i + 2]
            if end - begin != END:
                continue
            targets = labels[begin + START:end]
            chosen = sample_pairs(targets, pairs, rng)
            if chosen is None:
                continue
            positive, negative = chosen
            values = anchor[begin + START:end]
            span = max(float(values[0] - values[-1]), .01)
            features[n] = frame[begin + START:end]
            left[n], right[n] = positive, negative
            prior[n] = .6 * (values[positive] - values[negative]) / span
            chosen_rows[n] = row
            n += 1
        if (lo // 512 + 1) % 6 == 0:
            print(f"Prepared {lo + len(block):,}/{len(rows):,} groups ({n:,} comparable) in {monotonic() - start:.0f}s", flush=True)
    if n < len(rows) * .40:
        raise ValueError("Too few fitting playlists provide actual labelled comparisons in the cutoff bands.")
    sample = features[:n:max(1, n // 1200), ::4].reshape(-1, FEATURES).astype(np.float32)
    sample[~np.isfinite(sample)] = np.nan
    center = np.nan_to_num(np.nanmedian(sample, axis=0))
    mad = 1.4826 * np.nanmedian(np.abs(sample - center), axis=0)
    scale = np.nan_to_num(np.where(mad > 1e-5, mad, np.nanstd(sample, axis=0)), nan=1.).clip(1e-3)
    scene = store.masks["scenario"][chosen_rows[:n]]
    hidden = np.asarray([len(store.truth(row)) for row in chosen_rows[:n]])
    _, weight = scenario_weights(scene, hidden)
    return (features[:n], left[:n], right[:n], prior[:n], weight.astype(np.float32)), center, scale


def fit(args, store, device):
    start = monotonic()
    pool = np.concatenate([np.arange(lo, hi) for lo, hi in FIT_WINDOWS])
    rows = np.sort(np.random.default_rng(SEED).choice(pool, args.fit, replace=False))
    source = xgb.Booster(model_file=str(args.root / SOURCE), params={"device": "cpu", "nthread": args.threads})
    arrays, center, scale = training_slates(store, source, rows)
    size = len(arrays[0])
    train = tuple(torch.as_tensor(a, device=device) for a in arrays)
    del arrays
    history = {}
    for arm in ARMS:
        torch.manual_seed(SEED)
        ranker = Ranker(center, scale, arm == "pairwise").to(device)
        optimizer = torch.optim.AdamW(ranker.parameters(), lr=.0007, weight_decay=.03)
        history[arm] = []
        for epoch in range(args.epochs):
            order = torch.randperm(size, generator=torch.Generator(device=device).manual_seed(SEED + epoch), device=device)
            losses = []
            for batch in order.split(args.batch):
                values, a, b, before, weight = (array[batch] for array in train)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    correction = ranker.pair_margin(values, a.long(), b.long())
                    loss = (weight * (F.softplus(-(correction + before)) + .008 * correction.square()).mean(dim=1)).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ranker.parameters(), 1.)
                optimizer.step()
                losses.append(loss.detach())
            history[arm].append(float(torch.stack(losses).mean()))
            print(f"{arm} epoch {epoch + 1}/{args.epochs}: {history[arm][-1]:.6f}", flush=True)
        state = {key: val.cpu() for key, val in ranker.state_dict().items()}
        torch.save(state, args.output / f"{arm}.pt")
    recipe = {"fit_windows": FIT_WINDOWS, "anchor_training_window": [50_000, 56_000], "anchor": str(SOURCE),
              "fit_queries": len(rows), "comparable_queries": size, "pairs_per_query": PAIRS, "fit_seed": SEED,
              "catalog_limit": args.catalog_limit, "band_zero_based": BANDS, "comparability_radius": NEIGHBOR,
              "features": FEATURES, "epochs": args.epochs, "batch": args.batch, "training_loss": history,
              "seconds": monotonic() - start, "labels": "Original masked hidden tracks"}
    update_manifest(args.output / "training.json", recipe)


def load_models(args, device):
    info = json.loads((args.output / "training.json").read_text())
    if info["catalog_limit"] != args.catalog_limit:
        raise ValueError("The fitted candidate metadata count changed.")
    models = {}
    for arm in ARMS:
        state = torch.load(args.output / f"{arm}.pt", weights_only=True, map_location="cpu")
        ranker = Ranker(state["center"], state["scale"], arm == "pairwise")
        ranker.load_state_dict(state)
        models[arm] = ranker.to(device).eval()
    return models, info


def candidate_features(store, panel, offset, rows):
    frame, ids, _, ptr = build(store, rows)
    features = np.full((len(rows), WINDOW, FEATURES), np.nan, dtype=np.float16)
    available = np.zeros((len(rows), WINDOW), dtype=bool)
    for j, source in enumerate(ids):
        i = offset + j
        head = panel["ids"][i, START:min(END, panel["lengths"][i])]
        where = np.searchsorted(source, head)
        match = where < len(source)
        match[match] = source[where[match]] == head[match]
        own = np.flatnonzero(match)
        features[j, own] = frame[ptr[j] + where[own]]
        available[j, own] = True
    return features, available


def revise(ids, values, known, correction, strength):
    result = ids.copy()
    for lo, hi in BANDS:
        movable = np.flatnonzero(known[lo-START:hi-START]) + lo
        if len(movable) < 2:
            continue
        scores = values[movable]
        span = max(scores[0] - scores[-1], 1e-5)
        preference = scores + strength * span * correction[movable - START]
        order = np.argsort(-preference, kind="stable")
        result[movable] = ids[movable[order]]
    return result


@torch.inference_mode()
def ranks(store, models, panel, near, plans, device, *, pre_near=None):
    rows = panel["rows"]
    result = np.empty((len(plans), len(rows), 50), dtype=np.int32)
    base_mask = torch.as_tensor(comparable(), device=device)
    arms = {arm for arm, weight in plans if weight}
    for start in range(0, len(rows), 256):
        block = rows[start:start + 256]
        frame, known = candidate_features(store, panel, start, block)
        inputs = torch.as_tensor(frame, device=device)
        keep = torch.as_tensor(known, device=device)
        eligible = base_mask & keep[:, :, None] & keep[:, None, :]
        count = eligible.sum(-1).clamp_min(1)
        terms = {}
        for arm in arms:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                margins = models[arm].statements(inputs)
            terms[arm] = ((margins.mul(.5).tanh() * eligible).sum(-1) / count).cpu().numpy()
        for j in range(len(block)):
            i = start + j
            ids, values = panel["ids"][i, :panel["lengths"][i]], panel["scores"][i, :panel["lengths"][i]]
            valid = panel["near_ids"][i] >= 0
            weight = panel["near_weights"][i]
            for a, (arm, strength) in enumerate(plans):
                if not strength:
                    result[a, i] = panel["final_ids"][i]
                    continue
                amended = revise(ids, values, known[j], terms[arm][j], strength)
                if pre_near is not None:
                    pre_near.append((amended, values))
                if weight:
                    amended = near.rank_candidates(amended, values, panel["near_ids"][i, valid], panel["near_scores"][i, valid], [weight])[0]
                result[a, i] = amended[:50]
        if start and (start // 256 + 1) % 10 == 0:
            print(f"Scored {start + len(block):,}/{len(rows):,} boundary slates", flush=True)
    return result


def compare(args, store, models, info, device):
    start = monotonic()
    near = load_near(args.root)
    manifest = json.loads((args.heads / "manifest.json").read_text())
    dev = select_rows(frozen(args, "development_60000_65000.npz", manifest, near), DEVELOPMENT[0], DEVELOPMENT[2])
    fixed = frozen(args, "validation.npz", manifest, near)
    if not np.array_equal(fixed["rows"], np.arange(10_000)) or abs(score(fixed, fixed["final_ids"])["overall"]["score"] - args.parent_score) > 1e-12:
        raise ValueError("The 10,000-row fixed parent score changed.")
    plans = (PARENT, *((arm, strength) for arm in ARMS for strength in MIXES))
    test_dev = ranks(store, models, dev, near, plans, device)
    first = dev["rows"] < DEVELOPMENT[1]
    development = {p: [score(dev, top, s)["overall"] for s in (first, ~first)] for p, top in zip(plans, test_dev)}
    trial = max(plans[1:], key=lambda p: (development[p][0]["score"], -p[1]))
    selected = trial if development[trial][0]["score"] > development[PARENT][0]["score"] else PARENT
    confirmed = selected != PARENT and development[selected][1]["score"] > development[PARENT][1]["score"]
    print(f"Development selected {selected}, best challenger {trial}, confirmed {confirmed}", flush=True)
    fixed_plans = (PARENT, *((arm, trial[1]) for arm in ARMS))
    predictions = ranks(store, models, fixed, near, fixed_plans, device)
    for ranking in predictions:
        validate(args, fixed, ranking)
    metrics = {arm: score(fixed, top) for (arm, _), top in zip(fixed_plans, predictions)}
    intervals = {arm: paired_interval(fixed, predictions[0], top) for (arm, _), top in zip(fixed_plans[1:], predictions[1:])}
    intervals["pairwise_minus_pointwise"] = paired_interval(fixed, predictions[1], predictions[2])
    promoted = bool(confirmed and metrics[selected[0]]["overall"]["score"] > args.parent_score)
    report = {"parent_score": args.parent_score, "parent_heads": str(args.heads), "training": info,
              "selection_rows": list(DEVELOPMENT[:2]), "confirmation_rows": list(DEVELOPMENT[1:]),
              "selected": selected, "best_nonzero_challenger": trial, "confirmed": confirmed, "promoted": promoted,
              "development": {str(key): value for key, value in development.items()}, "validation": metrics,
              "paired_score_delta_bootstrap": intervals, "seconds": monotonic() - start}
    file = args.output / "metrics.json"
    np.savez_compressed(args.output / "validation_top50.npz", rows=fixed["rows"],
                        **{arm: top for (arm, _), top in zip(fixed_plans, predictions)})
    update_manifest(file, report)
    print(json.dumps({arm: result["overall"] for arm, result in metrics.items()}), flush=True)
    if RESERVE in manifest["files"]:
        reserve = frozen(args, RESERVE, manifest, near)
        top = ranks(store, models, reserve, near, fixed_plans, device)
        report["reserve"] = {"used_for_selection": False, "results": {arm: score(reserve, ids)["overall"] for (arm, _), ids in zip(fixed_plans, top)}}
        update_manifest(file, report)
    if promoted:
        manifest = json.loads((args.heads / "manifest.json").read_text())
        test = frozen(args, "test.npz", manifest, near)
        catalog, playlists = prepare_test(args, store, test)
        final = ranks(store, models, test, near, (selected,), device)[0]
        validate(args, test, final)
        output = args.output / "submission.csv"
        checksum = export(args.root, output, test, final)
        if not checksum == csv_digest(catalog, playlists, final) == digest(output):
            raise ValueError("The official ranking replay does not reproduce the CSV digest.")
        report["submission_sha256"] = checksum
        update_manifest(file, report)


def publish(args, store, models, device):
    report = json.loads((args.output / "metrics.json").read_text())
    if not report["promoted"] or not report.get("submission_sha256"):
        raise ValueError("Publication requires the paired confirmation and verified test submission.")
    parent_file = args.heads / "manifest.json"
    parent = json.loads(parent_file.read_text())
    if not parent["complete"]:
        raise ValueError("Publication needs all five frozen parent panels.")
    args.successor.mkdir(parents=True, exist_ok=False)
    manifest_path = args.successor / "manifest.json"
    selected = tuple(report["selected"])
    digest_test = report["submission_sha256"]
    expected = report["validation"][selected[0]]["overall"]["score"]
    model = args.output / f"{selected[0]}.pt"
    manifest = {"schema_version": 1, "metadata_count": args.catalog_limit, "parent_manifest": str(parent_file),
                "parent_manifest_sha256": digest(parent_file), "complete": False, "files": {}, "selected": selected,
                "validation_score": expected, "test_sha256": digest_test, "models": {str(model): digest(model)},
                "recipe": str(args.output / "metrics.json"), "selection_rows": list(DEVELOPMENT[:2]),
                "confirmation_rows": list(DEVELOPMENT[1:]), "attention_gate_fit_rows": [60_000, 62_000],
                "sparse_actions": "Exact frozen parent weights and sparse candidates"}
    near = load_near(args.root)
    for name in FILES:
        panel = frozen(args, name, parent, near)
        is_test = name == "test.npz"
        if is_test:
            catalog, playlists = prepare_test(args, store, panel)
        heads = []
        choices = ranks(store, models, panel, near, (selected,), device, pre_near=heads)[0]
        validate(args, panel, choices)
        replace_heads(panel, heads, choices)
        if is_test:
            if csv_digest(catalog, playlists, choices) != digest_test:
                raise ValueError("Successor test candidates do not reproduce the verified submission.")
            panel["submission_sha256"] = np.asarray(digest_test)
        output = args.successor / name
        metric = write_panel(output, panel, near, None if is_test else store, expected if name == "validation.npz" else None)
        manifest["files"][name] = {"rows": [int(panel["rows"][0]), int(panel["rows"][-1]) + 1], "sha256": digest(output),
                                   "score": metric, "mode": "test" if is_test else "labelled"}
        if name == RESERVE:
            manifest["files"][name]["selection_allowed"] = False
        update_manifest(manifest_path, manifest)
        print(f"Verified successor {name}", flush=True)
        if is_test:
            store = CatalogStore(args.root, args.catalog_limit)
    manifest["complete"] = True
    update_manifest(manifest_path, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "compare", "publish"))
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--catalog-limit", type=int, required=True)
    parser.add_argument("--heads", type=Path)
    parser.add_argument("--parent-score", type=float)
    parser.add_argument("--successor", type=Path)
    parser.add_argument("--fit", type=int, default=24_000)
    parser.add_argument("--batch", type=int, default=192)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if not (1000 <= args.fit <= 70_000 and min(args.batch, args.epochs) > 0 and args.catalog_limit > 50):
        parser.error("Invalid fit size, training dimensions or eligible catalog count")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    store = CatalogStore(args.root, args.catalog_limit)
    if args.mode == "fit":
        args.output.mkdir(parents=True, exist_ok=False)
        fit(args, store, device)
        return
    if args.heads is None or args.parent_score is None:
        parser.error("Held-out scoring and publishing require a verified parent panel and score")
    models, recipe = load_models(args, device)
    if args.mode == "compare":
        compare(args, store, models, recipe, device)
    else:
        if args.successor is None:
            parser.error("Publication needs a distinct successor directory")
        publish(args, store, models, device)


if __name__ == "__main__":
    main()
