"""Compare a TabM-style ensemble with a matched MLP on joined Deezer features."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import xgboost as xgb
from torch import nn
from torch.nn import functional as F

from bag_wider_interest import select_rows
from cache_interest_width_heads import digest, replay_top50, update_manifest, write_panel
from directional_sequence_control import export, read_panel, score, validate_lists
from export_interest_union import load_near
from join_interest_features import BASE_WIDTH, BLOCKS, JoinedStore
from publish_bag_heads import FILES, csv_digest, replace_heads
from scenario_union import test_store
from tail_ceiling import WEIGHTS
from train_harmonic_lambdamart import DEVELOPMENT, FIT_WINDOWS, SOURCE, paired_interval, ranks, shortlist


ARMS = ("mlp", "tabm")
MIXES = (.05, .12, .25, .40)
SEED = 41879
FEATURES = BASE_WIDTH + 1 + sum(map(len, BLOCKS.values()))


class Anchor:
    def __init__(self, root, threads):
        self.model = xgb.Booster(model_file=str(root / SOURCE), params={"device": "cpu", "nthread": threads})

    def inplace_predict(self, frame, **kwargs):
        return self.model.inplace_predict(np.ascontiguousarray(frame[:, :BASE_WIDTH]), **kwargs)


class EnsembleLinear(nn.Module):
    def __init__(self, inputs, outputs, members, *, first=False, final=False):
        super().__init__()
        self.linear = nn.Linear(inputs, outputs, bias=False)
        self.bias = nn.Parameter(torch.zeros(members, outputs))
        self.multiple = members > 1
        if self.multiple:
            gain = torch.ones(members, inputs)
            if first:
                gain.bernoulli_(.5, generator=torch.Generator().manual_seed(SEED + 1)).mul_(2).sub_(1)
            self.in_gain = nn.Parameter(gain)
            self.out_gain = nn.Parameter(torch.ones(members, outputs))
        if final:
            nn.init.zeros_(self.linear.weight)

    def forward(self, values):
        if self.multiple:
            return self.linear(values * self.in_gain) * self.out_gain + self.bias
        return self.linear(values) + self.bias


class TabularRanker(nn.Module):
    def __init__(self, knots, members):
        super().__init__()
        self.register_buffer("knots", torch.as_tensor(knots))
        self.register_buffer("interval", torch.diff(self.knots, dim=-1).clamp_min(1e-4))
        self.register_buffer("median", self.knots[:, self.knots.shape[1] // 2].clone())
        width = 128
        self.first = EnsembleLinear(knots.size, width, members, first=True)
        self.middle = EnsembleLinear(width, width, members)
        self.last = EnsembleLinear(width, 1, members, final=True)

    def forward(self, numeric):
        valid = numeric.isfinite()
        clean = torch.where(valid, numeric.float(), self.median)
        values = ((clean.unsqueeze(-1) - self.knots[:, :-1]) / self.interval).clamp(0, 1)
        encoded = torch.cat((values, (~valid).unsqueeze(-1)), dim=-1).flatten(-2).unsqueeze(-2)
        state = F.dropout(F.silu(self.first(encoded)), .08, self.training)
        state = F.dropout(F.silu(self.middle(state)), .08, self.training)
        return self.last(state).squeeze(-1).float()


def normalize(margins):
    cut = min(49, margins.shape[-1] - 1)
    boundary = margins[..., cut:cut + 1]
    return ((margins - boundary) / np.maximum(margins[..., :1] - boundary, .01)).clip(-8., 2.)


class Predictor:
    def __init__(self, model, device):
        self.model = model.eval()
        self.device = device

    @torch.inference_mode()
    def predict(self, values, margins, offsets):
        predictions = []
        for start in range(0, len(values), 8192):
            block = torch.as_tensor(values[start:start + 8192].astype(np.float16), device=self.device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                predictions.append(self.model(block).mean(dim=-1).cpu().numpy())
        anchor = np.concatenate([normalize(margins[lo:hi]) for lo, hi in zip(offsets[:-1], offsets[1:], strict=True)])
        return anchor + np.concatenate(predictions)


def training_slates(store, source, rows, width):
    count = len(rows)
    numeric = np.empty((count, width, FEATURES), dtype=np.float16)
    relevance = np.empty((count, width), dtype=np.float32)
    anchor = np.empty_like(relevance)
    hidden = np.empty(count, dtype=np.int32)
    start = monotonic()
    for lo in range(0, count, 384):
        chosen = rows[lo:lo + 384]
        block = slice(lo, lo + len(chosen))
        values, _, truth, ptr, priors = shortlist(store, source, chosen, width, targets=True)
        if np.any(np.diff(ptr) != width):
            raise ValueError("The dense shortlist must contain the requested width for every training group.")
        numeric[block] = values.reshape(len(chosen), width, FEATURES)
        relevance[block] = truth.reshape(len(chosen), width)
        anchor[block] = normalize(priors.reshape(len(chosen), width))
        hidden[block] = [len(store.truth(row)) for row in chosen]
        if lo and (lo // 384 + 1) % 8 == 0:
            print(f"Prepared {lo + len(chosen):,}/{count:,} joined slates in {monotonic() - start:.0f}s", flush=True)
    if hidden.min() <= 0:
        raise ValueError("Found an empty hidden set during ranker fit.")
    test_sample = numeric[::max(1, count // 1200), ::5].reshape(-1, FEATURES).astype(np.float32)
    test_sample[~np.isfinite(test_sample)] = np.nan
    knots = np.nanquantile(test_sample, np.linspace(.015, .985, 8), axis=0).T.astype(np.float32)
    if not np.isfinite(knots).all():
        raise ValueError("Piecewise encoding could not fit every joined input column.")
    scenario = store.masks["scenario"][rows]
    count_per_scenario = np.bincount(scenario, minlength=len(WEIGHTS))
    weights = (WEIGHTS / count_per_scenario)[scenario] * count
    full_scale = np.clip((35. / hidden) ** .38, .35, 2.7)
    return (numeric, relevance, anchor, (weights * full_scale).astype(np.float32)), knots


def ranking_loss(residual, anchor, relevant, weights):
    logits = 1.8 * (anchor.unsqueeze(-1) + residual)
    target = relevant.unsqueeze(-1)
    positives = target.sum(dim=1).clamp_min(1.)
    listwise = -(target * logits.log_softmax(dim=1)).sum(dim=1) / positives
    bce = F.softplus(logits - 2.5) - target * (logits - 2.5)
    return (weights * (listwise + .25 * bce.mean(dim=1)).mean(dim=1)).mean()


def fit(args, store, source, device):
    start = monotonic()
    pool = np.concatenate([np.arange(lo, hi) for lo, hi in FIT_WINDOWS])
    rows = np.sort(np.random.default_rng(SEED).choice(pool, args.fit, replace=False))
    arrays, knots = training_slates(store, source, rows, args.width)
    data = tuple(torch.as_tensor(value, device=device) for value in arrays)
    del arrays
    models, all_history = {}, {}
    for arm, members in zip(ARMS, (1, 4), strict=True):
        torch.manual_seed(SEED)
        model = TabularRanker(knots, members).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0008, weight_decay=.02)
        history = []
        for epoch in range(args.epochs):
            model.train()
            generator = torch.Generator(device=device).manual_seed(SEED + epoch)
            order = torch.randperm(len(rows), generator=generator, device=device)
            losses = []
            for batch in order.split(args.batch):
                values, labels, prior, weights = (value[batch] for value in data)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss = ranking_loss(model(values), prior, labels, weights)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                losses.append(loss.detach())
            history.append(float(torch.stack(losses).mean()))
            print(f"{arm} epoch {epoch + 1}/{args.epochs}, loss {history[-1]:.6f}, {monotonic() - start:.0f}s elapsed", flush=True)
        checkpoint = {"model": {name: tensor.cpu() for name, tensor in model.state_dict().items()},
                      "members": members, "width": args.width}
        torch.save(checkpoint, args.output / f"{arm}.pt")
        models[arm] = Predictor(model, device)
        all_history[arm] = history
    metadata = {"queries": len(rows), "fit_windows": FIT_WINDOWS, "anchor_train_window": [50_000, 56_000],
                "feature_count": FEATURES, "fit_seed": SEED, "width": args.width,
                "batch": args.batch, "epochs": args.epochs, "training_loss": all_history,
                "seconds": monotonic() - start}
    update_manifest(args.output / "training.json", metadata)
    return models, metadata


def load_models(args, device):
    report = json.loads((args.output / "training.json").read_text())
    models = {"width": report["width"]}
    for arm in ARMS:
        state = torch.load(args.output / f"{arm}.pt", map_location="cpu", weights_only=True)
        model = TabularRanker(state["model"]["knots"].numpy(), state["members"])
        model.load_state_dict(state["model"])
        models[arm] = Predictor(model.to(device), device)
    return models, report


def prepare_test(args, store, panel):
    catalog, playlists, _ = test_store(args.root, store, args.threads)
    store.open_blocks("test")
    if not np.array_equal(panel["playlist_ids"], playlists):
        raise ValueError("Official test playlist IDs changed.")
    return catalog, playlists


def validate_catalog(panel, ids, limit):
    validate_lists(panel, ids)
    if limit is not None and np.any(ids >= limit):
        raise ValueError("A ranked track is outside the official metadata catalog.")


def publish(args, source, models, near, report):
    if not report["promoted"] or not report.get("submission_sha256"):
        raise ValueError("Publication requires a confirmed fixed winner and a verified submission.")
    store = JoinedStore(args.root)
    chosen = tuple(report["selected"])
    validation = report["validation"][chosen[0]]["overall"]["score"]
    checksum = report["submission_sha256"]
    args.successor.mkdir(parents=True, exist_ok=False)
    path = args.successor / "manifest.json"
    source_manifest = args.heads / "manifest.json"
    manifest = {"schema_version": 1, "parent_manifest": str(source_manifest), "parent_manifest_sha256": digest(source_manifest),
                "recipe": str(args.output / "metrics.json"), "selected": chosen, "validation_score": validation,
                "test_sha256": checksum, "sparse_actions": "exact frozen parent actions", "files": {}, "complete": False,
                "catalog_limit": args.catalog_limit,
                "attention_gate_fit_rows": [60_000, 62_000],
                "models": {str(file): digest(file) for file in (args.output / f"{chosen[0]}.pt", args.root / SOURCE)}}
    for name in FILES:
        panel = read_panel(args.heads / name)
        is_test = name == "test.npz"
        if is_test:
            catalog, playlists = prepare_test(args, store, panel)
        heads = []
        final = ranks(store, source, models, panel, near, (chosen,),
                      original=is_test or name == "validation.npz", heads=heads,
                      catalog_limit=args.catalog_limit, predict=Predictor.predict)[0]
        validate_catalog(panel, final, args.catalog_limit)
        replace_heads(panel, heads, final)
        if is_test:
            if csv_digest(catalog, playlists, final) != checksum:
                raise ValueError("Published test ranks do not replay the verified submission SHA-256.")
            panel["submission_sha256"] = np.asarray(checksum)
        panel_file = args.successor / name
        metric = write_panel(panel_file, panel, near, None if is_test else store, validation if name == "validation.npz" else None)
        manifest["files"][name] = {"rows": [int(panel["rows"][0]), int(panel["rows"][-1]) + 1],
                                   "sha256": digest(panel_file), "score": metric, "mode": "test" if is_test else "labelled"}
        if name.startswith("reserve_"):
            manifest["files"][name]["selection_allowed"] = False
        update_manifest(path, manifest)
        print(f"Verified successor {name}", flush=True)
        if is_test:
            store = JoinedStore(args.root)
    manifest["complete"] = True
    update_manifest(path, manifest)


def compare(args, store, source, models, near, metadata):
    start = monotonic()
    dev = select_rows(read_panel(args.heads / "development_60000_65000.npz"), DEVELOPMENT[0], DEVELOPMENT[2])
    fixed = read_panel(args.heads / "validation.npz")
    for panel in (dev, fixed):
        if not np.array_equal(replay_top50(panel, near), panel["final_ids"]):
            raise ValueError("The parent head does not reproduce its frozen ranks.")
    parent = score(fixed, fixed["final_ids"])
    if abs(parent["overall"]["score"] - args.parent_score) > 1e-12:
        raise ValueError("The parent fixed score changed.")

    base = ("parent", 0.)
    trials = (base, *((arm, weight) for arm in ARMS for weight in MIXES))
    all_dev = ranks(store, source, models, dev, near, trials, original=False,
                    catalog_limit=args.catalog_limit, predict=Predictor.predict)
    split = dev["rows"] < DEVELOPMENT[1]
    development = {plan: [score(dev, ids, part)["overall"] for part in (split, ~split)]
                   for plan, ids in zip(trials, all_dev, strict=True)}
    chosen = max(trials[1:], key=lambda plan: (development[plan][0]["score"], -plan[1]))
    confirmed = all(c["score"] > r["score"] for c, r in zip(development[chosen], development[base], strict=True))
    print(f"Development selected {chosen}, confirmed {confirmed}", flush=True)
    plans = (base, *((name, chosen[1]) for name in ARMS))
    top = ranks(store, source, models, fixed, near, plans, original=True,
                catalog_limit=args.catalog_limit, predict=Predictor.predict)
    for run in top:
        validate_catalog(fixed, run, args.catalog_limit)
    validation = {name: score(fixed, values) for (name, _), values in zip(plans, top, strict=True)}
    promote = confirmed and validation[chosen[0]]["overall"]["score"] > args.parent_score
    intervals = {name: paired_interval(fixed, top[0], ids) for (name, _), ids in zip(plans[1:], top[1:], strict=True)}
    intervals["tabm_minus_mlp"] = paired_interval(fixed, top[1], top[2])
    report = {"parent_score": args.parent_score, "parent_heads": str(args.heads), "training": metadata, "selected": chosen,
              "confirmed": confirmed, "promoted": promote, "development": {str(key): value for key, value in development.items()},
              "selection_rows": list(DEVELOPMENT[:2]), "confirmation_rows": list(DEVELOPMENT[1:]), "validation": validation,
              "catalog_limit": args.catalog_limit, "paired_score_delta_bootstrap": intervals,
              "seconds": monotonic() - start}
    report_file = args.output / "metrics.json"
    np.savez_compressed(args.output / "validation_top50.npz", rows=fixed["rows"],
                        **{name: ids for (name, _), ids in zip(plans, top, strict=True)})
    update_manifest(report_file, report)
    print(json.dumps({name: value["overall"] for name, value in validation.items()}), flush=True)
    if promote:
        test = read_panel(args.heads / "test.npz")
        prepare_test(args, store, test)
        ranked = ranks(store, source, models, test, near, (chosen,), original=True,
                       catalog_limit=args.catalog_limit, predict=Predictor.predict)[0]
        validate_catalog(test, ranked, args.catalog_limit)
        report["submission_sha256"] = export(args.root, args.output / "submission.csv", test, ranked)
        update_manifest(report_file, report)
        if args.successor:
            publish(args, source, models, near, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--heads", type=Path, required=True)
    parser.add_argument("--parent-score", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--successor", type=Path)
    parser.add_argument("--catalog-limit", type=int)
    parser.add_argument("--fit", type=int, default=18_000)
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=80)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fit-only", action="store_true")
    mode.add_argument("--resume-fit", action="store_true")
    mode.add_argument("--publish-only", action="store_true")
    args = parser.parse_args()
    if args.fit < 1000 or not 50 <= args.width <= 300 or min(args.epochs, args.batch) < 1:
        parser.error("Invalid fit size, width, epochs or batch size")
    if args.publish_only and not args.successor:
        parser.error("Publication needs a separate successor directory")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    source = Anchor(args.root, args.threads)
    if args.resume_fit or args.publish_only:
        models, metadata = load_models(args, device)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        models, metadata = fit(args, JoinedStore(args.root), source, device)
        models["width"] = args.width
    if args.fit_only:
        return
    near = load_near(args.root)
    if args.publish_only:
        publish(args, source, models, near, json.loads((args.output / "metrics.json").read_text()))
    else:
        compare(args, JoinedStore(args.root), source, models, near, metadata)


if __name__ == "__main__":
    main()
