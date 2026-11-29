"""Compare scenario-gated candidate experts with a fixed-gate control."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import xgboost as xgb
from torch import nn
from torch.nn import functional as F

from cache_interest_width_heads import replay_top50
from directional_sequence_control import export, read_panel, score, validate_lists
from export_interest_union import load_near
from interest_union import InterestStore
from scenario_union import test_store
from tail_ceiling import IDEAL, WEIGHTS
from train_top50_ranker import to_device
from train_union_top50 import slate
from transfer_cross_attention import map_correction


FIT_POOL = np.r_[10_000:50_000, 80_000:110_000]
PARENT_SCORE = .2276297393899391
SOURCE = "experiment_parallel/research_next/multiinterest/ablation/model.ubj"
ARMS = ("fixed-gate", "scenario-gates")
AMOUNTS = (0., .025, .05, .10, .15)
CALIBRATION = (62_000, 63_500, 65_000)
SEED = 28019


class ExpertRanker(nn.Module):
    def __init__(self, center, scale, contextual):
        super().__init__()
        self.contextual = contextual
        self.register_buffer("center", torch.from_numpy(center))
        self.register_buffer("scale", torch.from_numpy(scale))
        width = 72
        self.input = nn.Sequential(nn.Linear(len(center), width), nn.LayerNorm(width), nn.SiLU())
        self.experts = nn.ModuleList(nn.Sequential(nn.Linear(width * 2, width), nn.SiLU(), nn.Dropout(.10),
                                                   nn.Linear(width, 1)) for _ in range(4))
        self.fixed = nn.Parameter(torch.zeros(4))
        self.gates = nn.Sequential(nn.Linear(11, 32), nn.SiLU(), nn.Linear(32, 8))
        for expert in self.experts:
            nn.init.normal_(expert[-1].weight, std=.008)
            nn.init.zeros_(expert[-1].bias)
        nn.init.zeros_(self.gates[-1].weight)
        nn.init.zeros_(self.gates[-1].bias)

    def forward(self, features, context):
        values = features.float()
        normalized = torch.where(values.isfinite(), (values - self.center) / self.scale, 0).clamp(-10, 10)
        item = self.input(normalized)
        pooled = item[:, :50].mean(dim=1, keepdim=True).expand_as(item)
        state = torch.cat((item, pooled), dim=2)
        expert = torch.cat([branch(state) for branch in self.experts], dim=2).float()
        if self.contextual:
            weights = self.gates(context).float().reshape(-1, 2, 4).softmax(dim=2)
        else:
            weights = self.fixed.softmax(dim=0)[None, None, :].expand(len(item), 2, -1)
        residual = torch.einsum("bce,bte->bct", expert, weights)
        return 1.5 * torch.tanh(residual), weights


def query_context(store, rows):
    values = np.zeros((len(rows), 11), dtype=np.float32)
    values[np.arange(len(rows)), store.masks["scenario"][rows]] = 1.
    for i, row in enumerate(rows):
        seeds = store.seeds(row)
        n = len(seeds)
        if n:
            a, b = store.artist[seeds], store.album[seeds]
            values[i, 6:] = [n / 25, len(np.unique(a[a >= 0])) / n, len(np.unique(b[b >= 0])) / n,
                              store.has_audio[seeds].mean(), np.log1p(store.count[seeds]).mean() / 12]
    return values


def admitted(scores, valid):
    difference = (scores[:, None, :] - scores[:, :, None]) / .13
    rank = .5 + (difference.sigmoid() * valid[:, None, :]).sum(dim=2)
    return rank, ((50.5 - rank) / 3).sigmoid()


def objective(residual, routes, anchor, relevant, valid, lengths, scenario, ideal, scene_weights):
    first, second = anchor + residual[..., 0], anchor + residual[..., 1]
    rank, keep = admitted(first, valid)
    ndcg = (keep * relevant / torch.log2(1 + rank)).sum(dim=1) / ideal[lengths.clamp(max=50)]
    _, keep = admitted(second, valid)
    recall = (keep * relevant).sum(dim=1) / lengths
    combined = .4 * first + .6 * second
    bce = F.binary_cross_entropy_with_logits(2 * combined - 3.5, relevant, reduction="none")
    bce = (bce * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
    entropy = -(routes * routes.clamp_min(1e-8).log()).sum(-1).mean()
    return ((-.4 * ndcg - .6 * recall + .04 * bce) * scene_weights[scenario]).mean() - .001 * entropy


def source(root, threads):
    return InterestStore(root), xgb.Booster(model_file=str(root / SOURCE), params={"device": "cpu", "nthread": threads})


def fit(args):
    start = monotonic()
    store, old = source(args.root, args.threads)
    rows = np.sort(np.random.default_rng(SEED).choice(FIT_POOL, args.fit, replace=False))
    panel = slate(store, old, rows, args.width, original=False)
    sample = panel[0][::max(1, args.fit // 500), ::8].reshape(-1, 55).astype(np.float32)
    sample[~np.isfinite(sample)] = np.nan
    center = np.nanmedian(sample, axis=0)
    scale = np.nanmedian(np.abs(sample - center), axis=0) * 1.4826
    scale = np.nan_to_num(np.where(scale > 1e-5, scale, np.nanstd(sample, axis=0)), nan=1).clip(1e-3)
    center = np.nan_to_num(center)
    device = torch.device("cuda")
    features, valid, labels, anchor, scenarios, lengths = to_device((*panel[:3], panel[3].astype(np.float32), *panel[4:6]), device)
    context = torch.as_tensor(query_context(store, rows), device=device)
    del panel, sample
    ideal = torch.as_tensor(IDEAL, dtype=torch.float32, device=device)
    observed = (torch.bincount(scenarios, minlength=6) / len(scenarios)).cpu().numpy()
    weights = torch.as_tensor(WEIGHTS / observed, dtype=torch.float32, device=device)
    args.output.mkdir(parents=True, exist_ok=False)
    print(f"Built matched OOF slates for {len(rows):,} queries in {monotonic()-start:.1f}s", flush=True)
    history = {}
    for arm in ARMS:
        torch.manual_seed(SEED)
        ranker = ExpertRanker(center, scale, arm == "scenario-gates").to(device)
        optimizer = torch.optim.AdamW(ranker.parameters(), lr=.00065, weight_decay=.03)
        losses = []
        for epoch in range(args.epochs):
            generator = torch.Generator(device=device).manual_seed(SEED + epoch)
            order = torch.randperm(len(rows), generator=generator, device=device)
            epoch_loss = torch.zeros((), device=device)
            batches = 0
            for query in order.split(args.batch):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    residual, gates = ranker(features[query], context[query])
                loss = objective(residual, gates, anchor[query], labels[query], valid[query], lengths[query],
                                 scenarios[query], ideal, weights)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ranker.parameters(), 1.)
                optimizer.step()
                epoch_loss += loss.detach()
                batches += 1
            losses.append(float(epoch_loss / batches))
            print(f"{arm} epoch {epoch+1}/{args.epochs}, loss {losses[-1]:.6f}, elapsed {monotonic()-start:.0f}s", flush=True)
        torch.save({"state": {k: v.cpu() for k, v in ranker.state_dict().items()}, "width": args.width, "arm": arm},
                   args.output / f"{arm}.pt")
        history[arm] = losses
    (args.output / "training.json").write_text(json.dumps({"epochs": args.epochs, "fit": args.fit,
        "seed": SEED, "fit_windows": [[10_000, 50_000], [80_000, 110_000]], "width": args.width,
        "source": SOURCE, "loss": history, "seconds": monotonic() - start}, indent=2) + "\n", encoding="utf-8")


def load_models(checkpoint, device):
    models = {}
    width = None
    for arm in ARMS:
        raw = torch.load(checkpoint / f"{arm}.pt", map_location="cpu", weights_only=True)
        if raw["arm"] != arm or (width is not None and raw["width"] != width):
            raise ValueError("The matched experiment checkpoints do not agree.")
        width = raw["width"]
        state = raw["state"]
        model = ExpertRanker(state["center"].numpy(), state["scale"].numpy(), arm == "scenario-gates").to(device)
        model.load_state_dict(state)
        models[arm] = model.eval()
    return models, width


@torch.no_grad()
def forecast(store, old, rows, models, width, device, *, original, labelled):
    positions, result = [], {arm: [] for arm in models}
    gate_usage = {arm: [] for arm in models}
    for lo in range(0, len(rows), 600):
        chosen = rows[lo:lo + 600]
        batch = slate(store, old, chosen, width, original=original, labelled=labelled)
        values = torch.as_tensor(batch[0], device=device)
        ctx = torch.as_tensor(query_context(store, chosen), device=device)
        positions.append(batch[1])
        for arm, model in models.items():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                corrections, gates = model(values, ctx)
            corrections = corrections.float()
            result[arm].append((.4 * corrections[..., 0] + .6 * corrections[..., 1]).cpu().numpy())
            gate_usage[arm].append(gates.float().cpu().numpy())
        if (lo // 600 + 1) % 5 == 0:
            print(f"Scored {min(lo + len(chosen),len(rows)):,}/{len(rows):,} expert transfer queries", flush=True)
    scenarios = store.masks["scenario"][rows]
    usage = {}
    for arm, batches in gate_usage.items():
        routes = np.concatenate(batches).astype(np.float64)
        usage[arm] = {str(code): routes[scenarios == code].mean(axis=0).tolist() for code in np.unique(scenarios)}
    return np.concatenate(positions), {arm: np.concatenate(parts) for arm, parts in result.items()}, usage


def rank(panel, ids, correction, amount, near):
    baseline = panel["final_ids"].copy()
    if not amount:
        return baseline
    for i, length in enumerate(panel["lengths"]):
        head, values = panel["ids"][i, :length], panel["scores"][i, :length]
        adjust, shared = map_correction(head, ids[i], correction[i])
        if shared < 40:
            continue
        spread = max(values[0] - values[49], 1e-4)
        changed = values + amount * spread * adjust
        order = np.argsort(-changed, kind="stable")
        result = head[order]
        weight = panel["near_weights"][i]
        if weight:
            valid = panel["near_ids"][i] >= 0
            result = near.rank_candidates(result, changed[order], panel["near_ids"][i, valid], panel["near_scores"][i, valid], [weight])[0]
        baseline[i] = result[:50]
    return baseline


def compare(args):
    start = monotonic()
    from bag_wider_interest import select_rows

    device = torch.device(args.inference_device)
    store, old = source(args.root, args.threads)
    models, width = load_models(args.checkpoint, device)
    near = load_near(args.root)
    dev = select_rows(read_panel(args.heads / "development_60000_65000.npz"), CALIBRATION[0], CALIBRATION[2])
    fixed = read_panel(args.heads / "validation.npz")
    for panel in (dev, fixed):
        if not np.array_equal(replay_top50(panel, near), panel["final_ids"]):
            raise ValueError("Frozen rank head does not replay.")
    control = score(fixed, fixed["final_ids"])
    if abs(control["overall"]["score"] - args.parent_score) > 1e-12:
        raise ValueError("Unexpected fixed parent score.")
    native, delta, _ = forecast(store, old, dev["rows"], models, width, device, original=False, labelled=True)
    first = dev["rows"] < CALIBRATION[1]
    calibration = {}
    plans = [(arm, w) for arm in ARMS for w in AMOUNTS]
    for arm, weight in plans:
        selected = rank(dev, native, delta[arm], weight, near)
        calibration[arm, weight] = [score(dev, selected, subset)["overall"] for subset in (first, ~first)]
    chosen = max(plans, key=lambda plan: (calibration[plan][0]["score"], -plan[1], not plan[0].startswith("scenario")))
    baseline = calibration[ARMS[0], 0.][1]["score"]
    pass_confirmation = bool(chosen[1] and calibration[chosen][1]["score"] > baseline)
    print(f"Selection {chosen}, confirmed {pass_confirmation}", flush=True)
    native, delta, usage = forecast(store, old, fixed["rows"], models, width, device, original=True, labelled=True)
    result = {"incumbent": control}
    candidates = {"reference": fixed["final_ids"]}
    for arm in ARMS:
        candidates[arm] = rank(fixed, native, delta[arm], chosen[1], near)
        validate_lists(fixed, candidates[arm])
        result[arm] = score(fixed, candidates[arm])
    tested = result[chosen[0]]["overall"]["score"]
    alternate = result[next(a for a in ARMS if a != chosen[0])]["overall"]["score"]
    promoted = bool(pass_confirmation and tested > max(args.parent_score, alternate))
    report = {"checkpoint": str(args.checkpoint), "parent": args.parent_score, "selection_rows": [CALIBRATION[0], CALIBRATION[1]],
              "confirmation_rows": [CALIBRATION[1], CALIBRATION[2]], "validation": result,
              "selected": chosen, "confirmed": pass_confirmation, "promoted": promoted,
              "validation_gate_usage_by_scenario": usage,
              "development": {str(k): v for k, v in calibration.items()},
              "split_note": "Selection and confirmation are disjoint from this ranker fit. Earlier ancestry used the same development panel to freeze its bagged blend.",
              "seconds": monotonic() - start}
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "validation_top50.npz", rows=fixed["rows"], **candidates)
    path = args.output / "metrics.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v["overall"] for k, v in result.items()}), flush=True)
    if promoted:
        test = read_panel(args.heads / "test.npz")
        _, playlists, _ = test_store(args.root, store, args.threads)
        if not np.array_equal(test["playlist_ids"], playlists):
            raise ValueError("Official test playlist IDs do not align.")
        native, delta, _ = forecast(store, old, test["rows"], {chosen[0]: models[chosen[0]]}, width, device,
                                    original=True, labelled=False)
        ranked = rank(test, native, delta[chosen[0]], chosen[1], near)
        validate_lists(test, ranked)
        report["submission_sha256"] = export(args.root, args.output / "submission.csv", test, ranked)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "compare"))
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--heads", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--parent-score", type=float, default=PARENT_SCORE)
    parser.add_argument("--fit", type=int, default=24_000)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--inference-device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    if args.mode == "fit":
        if not 1000 <= args.fit <= len(FIT_POOL) or not 60 <= args.width <= 300 or min(args.epochs, args.batch) < 1:
            parser.error("Invalid OOF fit size, epochs, batch size, or slate width.")
        fit(args)
    else:
        if args.heads is None or args.checkpoint is None:
            parser.error("Compare needs published heads and a matched pair of checkpoints.")
        compare(args)


if __name__ == "__main__":
    main()
