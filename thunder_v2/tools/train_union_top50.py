"""Learn a top-50 correction on the stronger multi-interest candidate pool."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import xgboost as xgb
from torch import nn
from torch.nn import functional as F

from adapt_neural_retrieval import seed_matrix
from interest_union import InterestStore
from near_duplicate_retrieval import rank_candidates
from scenario_union import NEIGHBOR, dense_blend
from tail_ceiling import DISCOUNT, IDEAL, SCENARIOS, WEIGHTS, summarize
from train_neural_union import HEAD, build, canonical
from train_top50_ranker import Top50Ranker, to_device, top50_loss


FIT = np.r_[10_000:50_000, 80_000:110_000]
DEV = np.arange(75_000, 80_000)
VAL = np.arange(10_000)
STRENGTHS = (0.15, .30, .50, .75, 1.0)
SOURCE = "experiment_parallel/research_next/multiinterest/ablation"
ANCHOR_SCORE = 0.2263644748


class CandidateContextRanker(nn.Module):
    def __init__(self, center, scale, item, audio):
        super().__init__()
        width = 96
        self.register_buffer("center", torch.from_numpy(center))
        self.register_buffer("scale", torch.from_numpy(scale))
        self.register_buffer("item", item, persistent=False)
        self.register_buffer("audio", audio, persistent=False)
        self.collab = nn.Linear(item.shape[1], width, bias=False)
        self.acoustic = nn.Linear(audio.shape[1], width, bias=False)
        self.position = nn.Embedding(25, width)
        self.scenario = nn.Embedding(6, width)
        self.empty = nn.Parameter(torch.zeros(1, 1, width))
        seed_encoder = nn.TransformerEncoderLayer(width, 4, width * 2, dropout=.10, batch_first=True, norm_first=True)
        self.context = nn.TransformerEncoder(seed_encoder, 2, enable_nested_tensor=False)
        self.project = nn.Sequential(nn.Linear(len(center), width), nn.LayerNorm(width), nn.SiLU())
        self.attend = nn.MultiheadAttention(width, 4, batch_first=True, dropout=.10)
        self.out = nn.Sequential(nn.Linear(width * 3, width), nn.LayerNorm(width), nn.SiLU(), nn.Dropout(.15), nn.Linear(width, 1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def item_features(self, ids):
        ix = ids.clamp_min(0)
        collaborative = F.normalize(self.item[ix].float(), dim=-1, eps=1e-5)
        audio = F.normalize(self.audio[ix].float(), dim=-1, eps=1e-5)
        return self.collab(collaborative) + .5 * self.acoustic(audio)

    def forward(self, values, scenario, candidates, visible):
        query = self.scenario(scenario).unsqueeze(1)
        positions = self.position(torch.arange(visible.shape[1], device=values.device))[None, :, :]
        seeded = self.item_features(visible) + .15 * positions * (scenario != 5)[:, None, None]
        context = torch.cat((query + self.empty, seeded), dim=1)
        mask = F.pad(visible < 0, (1, 0), value=False)
        keyed = self.context(context, src_key_padding_mask=mask)
        raw = values.float()
        numeric = self.project(torch.where(raw.isfinite(), (raw - self.center) / self.scale, 0).clamp(-12, 12))
        latent = self.item_features(candidates)
        attended = self.attend(numeric + latent + query, keyed, keyed, key_padding_mask=mask, need_weights=False)[0]
        return 1.5 * torch.tanh(self.out(torch.cat((numeric, latent, attended), dim=-1)).squeeze(-1).float())


def slate(store, model, rows, width, original=False, *, labelled=True, trees=48, mixture=.70):
    features = np.full((len(rows), width, 55), np.nan, dtype=np.float16)
    ids = np.full((len(rows), width), -1, dtype=np.int32)
    labels = np.zeros((len(rows), width), dtype=np.float32)
    scores = np.full((len(rows), width), -1000, dtype=np.float64)
    exact = np.full((len(rows), width), -np.inf, dtype=np.float64)
    lengths = np.empty(len(rows), dtype=np.int32)
    spans = np.empty(len(rows), dtype=np.float64)
    for lo in range(0, len(rows), 256):
        batch = rows[lo:lo + 256]
        frame, tracks, _, ptr = build(store, batch)
        native_score = model.inplace_predict(frame, iteration_range=(0, trees))
        for i, row in enumerate(batch):
            all_ids = tracks[i]
            all_scores = native_score[ptr[i]:ptr[i + 1]]
            observed = store.seeds(row)
            base = store.base(row, store.ranked(row, observed), observed, original)
            learned = canonical(all_ids, all_scores, observed, HEAD)
            full, order_value = dense_blend(base, learned, mixture)
            inferred = all_ids[np.argsort(-all_scores, kind="stable")]
            chosen = np.r_[full, inferred[~np.isin(inferred, full)]][:width]
            p = lo + i
            n = len(chosen)
            ids[p, :n] = chosen
            if labelled:
                labels[p, :n] = np.isin(chosen, store.truth(row))
            known = min(len(full), width)
            spread = max(order_value[0] - order_value[49], 1e-4)
            anchor = (order_value[:known] - order_value[49]) / spread
            beyond = anchor[-1] - .003 * np.arange(1, n - known + 1)
            scores[p, :n] = np.r_[anchor, beyond]
            exact[p, :n] = np.r_[order_value[:known], order_value[49] + spread * beyond]
            lengths[p], spans[p] = known, spread
            lookup = np.searchsorted(all_ids, chosen)
            found = lookup < len(all_ids)
            found[found] &= all_ids[lookup[found]] == chosen[found]
            kept = np.flatnonzero(found)
            features[p, kept, :52] = frame[ptr[i] + lookup[kept]]
            features[p, kept, 52] = all_scores[lookup[kept]]
            features[p, :n, 53] = scores[p, :n]
            features[p, :n, 54] = np.log1p(np.arange(n))
    scenarios = store.masks["scenario"][rows]
    truth_lengths = np.diff(store.masks["hid_ptr"])[rows] if labelled else np.zeros(len(rows), dtype=np.int32)
    return features, ids, labels, scores, scenarios, truth_lengths, exact, lengths, spans


def ranked(ids, scores, strength, correction):
    if not strength:
        return ids[:, :50]
    order = np.argsort(-(scores + strength * correction), axis=1, kind="stable")[:, :50]
    return np.take_along_axis(ids, order, axis=1)


def device_panel(panel, device, masks, rows):
    features, ids, labels, scores, scenarios, lengths, *_ = panel
    core = to_device((features, ids, labels, scores.astype(np.float32), scenarios, lengths), device)
    visible = seed_matrix(rows, masks["seed_ptr"], masks["seed_idx"])
    return (*core, torch.as_tensor(ids, device=device), torch.as_tensor(visible, device=device))


def correction(model, inputs, context, candidates, visible, cross):
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        if cross:
            return model(inputs, context, candidates, visible)
        return model(inputs, context)


@torch.no_grad()
def predict(model, panel, step, cross):
    model.eval()
    values, _, _, _, scenarios, _, candidates, visible = panel
    blocks = []
    for i in range(0, len(values), step):
        stop = i + step
        blocks.append(correction(model, values[i:stop], scenarios[i:stop], candidates[i:stop], visible[i:stop], cross).cpu())
    return torch.cat(blocks).numpy()


def metrics(store, rows, selections):
    values = np.empty((len(rows), 2))
    for i, row in enumerate(rows):
        truth = store.truth(row)
        hits = np.isin(selections[i], truth)
        values[i] = (hits @ DISCOUNT / IDEAL[min(50, len(truth))], hits.sum() / len(truth))
    return summarize(values, store.masks["scenario"][rows])


def near_overlay(store, rows, panel, correction, weight, source, rules):
    ids, scores = panel[1], panel[3]
    exact, counts, spans = panel[6:]
    ret = ranked(ids, scores, weight, correction).copy()
    for i, row in enumerate(rows):
        rule = rules[SCENARIOS[store.masks["scenario"][row]]]
        if rule["blend_weight"] and source[2][i] >= rule["min_confidence"]:
            if weight:
                tracks, values = ids[i], exact[i] + weight * spans[i] * correction[i]
            else:
                tracks, values = ids[i, :counts[i]], exact[i, :counts[i]]
            ret[i] = rank_candidates(tracks, values, source[0][i], source[1][i], [rule["blend_weight"]])[0]
    return ret


def run(args):
    start = monotonic()
    torch.set_num_threads(args.threads)
    torch.manual_seed(2599)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    args.output.mkdir(parents=True, exist_ok=False)
    store = InterestStore(args.root)
    model = xgb.Booster(model_file=str(args.root / SOURCE / "model.ubj"), params={"device": "cpu", "nthread": args.threads})
    fit = np.sort(np.random.default_rng(2599).choice(FIT, args.fit, replace=False))
    fit_panel = slate(store, model, fit, args.width)
    sample = fit_panel[0][::max(len(fit) // 500, 1), ::8].reshape(-1, 55).astype(np.float32)
    sample[~np.isfinite(sample)] = np.nan
    center = np.nanmedian(sample, axis=0)
    scale = np.nanmedian(np.abs(sample - center), axis=0) * 1.4826
    scale = np.nan_to_num(np.where(scale > 1e-5, scale, np.nanstd(sample, axis=0)), nan=1.).clip(1e-3)
    if args.cross:
        items = torch.as_tensor(np.load(args.root / "nn/out_v2/item_emb.npy", mmap_mode="c"), device=device)
        audio = torch.as_tensor(np.load(args.root / "proc/audio_pca128.npy", mmap_mode="c"), device=device)
        ranker = CandidateContextRanker(np.nan_to_num(center), scale, items, audio).to(device)
    else:
        ranker = Top50Ranker(np.nan_to_num(center), scale, width=96).to(device)
    train = device_panel(fit_panel, device, store.masks, fit)
    del fit_panel
    development = slate(store, model, DEV, args.width)
    dev = device_panel(development, device, store.masks, DEV)
    source_path = args.root / NEIGHBOR
    with np.load(source_path / "near_duplicate_expanded_shortlists.npz", allow_pickle=False) as near:
        nearby_rows = near["rows"]
        expected = np.r_[np.arange(70_000, 80_000), VAL]
        if not np.array_equal(nearby_rows, expected):
            raise ValueError("The frozen playlist match cache is misaligned.")
        idx = np.r_[np.arange(5000, 10000), np.arange(10000, 20000)]
        arrays = [near[key][idx] for key in ("ids", "scores", "confidence")]
    dev_sparse = [value[:len(DEV)] for value in arrays]
    val_sparse = [value[len(DEV):] for value in arrays]
    rules = json.loads((source_path / "near_duplicate_expanded_results.json").read_text())["policy"]
    control = metrics(store, DEV, near_overlay(store, DEV, development, None, 0., dev_sparse, rules))
    report_dev = {"control": control}
    best = control["overall"]["score"], 0, 0.0
    selected = {name: v.detach().cpu().clone() for name, v in ranker.state_dict().items()}
    optimizer = torch.optim.AdamW(ranker.parameters(), lr=.00055, weight_decay=.035)
    ideal = torch.as_tensor(IDEAL, device=device, dtype=torch.float32)
    weights = torch.as_tensor(WEIGHTS / (np.bincount(store.masks["scenario"][fit], minlength=6) / len(fit)), device=device, dtype=torch.float32)
    print(f"Cached joint slates for {len(fit):,} fit and {len(DEV):,} dev masks in {monotonic()-start:.1f}s", flush=True)
    for epoch in range(1, args.epochs + 1):
        ranker.train()
        for rows in torch.randperm(len(fit), device=device).split(args.batch):
            items, valid, truth, prior, scenario, count, candidate_ids, visible = (v[rows] for v in train)
            optimizer.zero_grad(set_to_none=True)
            residual = correction(ranker, items, scenario, candidate_ids, visible, args.cross)
            loss = top50_loss(prior + residual, truth, valid, count, scenario, ideal, weights)
            loss += .05 * (residual.square() * valid).sum() / valid.sum().clamp_min(1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ranker.parameters(), 2)
            optimizer.step()
        updated = predict(ranker, dev, args.batch, args.cross)
        for weight in STRENGTHS:
            stats = metrics(store, DEV, near_overlay(store, DEV, development, updated, weight, dev_sparse, rules))
            report_dev[f"{epoch}_{weight}"] = stats
            if stats["overall"]["score"] > best[0]:
                best = stats["overall"]["score"], epoch, weight
                selected = {name: v.detach().cpu().clone() for name, v in ranker.state_dict().items()}
        print(f"epoch {epoch} | dev selected {best} | {monotonic()-start:.1f}s", flush=True)
    ranker.load_state_dict(selected)
    weight = best[2]
    torch.save({"state": selected, "weight": weight, "head": args.width, "cross_attention": args.cross}, args.output / "ranker.pt")
    validation = slate(store, model, VAL, args.width, original=True)
    delta = predict(ranker, device_panel(validation, device, store.masks, VAL), args.batch, args.cross)
    before = near_overlay(store, VAL, validation, None, 0., val_sparse, rules)
    after = near_overlay(store, VAL, validation, delta, weight, val_sparse, rules)
    base, finale = metrics(store, VAL, before), metrics(store, VAL, after)
    if abs(base["overall"]["score"] - ANCHOR_SCORE) > 1e-10:
        raise ValueError(f"Baseline after shortlist normalization drifted to {base['overall']['score']:.10f}.")
    data = {"fit_playlists": len(fit), "cross_attention": args.cross, "development_rows": [75000, 80000], "best_epoch": best[1], "weight": weight,
            "development": report_dev, "validation": {"rebuilt_reference": base, "top50_with_near": finale},
            "seconds": monotonic() - start}
    (args.output / "metrics.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps({key: val["overall"] for key, val in data["validation"].items()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit", type=int, default=25000)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--cross", action="store_true", help="Attend directly to ordered seed tracks using collaborative and audio embeddings")
    args = parser.parse_args()
    if not 160 <= args.width <= 300 or not 1 <= args.fit <= len(FIT) or min(args.batch, args.threads, args.epochs) < 1:
        parser.error("Use a valid slate width, training count and positive batch and epoch values.")
    run(args)


if __name__ == "__main__":
    main()
