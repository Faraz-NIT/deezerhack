"""Train a query-conditioned top-50 correction from out-of-fold candidate scores."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from thunder_residual import IDEAL, WEIGHTS, rank_metrics


BLOCKS = ("X", "cooc", "nn", "ver", "seqsc", "xenc", "xenc2", "nn2", "nn2s", "dnn", "dhy", "prf2", "sco", "sknn", "xenc3")
FIT = np.r_[10_000:50_000, 70_000:110_000]
DEV = np.arange(60_000, 70_000)
VALIDATION = np.arange(10_000)
BLENDS = (0, 0.25, 0.50, 0.75, 1.0)


class Panel:
    def __init__(self, root):
        directory = root / "feat"
        self.ids = np.load(directory / "v3_holdout_cand.npy", mmap_mode="r", allow_pickle=False)
        self.labels = np.load(directory / "v3_holdout_y.npy", mmap_mode="r", allow_pickle=False)
        if self.ids.shape != (110_000, 600) or self.labels.shape != self.ids.shape:
            raise ValueError("Expected the original 110,000 v3 slates with matching labels.")
        self.tables, self.names = [], []
        for key in BLOCKS:
            source = root / "xenc" if key == "xenc3" else directory
            schema = source / ("v3_features.json" if key == "X" else f"v3_{key}_features.json")
            names = json.loads(schema.read_text(encoding="utf-8"))
            table = np.load(source / f"v3_holdout_{key}.npy", mmap_mode="r", allow_pickle=False)
            if table.shape != (*self.ids.shape, len(names)):
                raise ValueError(f"Misaligned {key} block: {table.shape}.")
            self.tables.append(table)
            self.names.extend(names)
        with np.load(root / "proc/holdout.npz", allow_pickle=False) as source:
            self.hidden = {name: source[name] for name in ("hid_ptr", "hid_idx", "scenario")}

    def read(self, rows, head):
        result = np.empty((len(rows), head, len(self.names)), dtype=np.float16)
        order = np.empty((len(rows), head), dtype=np.int64)
        anchors = np.empty((len(rows), head), dtype=np.float32)
        for start in range(0, len(rows), 256):
            end = min(start + 256, len(rows))
            q = rows[start:end]
            score = self.tables[-1][q, :, 1].astype(np.float32)
            score = np.where(np.isfinite(score), score, -1000)
            shortlist = np.argsort(-score, axis=1, kind="stable")[:, :head]
            order[start:end] = shortlist
            anchors[start:end] = np.take_along_axis(score, shortlist, axis=1)
            offset = 0
            for table in self.tables:
                width = table.shape[2]
                result[start:end, :, offset:offset + width] = table[q[:, None], shortlist]
                offset += width
        ids = self.ids[rows[:, None], order]
        labels = self.labels[rows[:, None], order]
        scenario = self.hidden["scenario"][rows]
        lengths = np.diff(self.hidden["hid_ptr"])[rows]
        if np.any(lengths < 1) or np.any((ids < 0) & (labels != 0)):
            raise ValueError("Invalid query mask or candidate labels.")
        return result, ids, labels, anchors, scenario, lengths


class Top50Ranker(nn.Module):
    def __init__(self, center, scale, width=96):
        super().__init__()
        self.register_buffer("center", torch.from_numpy(center))
        self.register_buffer("scale", torch.from_numpy(scale))
        self.encode = nn.Sequential(nn.Linear(len(center) + 6, width), nn.LayerNorm(width), nn.SiLU(), nn.Dropout(0.1))
        self.refine = nn.Sequential(nn.Linear(width * 2, width), nn.SiLU(), nn.Dropout(0.1), nn.Linear(width, 1))
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, values, scenario):
        values = values.float()
        values = torch.where(values.isfinite(), (values - self.center) / self.scale, 0).clamp(-12, 12)
        scope = F.one_hot(scenario, 6).unsqueeze(1).expand(-1, values.shape[1], -1)
        state = self.encode(torch.cat((values, scope), dim=-1))
        context = state[:, :50].mean(dim=1, keepdim=True).expand_as(state)
        return 1.5 * torch.tanh(self.refine(torch.cat((state, context), dim=-1)).squeeze(-1).float())


def top50_loss(scores, positives, valid, lengths, scenario, ideal, weights):
    difference = (scores[:, None, :] - scores[:, :, None]) / 0.13
    soft_rank = 0.5 + (difference.sigmoid() * valid[:, None, :]).sum(dim=2)
    admitted = ((50.5 - soft_rank) / 3).sigmoid()
    hits = admitted * positives
    ndcg = (hits / torch.log2(1 + soft_rank)).sum(dim=1) / ideal[lengths.clamp(max=50)]
    recall = hits.sum(dim=1) / lengths
    bce = F.binary_cross_entropy_with_logits(2 * scores - 3.5, positives, reduction="none")
    bce = (bce * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
    return ((-0.45 * ndcg - 0.55 * recall + 0.04 * bce) * weights[scenario]).mean()


def to_device(panel, device):
    values, ids, labels, anchor, scenario, lengths = panel
    return (torch.as_tensor(values, device=device), torch.as_tensor(ids >= 0, device=device),
            torch.as_tensor(labels, dtype=torch.float32, device=device), torch.as_tensor(anchor, device=device),
            torch.as_tensor(scenario, dtype=torch.int64, device=device), torch.as_tensor(lengths, dtype=torch.int64, device=device))


@torch.no_grad()
def predict(model, batch, step):
    model.eval()
    values, _, _, _, scenarios, _ = batch
    return torch.cat([model(values[i:i + step], scenarios[i:i + step]).cpu()
                      for i in range(0, len(values), step)]).numpy()


def run(args, loss_fn=top50_loss):
    torch.set_num_threads(args.threads)
    torch.manual_seed(260)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    started = monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    panel = Panel(args.root)
    rows = np.random.default_rng(260).choice(FIT, args.fit, replace=False)
    rows.sort()
    train_data = panel.read(rows, args.head)
    data = to_device(train_data, device)
    sample = train_data[0][::max(1, len(rows) // 500), ::8].reshape(-1, len(panel.names)).astype(np.float32)
    sample[~np.isfinite(sample)] = np.nan
    center = np.nanmedian(sample, axis=0)
    scale = np.nanmedian(np.abs(sample - center), axis=0) * 1.4826
    backup = np.nanstd(sample, axis=0)
    center = np.nan_to_num(center)
    scale = np.maximum(np.nan_to_num(np.where(scale > 1e-5, scale, backup), nan=1.0), 1e-3)
    del train_data, sample
    dev_data = panel.read(DEV, args.head)
    dev = to_device(dev_data, device)
    ideal = torch.as_tensor(IDEAL, dtype=torch.float32, device=device)
    profile = np.bincount(panel.hidden["scenario"][rows], minlength=6) / len(rows)
    weights = torch.as_tensor(WEIGHTS / np.maximum(profile, 0.002), dtype=torch.float32, device=device)
    model = Top50Ranker(center, scale).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
    valid_base = rank_metrics(dev_data[1], dev_data[3], panel.hidden, DEV)
    history = {"anchor": valid_base}
    best = valid_base["overall"]["score"], 0, 0.0
    best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    print(f"Cached {len(rows):,} fit and {len(DEV):,} development rows in {monotonic() - started:.1f}s | anchor {best[0]:.8f}", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        for group in torch.randperm(len(rows), device=device).split(args.batch):
            features, valid, truth, anchor, scenario, counts = (part[group] for part in data)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                delta = model(features, scenario)
            loss = loss_fn(anchor + delta, truth, valid, counts, scenario, ideal, weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
            optimizer.step()
            total += loss.detach()
        scores = predict(model, dev, args.batch)
        for weight in BLENDS[1:]:
            metrics = rank_metrics(dev_data[1], dev_data[3] + weight * scores, panel.hidden, DEV)
            history[f"{epoch}_{weight:.2f}"] = metrics
            score = metrics["overall"]["score"]
            if score > best[0]:
                best = score, epoch, weight
                best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        print(f"epoch {epoch} | loss {float(total) / int(np.ceil(len(rows) / args.batch)):.5f} | best {best} | {monotonic() - started:.0f}s", flush=True)
    del data, dev, dev_data
    model.load_state_dict(best_state)
    torch.save({"state": best_state, "weight": best[2], "head": args.head, "features": panel.names,
                "fit_windows": [[10000, 50000], [70000, 110000]], "development_window": [60000, 70000]},
               args.output / "top50.pt")
    holdout = panel.read(VALIDATION, args.head)
    corrected = holdout[3] + best[2] * predict(model, to_device(holdout, device), args.batch)
    reference = rank_metrics(holdout[1], holdout[3], panel.hidden, VALIDATION)
    final = rank_metrics(holdout[1], corrected, panel.hidden, VALIDATION)
    np.savez_compressed(args.output / "validation.npz", ids=holdout[1], scores=corrected)
    result = {"selected_epoch": best[1], "weight": best[2], "fit_playlists": len(rows), "development": history,
              "validation": {"anchor": reference, "selected": final}, "seconds": monotonic() - started}
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value["overall"] for key, value in result["validation"].items()}), flush=True)
    return result


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit", type=int, default=len(FIT))
    parser.add_argument("--head", type=int, default=192)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    return parser


def main():
    parser = argument_parser()
    args = parser.parse_args()
    if not (0 < args.fit <= len(FIT) and 50 <= args.head <= 600 and min(args.batch, args.epochs, args.threads) > 0):
        parser.error("Invalid fit size, slate size, batch or epoch count.")
    run(args)


if __name__ == "__main__":
    main()
