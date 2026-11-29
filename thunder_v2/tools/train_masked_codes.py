"""Predict missing semantic-code sets from the visible playlist and the frozen B+C query."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tail_ceiling import SCENARIOS, WEIGHTS, load


COARSE, FINE = 192, 32
CODES = COARSE * FINE
MISSING = CODES
FIT = np.r_[10_000:50_000, 80_000:110_000]
DEV = np.arange(66_000, 70_000)
VAL = np.arange(10_000)
TOP = 12


class MaskedCodes(nn.Module):
    def __init__(self, available_codes, dimension=128):
        super().__init__()
        self.register_buffer("available_codes", torch.from_numpy(available_codes))
        self.code = nn.Embedding(CODES + 1, dimension, padding_idx=MISSING)
        self.coarse = nn.Embedding(COARSE + 1, dimension, padding_idx=COARSE)
        self.position = nn.Embedding(25, dimension)
        self.scenario = nn.Embedding(6, dimension)
        self.query = nn.Linear(512, dimension)
        layer = nn.TransformerEncoderLayer(dimension, 4, 256, dropout=0.10, batch_first=True,
                                           activation="gelu", norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.output = nn.Sequential(nn.LayerNorm(dimension), nn.Linear(dimension, CODES))

    def forward(self, code, scenario, query):
        available = code != MISSING
        if self.training:
            hide = (torch.rand(code.shape, device=code.device) < 0.10) & available
            code = code.masked_fill(hide, MISSING)
            available &= ~hide
        context = self.query(F.normalize(query.float(), dim=1) * (512 ** .5)) + self.scenario(scenario)
        position = self.position(torch.arange(code.shape[1], device=code.device))[None] * (scenario != 5)[:, None, None]
        embed = self.code(code) + self.coarse(code // FINE) + position
        encoded = self.encoder(torch.cat((context[:, None], embed), dim=1),
                               src_key_padding_mask=F.pad(~available, (1, 0), value=False))
        return self.output(encoded[:, 0]).float().masked_fill(~self.available_codes[None], -1000.)


def prepare(rows, masks, codes, queries):
    input_codes = np.full((len(rows), 25), MISSING, dtype=np.int32)
    targets = []
    for i, row in enumerate(rows):
        observed = masks["seed_idx"][masks["seed_ptr"][row]:masks["seed_ptr"][row + 1]]
        hidden = masks["hid_idx"][masks["hid_ptr"][row]:masks["hid_ptr"][row + 1]]
        if len(observed) > input_codes.shape[1] or not len(hidden):
            raise ValueError(f"Invalid mask on playlist row {row}.")
        visible_codes = codes[observed]
        input_codes[i, :len(observed)] = np.where(visible_codes >= 0, visible_codes, MISSING)
        absent = codes[np.unique(hidden)]
        targets.append(np.unique(absent[absent >= 0], return_counts=True))
    width = max(max(len(x) for x, _ in targets), 1)
    positive = np.full((len(rows), width), 0, dtype=np.int32)
    counts = np.zeros((len(rows), width), dtype=np.float32)
    for i, (ids, number) in enumerate(targets):
        positive[i, :len(ids)] = ids
        counts[i, :len(ids)] = number
    return input_codes, masks["scenario"][rows].astype(np.int64), queries[rows].astype(np.float32), positive, counts


@torch.no_grad()
def predict(model, tensors, batch):
    model.eval()
    output_codes, output_scores = [], []
    for first in range(0, len(tensors[0]), batch):
        sl = slice(first, first + batch)
        v, k = model(tensors[0][sl], tensors[1][sl], tensors[2][sl]).topk(TOP, dim=1)
        output_codes.append(k.cpu().numpy())
        output_scores.append(v.cpu().numpy())
    return np.concatenate(output_codes).astype(np.int32), np.concatenate(output_scores)


def code_recall(chosen, targets, counts, scenario):
    hits = (targets[:, :, None] == chosen[:, None, :]).any(axis=2) * counts
    values = hits.sum(axis=1) / counts.sum(axis=1).clip(min=1)
    per = np.array([values[scenario == s].mean() for s in range(len(SCENARIOS))])
    return dict(zip((*SCENARIOS, "overall"), (*per.tolist(), float(WEIGHTS @ per)), strict=True))


def run(args):
    started = monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(261026)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    with load(args.root, "proc/holdout.npz") as archive:
        masks = {key: archive[key] for key in ("seed_ptr", "seed_idx", "hid_ptr", "hid_idx", "scenario")}
    codes = np.load(args.catalog, mmap_mode="r", allow_pickle=False)
    queries = load(args.root, "nn/out_v2/q_holdout.npy")
    if codes.ndim != 1 or codes.min() < -1 or codes.max() >= CODES or queries.shape != (110_000, 512):
        raise ValueError("The archived semantic ID and query artifacts are inconsistent.")
    active_codes = np.bincount(codes[codes >= 0], minlength=CODES) > 0
    if active_codes.sum() < TOP:
        raise ValueError("The catalog contains too few populated semantic codes.")
    fit = np.sort(np.random.default_rng(261026).choice(FIT, args.fit, replace=False))
    development = prepare(DEV, masks, codes, queries)
    training = [torch.as_tensor(x, device=device) for x in prepare(fit, masks, codes, queries)]
    dev_tensors = [torch.as_tensor(x, device=device) for x in development[:3]]
    model = MaskedCodes(active_codes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0010, weight_decay=.015)
    actual = np.bincount(masks["scenario"][fit], minlength=6) / len(fit)
    best, epoch_best, state, history = -1.0, 0, None, {}
    weights = torch.as_tensor(WEIGHTS / actual.clip(min=.002), dtype=torch.float32, device=device)
    print(f"Prepared {len(fit):,} fit and {len(DEV):,} development playlists and {active_codes.sum():,} populated codes "
          f"in {monotonic() - started:.1f}s", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        objective_sum = torch.zeros((), device=device)
        count = 0
        for rows in torch.randperm(len(fit), device=device).split(args.batch):
            visible, kind, query, targets, frequency = (value[rows] for value in training)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(visible, kind, query)
            probability = logits.log_softmax(dim=1).gather(1, targets.long())
            importance = frequency.sqrt()
            per_query = (probability * importance).sum(dim=1) / importance.sum(dim=1).clamp_min(1)
            loss = -(per_query * weights[kind]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            objective_sum += loss.detach()
            count += 1
        predicted, _ = predict(model, dev_tensors, args.batch)
        quality = code_recall(predicted, development[3], development[4], development[1])
        history[str(epoch)] = quality
        if quality["overall"] > best:
            best, epoch_best = quality["overall"], epoch
            state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        print(f"Epoch {epoch} | loss {float(objective_sum) / count:.5f} | dev code recall {quality['overall']:.8f} | {monotonic() - started:.1f}s", flush=True)
    model.load_state_dict(state)
    torch.save({"state": state, "epoch": epoch_best, "codes": CODES, "fit_rows": len(fit)}, args.output / "model.pt")
    dev_codes, dev_scores = predict(model, dev_tensors, args.batch)
    validation = prepare(VAL, masks, codes, queries)
    val_codes, val_scores = predict(model, [torch.as_tensor(x, device=device) for x in validation[:3]], args.batch)
    np.savez_compressed(args.output / "predicted_codes.npz", rows=np.r_[DEV, VAL],
                        codes=np.concatenate((dev_codes, val_codes)), scores=np.concatenate((dev_scores, val_scores)))
    report = {"fit_windows": [[10000, 50000], [80000, 110000]], "development_window": [66000, 70000],
              "validation_window": [0, 10000], "fit_playlists": len(fit), "selected_epoch": epoch_best,
              "populated_codes": int(active_codes.sum()),
              "development": history, "code_recall_validation": code_recall(val_codes, validation[3], validation[4], validation[1]),
              "seconds": monotonic() - started}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["code_recall_validation"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit", type=int, default=40_000)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if not (0 < args.fit <= len(FIT) and min(args.epochs, args.batch) > 0):
        parser.error("Invalid fit size, epoch count or batch size.")
    run(args)


if __name__ == "__main__":
    main()
