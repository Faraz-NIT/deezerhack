"""Fit paired and pointwise residuals on identical hard, within-playlist comparisons."""

from hashlib import sha256
import json
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from native_cutoff_prepare import BASE, EXTRA, ROOT, WORK


SEEDS = (70619, 159607)
START, STOP = 24, 100
FEATURES = 91
EPOCHS = 4
BATCH = 192
COUNTS = np.array([702, 682, 710, 722, 3500, 684], np.float64)
WEIGHTS = COUNTS / COUNTS.sum()
OUT = WORK / "results"


class CutoffRanker(nn.Module):
    def __init__(self, knots):
        super().__init__()
        k = torch.as_tensor(knots, dtype=torch.float32)
        self.register_buffer("center", (k[:, 3] + k[:, 4]) / 2)
        scale = torch.where(
            k[:, 5] - k[:, 2] > 1e-4, k[:, 5] - k[:, 2], 0.25 * (k[:, 7] - k[:, 0])
        )
        self.register_buffer("scale", torch.where(scale > 1e-4, scale, 1.0))
        self.body = nn.Sequential(
            nn.Linear(FEATURES * 2, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(96, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        )
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, x):
        x = x.float()
        missing = ~x.isfinite()
        z = ((torch.where(missing, self.center, x) - self.center) / self.scale).clamp(
            -4, 4
        )
        return self.body(torch.cat((z, missing.float()), dim=-1)).squeeze(-1).float()


def read_parts(name, band=None):
    arrays = [
        np.load(source / (name + ".npy"), mmap_mode="r") for source in (BASE, EXTRA)
    ]
    return np.concatenate([a if band is None else a[:, band] for a in arrays])


def training_data():
    rows = read_parts("rows")
    if len(np.unique(rows)) != 36000 or not np.all(
        ((rows >= 10000) & (rows < 50000)) | ((rows >= 80000) & (rows < 110000))
    ):
        raise ValueError("Unexpected OOF fitting rows")
    truth = read_parts("labels").astype(bool)
    with np.load(ROOT / "proc/holdout.npz") as z:
        hidden = np.diff(z["hid_ptr"])[rows]
        scenario = z["scenario"][rows]
    if np.any(hidden == 0):
        raise ValueError("Zero hidden count on a fitting row")
    disc = 1 / np.log2(np.arange(2, 52))
    ideal = np.r_[0.0, disc.cumsum()][hidden.clip(max=50)]
    ndcg = (truth[:, :50] @ disc) / ideal
    recall = truth[:, :50].sum(axis=1) / hidden
    n, r = WEIGHTS @ np.array(
        [[ndcg[scenario == j].mean(), recall[scenario == j].mean()] for j in range(6)]
    )
    # Derivatives of harmonic mean at the OOF training anchor, computed without evaluation labels.
    derivative_n = 2 * r * r / (n + r) ** 2
    derivative_r = 2 * n * n / (n + r) ** 2
    position = np.arange(START, STOP)
    inside = position < 50
    utility = (
        derivative_n * (inside / np.log2(position + 2))[None, :] / ideal[:, None]
        + derivative_r * inside[None, :] / hidden[:, None]
    )
    qweight = (WEIGHTS / np.bincount(scenario, minlength=6))[scenario] * len(rows)
    near = np.abs(position[:, None] - position[None, :]) <= 32
    target = truth[:, START:STOP]
    comparable = 0
    pairs = 0
    for lo in range(0, len(rows), 256):
        y = target[lo : lo + 256]
        support = (
            y[:, :, None]
            & ~y[:, None, :]
            & near
            & ((inside[:, None]) | (inside[None, :]))
        )
        degree = support.sum(axis=(1, 2))
        comparable += np.count_nonzero(degree)
        pairs += int(degree.sum())
    numeric = read_parts("numeric", slice(START, STOP))
    if numeric.shape != (len(rows), STOP - START, FEATURES):
        raise ValueError("Unexpected training feature schema")
    save = dict(
        groups=len(rows),
        windows=[[10000, 50000], [80000, 110000]],
        rows_sha256=sha256(rows.astype("<i8").tobytes()).hexdigest(),
        comparable_groups=int(comparable),
        pairs_per_epoch=pairs,
        band_one_based=[25, 100],
        radius=32,
        train_anchor_ndcg=n,
        train_anchor_recall=r,
        ndcg_derivative=derivative_n,
        recall_derivative=derivative_r,
    )
    return tuple(
        torch.as_tensor(d, device="cuda")
        for d in (
            numeric,
            target,
            utility.astype(np.float32),
            qweight.astype(np.float32),
            near,
        )
    ), save


def loss(model, data, rows, arm, prior):
    numeric, target, utility, qweight, neighborhood = data
    y = target[rows]
    local = utility[rows]
    gap = (local[:, :, None] - local[:, None, :]).abs()
    weight = gap * neighborhood * y[:, :, None] * (~y[:, None, :])
    normal = (weight > 0).sum(dim=(1, 2)).clamp_min(1)
    # Dividing by a pair count preserves the per-query recall/ideal-DCG weights.
    weight = weight / normal[:, None, None] * qweight[rows, None, None]
    margin = prior + model(numeric[rows])
    if arm == "point":
        pos = F.softplus(-margin) * weight.sum(dim=2)
        neg = F.softplus(margin) * weight.sum(dim=1)
        risk = (pos + neg).sum() * 0.5
    else:
        risk = (F.softplus(margin[:, None, :] - margin[:, :, None]) * weight).sum()
    return risk / weight.sum().clamp_min(1e-8)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.10)
    data, report = training_data()
    quantiles = np.load(BASE / "quantiles.npy")
    prior = -(torch.arange(START, STOP, device="cuda") - 49) / 16
    report.update(
        arms={},
        seeds=SEEDS,
        epochs=EPOCHS,
        batch=BATCH,
        features=FEATURES,
        learning_rate=0.00065,
        weight_decay=0.03,
        site="https://research.google/pubs/the-lambdaloss-framework-for-ranking-metric-optimization/",
    )
    for seed in SEEDS:
        for arm in ("point", "paired"):
            torch.manual_seed(seed)
            model = CutoffRanker(quantiles).cuda()
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=0.00065, weight_decay=0.03
            )
            history = []
            start = monotonic()
            for epoch in range(EPOCHS):
                order = torch.randperm(
                    len(data[0]),
                    generator=torch.Generator(device="cuda").manual_seed(seed + epoch),
                    device="cuda",
                )
                running = []
                for group in order.split(BATCH):
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        objective = loss(model, data, group, arm, prior)
                    objective.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    running.append(objective.detach())
                history.append(float(torch.stack(running).mean()))
                print(arm, seed, epoch + 1, history[-1], flush=True)
            if not np.isfinite(history).all():
                raise ValueError("Nonfinite matched loss")
            key = f"{arm}_{seed}"
            path = OUT / (key + ".pt")
            torch.save(
                {
                    "state": {
                        k: v.detach().cpu() for k, v in model.state_dict().items()
                    },
                    "quantiles": torch.tensor(quantiles),
                    "seed": seed,
                    "loss": arm,
                },
                path,
            )
            report["arms"][key] = dict(
                sha256=sha256(path.read_bytes()).hexdigest(),
                history=history,
                parameters=sum(v.numel() for v in model.parameters()),
                seconds=monotonic() - start,
            )
            (OUT / "training.json").write_text(json.dumps(report, indent=2))
    report["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
    (OUT / "training.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
