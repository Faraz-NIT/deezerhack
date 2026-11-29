"""Train low-rank explicit feature crosses against capacity and interaction controls."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from arch_numemb_ranker import arguments, evaluate_models, train


ARMS = ("cross_two", "cross_three", "additive_two", "scalar_matched")
MEAN = ("cross_two", "cross_three", "scalar_matched")
WIDTH = 96
RANK = 24
PAPER = "https://arxiv.org/abs/2008.13535"


class CrossRanker(nn.Module):
    def __init__(self, quantiles, arm):
        super().__init__()
        q = torch.as_tensor(quantiles)
        self.register_buffer("median", (q[:, 3] + q[:, 4]) * 0.5)
        scale = q[:, 5] - q[:, 2]
        scale = torch.where(scale > 1e-4, scale, (q[:, 7] - q[:, 0]) * 0.25)
        self.register_buffer(
            "scale", torch.where(scale > 1e-4, scale, torch.ones_like(scale))
        )
        self.arm = arm
        inputs = len(q) * 2
        levels = {
            "cross_two": 2,
            "cross_three": 3,
            "additive_two": 2,
            "scalar_matched": 0,
        }[arm]
        self.low = nn.ModuleList(
            nn.Linear(inputs, RANK, bias=False) for _ in range(levels)
        )
        self.high = nn.ModuleList(nn.Linear(RANK, inputs) for _ in range(levels))
        hidden = WIDTH
        if not levels:
            # Match the two-layer DCN within one hidden unit using the exact parameter counts.
            dcn_parameters = (
                2 * (2 * inputs * RANK + inputs)
                + inputs * WIDTH
                + WIDTH * WIDTH
                + 3 * WIDTH
                + inputs
                + 1
            )
            hidden = round(
                (
                    -(inputs + 3)
                    + math.sqrt((inputs + 3) ** 2 + 4 * (dcn_parameters - 1))
                )
                / 2
            )
        self.first = nn.Linear(inputs, hidden)
        self.middle = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden + inputs if levels else hidden, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, numeric):
        valid = numeric.isfinite()
        z = (
            (torch.where(valid, numeric.float(), self.median) - self.median)
            / self.scale
        ).clamp(-3.5, 3.5)
        x0 = torch.cat((z, (~valid).float()), dim=-1)
        deep = F.dropout(F.silu(self.first(x0)), 0.08, self.training)
        deep = F.dropout(F.silu(self.middle(deep)), 0.08, self.training)
        if self.low:
            # Shape and trainable stage counts are identical for the additive and cross controls.
            crossed = x0
            for lo, hi in zip(self.low, self.high, strict=True):
                branch = hi(lo(crossed))
                if self.arm != "additive_two":
                    branch = x0 * branch
                crossed = crossed + branch
            deep = torch.cat((deep, crossed), dim=-1)
        return self.head(deep).float()


if __name__ == "__main__":
    args = arguments()
    if args.mode == "train":
        train(args, ARMS, CrossRanker, PAPER)
    else:
        evaluate_models(
            args, ARMS, CrossRanker, MEAN, ("cross_two", "cross_three", "additive_two")
        )
