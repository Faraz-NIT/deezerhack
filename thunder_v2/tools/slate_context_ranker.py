"""Compare a candidate-set attention residual with a pointwise residual on frozen heads."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from export_interest_union import load_near
from tail_ceiling import DISCOUNT, IDEAL, summarize


WIDTH = 112
STRENGTHS = (0., .025, .05, .10, .20, .35)


def load_panel(directory, name):
    with np.load(directory / f"{name}.npz", allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def truths(panel, i):
    lo, hi = panel["hid_ptr"][i:i + 2]
    return np.unique(panel["hid_idx"][lo:hi])


def features(panel, tables, device):
    ids = panel["ids"][:, :WIDTH]
    active = ids >= 0
    scores = panel["scores"][:, :WIDTH]
    scale = np.maximum(scores[:, :1] - scores[:, 49:50], 1e-5)
    anchor = np.clip(np.where(active, (scores - scores[:, 49:50]) / scale, -20), -20., 10.)
    physical = np.maximum(ids, 0)
    # Keep just the indexed tracks on the device. Catalog-sized tensors stay memory-mapped.
    unique, inverse = np.unique(physical.ravel(), return_inverse=True)
    embeddings = []
    for table in tables:
        vectors = torch.from_numpy(table[unique].astype(np.float32)).to(device)
        embeddings.append(F.normalize(vectors, dim=-1).to(torch.float16))
    vectors = torch.cat(embeddings, dim=-1)
    labels = np.zeros(ids.shape, dtype=np.float32)
    if "hid_ptr" in panel:
        for i in range(len(ids)):
            labels[i] = np.isin(ids[i], truths(panel, i)) & active[i]
    return SimpleNamespace(vectors=vectors, ix=torch.as_tensor(inverse.reshape(ids.shape), device=device),
                           scores=torch.as_tensor(anchor.astype(np.float32), device=device),
                           scenario=torch.as_tensor(panel["scenario"].astype(np.int64), device=device),
                           active=torch.as_tensor(active, device=device), target=torch.as_tensor(labels, device=device))


class ContextRanker(nn.Module):
    def __init__(self, dim, contextual):
        super().__init__()
        self.contextual = contextual
        self.item = nn.Linear(dim, 64)
        self.input = nn.Linear(64 + 8, 64)
        self.norm = nn.LayerNorm(64)
        if contextual:
            self.interaction = nn.MultiheadAttention(64, 4, dropout=.08, batch_first=True)
        else:
            self.interaction = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Dropout(.08), nn.Linear(128, 64))
        self.head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 48), nn.GELU(), nn.Dropout(.1), nn.Linear(48, 1))

    def forward(self, data, rows):
        scores = data.scores[rows]
        active = data.active[rows]
        scenario = F.one_hot(data.scenario[rows], 6).float()[:, None].expand(-1, scores.shape[1], -1)
        rank = torch.linspace(0, 1, scores.shape[1], device=scores.device)[None, :].expand_as(scores)
        projected = self.item(data.vectors[data.ix[rows]].float())
        x = self.norm(self.input(torch.cat((projected, scores[:, :, None], rank[:, :, None], scenario), dim=-1)))
        if self.contextual:
            context = self.interaction(x, x, x, key_padding_mask=~active, need_weights=False)[0]
        else:
            context = self.interaction(x)
        return self.head(x + context).squeeze(-1).masked_fill(~active, 0.)


def train(data, contextual, epochs, seed):
    torch.manual_seed(seed)
    model = ContextRanker(data.vectors.shape[1], contextual).to(data.scores.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0007, weight_decay=.013)
    rows = torch.nonzero(data.target.sum(1) > 0).flatten()
    for epoch in range(epochs):
        model.train()
        total = 0.
        for batch in rows[torch.randperm(len(rows), device=rows.device)].split(72):
            relevant = data.target[batch]
            logits = (1.6 * data.scores[batch] + model(data, batch)).masked_fill(~data.active[batch], -1e4)
            loss = -(relevant * logits.log_softmax(1)).sum(1).div(relevant.sum(1)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total += loss.item() * len(batch)
        print(f"epoch {epoch + 1} contextual={contextual} fit loss {total / len(rows):.4f}", flush=True)
    return model


@torch.inference_mode()
def predict(model, data):
    model.eval()
    rows = torch.arange(len(data.scores), device=data.scores.device)
    return torch.cat([model(data, batch) for batch in rows.split(96)]).cpu().numpy()


def rank(panel, raw, weight, near, *, save_heads=False):
    if weight == 0.:
        return panel["final_ids"]
    ranked = np.empty_like(panel["final_ids"])
    for i, length in enumerate(panel["lengths"]):
        tracks = panel["ids"][i, :length]
        values = panel["scores"][i, :length].copy()
        n = min(len(tracks), raw.shape[1])
        span = max(values[0] - values[49], 1e-5)
        values[:n] += weight * span * (raw[i, :n] - np.median(raw[i, :50]))
        order = np.argsort(-values, kind="stable")
        ids, values = tracks[order], values[order]
        if save_heads:
            panel["ids"][i, :length] = ids
            panel["scores"][i, :length] = values
        if panel["near_weights"][i]:
            valid = panel["near_ids"][i] >= 0
            ids = near.rank_candidates(ids, values, panel["near_ids"][i, valid],
                                       panel["near_scores"][i, valid], [panel["near_weights"][i]])[0]
        ranked[i] = ids[:50]
    return ranked


def trained(path, device):
    weights = torch.load(path, map_location=device, weights_only=True)
    model = ContextRanker(weights["dim"], weights["contextual"]).to(device)
    model.load_state_dict(weights["state"])
    return weights["weight"], model


def metrics(panel, pred, rows):
    values = []
    for i in rows:
        truth = truths(panel, i)
        hits = np.isin(pred[i], truth)
        values.append((hits @ DISCOUNT / IDEAL[min(50, len(truth))], hits.sum() / len(truth)))
    return summarize(np.asarray(values), panel["scenario"][rows])


def csv(root, destination, panel, ranks):
    import pyarrow.parquet as pq
    from scenario_union import write_submission
    proc = root / "proc"
    ids = pq.read_table(proc / "test_meta.parquet", columns=["playlist_id"])["playlist_id"].to_pylist()
    if len(ids) != len(ranks) or not np.array_equal(panel["rows"], np.arange(len(ids))):
        raise ValueError("Test rows are out of order")
    return write_submission(root, destination, SimpleNamespace(masks=panel), pq.ParquetFile(proc / "track_ids.parquet"), ids, ranks)


def run(args):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True, exist_ok=True)
    near = load_near(args.root)
    tables = [np.load(args.root / path, mmap_mode="r", allow_pickle=False)
              for path in ("nn/out_v2/item_emb.npy", "proc/audio_pca128.npy")]
    train_panel = load_panel(args.panels, "development_70000_80000")
    tune_panel = load_panel(args.panels, "development_60000_65000")
    if not np.array_equal(train_panel["rows"], np.arange(70_000, 80_000)) or not np.array_equal(tune_panel["rows"], np.arange(60_000, 65_000)):
        raise ValueError("Expected disjoint archived training and development windows")
    fit = features(train_panel, tables, args.device)
    tune = features(tune_panel, tables, args.device)
    tune_rows = np.arange(2500)
    confirm_rows = tune_rows + 2500
    arms = {}
    for name, contextual in (("pointwise", False), ("setrank", True)):
        model = train(fit, contextual, args.epochs, 62219)
        raw = predict(model, tune)
        selection, confirmation = [], []
        for weight in STRENGTHS:
            predictions = rank(tune_panel, raw, weight, near)
            selection.append(metrics(tune_panel, predictions, tune_rows)["overall"])
            confirmation.append(metrics(tune_panel, predictions, confirm_rows)["overall"])
        chosen = max(range(len(STRENGTHS)), key=lambda k: (selection[k]["score"], -k))
        if confirmation[chosen]["score"] <= confirmation[0]["score"]:
            chosen = 0
        torch.save({"state": model.state_dict(), "contextual": contextual, "weight": STRENGTHS[chosen],
                    "dim": fit.vectors.shape[1], "width": WIDTH}, args.out / f"{name}.pt")
        arms[name] = {"selection": selection, "confirmation": confirmation, "index": chosen,
                      "weight": STRENGTHS[chosen]}
    del fit, tune
    # Commit the arm before reading fixed validation labels.
    selected = max(arms, key=lambda name: (arms[name]["selection"][arms[name]["index"]]["score"],
                                            name == "pointwise"))
    fixed = load_panel(args.panels, "validation")
    valid = features(fixed, tables, args.device)
    rows = np.arange(len(fixed["rows"]))
    if not np.array_equal(rows, fixed["rows"]):
        raise ValueError("Validation rows mismatch")
    baseline = metrics(fixed, fixed["final_ids"], rows)
    if abs(baseline["overall"]["score"] - args.parent_score) > 1e-10:
        raise ValueError(f"Baseline mismatch {baseline['overall']}")
    for name, arm in arms.items():
        _, model = trained(args.out / f"{name}.pt", args.device)
        correction = predict(model, valid)
        pred = rank(fixed, correction, arm["weight"], near)
        arm["validation"] = metrics(fixed, pred, rows)
        if name == selected:
            np.savez_compressed(args.out / "validation_delta.npz", rows=rows, ids=fixed["ids"][:, :WIDTH],
                                delta=correction, strength=arm["weight"], top50=pred)
    report = {"sources": ["https://arxiv.org/abs/1912.05891", "https://proceedings.mlr.press/v97/lee19d.html"],
              "strengths": STRENGTHS, "fit_rows": [70000, 80000], "select_rows": [60000, 62500],
              "confirm_rows": [62500, 65000], "baseline": baseline, "arms": arms, "selected": selected}
    report["promoted"] = arms[selected]["validation"]["overall"]["score"] > args.parent_score
    if (args.panels / "reserve_65000_70000.npz").is_file():
        reserve = load_panel(args.panels, "reserve_65000_70000")
        strength, model = trained(args.out / f"{selected}.pt", args.device)
        result = rank(reserve, predict(model, features(reserve, tables, args.device)), strength, near)
        scope = np.arange(len(result))
        report["post_selection_reserve"] = {"parent": metrics(reserve, reserve["final_ids"], scope)["overall"],
                                             "challenger": metrics(reserve, result, scope)["overall"]}
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({name: arm["validation"]["overall"] for name, arm in arms.items()}), flush=True)
    if report["promoted"] and (args.panels / "test.npz").exists():
        test = load_panel(args.panels, "test")
        strength, model = trained(args.out / f"{selected}.pt", args.device)
        delta = predict(model, features(test, tables, args.device))
        pred = rank(test, delta, strength, near)
        report["submission_sha256"] = csv(args.root, args.out / "submission.csv", test, pred)
        (args.out / "metrics.json").write_text(json.dumps(report, indent=2))


def apply(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    panel = load_panel(args.panels, args.apply_panel)
    strength, model = trained(args.checkpoint, args.device)
    tables = [np.load(args.root / path, mmap_mode="r", allow_pickle=False)
              for path in ("nn/out_v2/item_emb.npy", "proc/audio_pca128.npy")]
    correction = predict(model, features(panel, tables, args.device))
    panel["final_ids"] = rank(panel, correction, strength, load_near(args.root), save_heads=True)
    if "submission_sha256" in panel:
        del panel["submission_sha256"]
    np.savez_compressed(args.out, **panel)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--panels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--parent-score", type=float)
    parser.add_argument("--apply-panel", help="Replay frozen weights and write an updated ranking panel.")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.apply_panel and args.checkpoint:
        apply(args)
    elif args.parent_score is not None and not (args.checkpoint or args.apply_panel):
        run(args)
    else:
        parser.error("Supply training parent score or both replay arguments")
