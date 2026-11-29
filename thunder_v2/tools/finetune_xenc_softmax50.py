"""Warm-start one archived xenc3 fold and fine-tune its head with SoftmaxLoss@50."""

import argparse
import json
from pathlib import Path
import sys
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from train_softmax50_ranker import slate_loss
from thunder_residual import rank_metrics


FOLD = 2
FIT = np.r_[10_000:50_000, 70_000:110_000]
DEV = np.arange(60_000, 65_000)
VALID = np.arange(10_000)
BLENDS = (0.25, 0.5, 1.0)


def predict_fold(model, data, rows, xenc):
    return xenc.predict(model, data, rows, bs=48)


def evaluate_scores(data, hidden, scores, rows):
    return rank_metrics(np.asarray(data.cand[rows]), scores, hidden, rows)


def run(args):
    started = monotonic()
    sys.path.insert(0, str(args.root / "xenc"))
    import xenc

    torch.set_num_threads(args.threads)
    torch.manual_seed(2619)
    torch.set_float32_matmul_precision("high")
    assert xenc.HOME == str(args.root) + "/", "The archived xenc module uses ~/dz."
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    folder = args.root / "xenc"
    warm_path = folder / f"v3_x3a_f{FOLD}of5_s0.pt"
    warm = torch.load(warm_path, map_location="cpu", weights_only=False)
    config = SimpleNamespace(**warm["args"])
    tables = xenc.load_tables(config)
    data = xenc.QSet(config, "holdout")
    assert tuple(data.fn) == tuple(warm["features"]), "Checkpoint feature columns changed."
    model = xenc.XEnc(warm["cfg"], tables, data.F, data.S, warm["norm"]).to("cuda")
    model.load_state_dict(warm["state"])
    model.requires_grad_(False)
    model.head.requires_grad_(True)
    with np.load(args.root / "proc/holdout.npz", allow_pickle=False) as archive:
        hidden = {key: archive[key] for key in ("hid_ptr", "hid_idx", "scenario")}
    fit = np.sort(np.random.default_rng(2619).choice(FIT, args.fit, replace=False))
    profile = np.bincount(data.scen[fit], minlength=6) / len(fit)
    weights = torch.as_tensor(xenc.SCW / np.maximum(profile, 0.002), dtype=torch.float32, device="cuda")
    ideal = xenc.CDT.to("cuda")
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=args.lr, weight_decay=0.02)
    old_dev = predict_fold(model, data, DEV, xenc)
    baseline = evaluate_scores(data, hidden, old_dev, DEV)
    best = (baseline["overall"]["score"], 0, 0.0)
    best_state = {k: v.detach().cpu().clone() for k, v in model.head.state_dict().items()}
    history = {"anchor": baseline}
    print(f"Loaded and replayed fold {FOLD} after {monotonic() - started:.1f}s | dev {best[0]:.8f}", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.eval()
        losses = torch.zeros((), device="cuda")
        n = 0
        for batch in xenc.prefetch(xenc.batches(data, fit, args.batch, True, 1.0, 2619 + epoch)):
            batch = xenc.gpu(batch)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores, _ = model(batch)
            loss = slate_loss(scores.float(), batch["y"], batch["cand"] >= 0, batch["nh"], batch["scen"], ideal, weights,
                              alpha=0.55, tau=0.8, threshold_tau=0.8, center_logits=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1)
            optimizer.step()
            losses += loss.detach()
            n += 1
        delta = predict_fold(model, data, DEV, xenc) - old_dev
        for weight in BLENDS:
            report = evaluate_scores(data, hidden, old_dev + weight * delta, DEV)
            history[f"{epoch}_{weight:.2f}"] = report
            if report["overall"]["score"] > best[0]:
                best = report["overall"]["score"], epoch, weight
                best_state = {k: v.detach().cpu().clone() for k, v in model.head.state_dict().items()}
        print(f"Epoch {epoch} | loss {float(losses) / n:.5f} | best {best} | {monotonic() - started:.1f}s", flush=True)
    model.head.load_state_dict(best_state)
    archived = [np.load(folder / f"v3_x3a_f{fold}of5_s0_val.npy") for fold in range(5)]
    old_val = archived[FOLD]
    new_val = predict_fold(model, data, VALID, xenc) if best[2] else old_val
    delta = best[2] * (new_val - old_val) if best[2] else np.zeros_like(old_val)
    mean = np.mean(archived, axis=0)
    validation = {
        "fold_before": evaluate_scores(data, hidden, old_val, VALID),
        "fold_after": evaluate_scores(data, hidden, old_val + delta, VALID),
        "ensemble_before": evaluate_scores(data, hidden, mean, VALID),
        "ensemble_after": evaluate_scores(data, hidden, mean + delta / len(archived), VALID),
    }
    report = {"fit_playlists": len(fit), "fit_windows": [[10000, 50000], [70000, 110000]], "dev_window": [60000, 65000],
              "selected_epoch": best[1], "selected_weight": best[2], "development": history, "validation": validation,
              "seconds": monotonic() - started}
    torch.save({"head": best_state, "warm_checkpoint": warm_path.name, "weight": best[2]}, output / "head.pt")
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value["overall"] for key, value in validation.items()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit", type=int, default=12_000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.0001)
    args = parser.parse_args()
    if not (0 < args.fit <= len(FIT) and 0 < args.batch <= args.fit and min(args.epochs, args.threads, args.lr) > 0):
        parser.error("Invalid fit size, batch, epoch count, threads or learning rate.")
    run(args)


if __name__ == "__main__":
    main()
