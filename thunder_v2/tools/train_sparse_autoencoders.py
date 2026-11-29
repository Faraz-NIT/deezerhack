"""Matched multinomial denoising and variational models on sparse Deezer playlists."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

from tail_ceiling import load


SOURCE = "https://arxiv.org/abs/1802.05814"
SEED = 20268
ARMS = ("dae", "vae")
HASH_BUCKETS = 16_384
FIT_SCENARIOS = np.arange(1, 6)
SCENARIO_COUNTS = np.array([682, 710, 722, 3500, 684])
VISIBLE = (0, 1, 5, 10, 10, 25)
PANELS = {"development_60000_65000": np.arange(60_000, 65_000),
          "reserve_65000_70000": np.arange(65_000, 70_000), "validation": np.arange(10_000)}
WIDTH = 120


class SparseAutoencoder(nn.Module):
    def __init__(self, vocabulary, hidden=128, variational=False):
        super().__init__()
        self.variational = variational
        self.inputs = nn.EmbeddingBag(vocabulary + HASH_BUCKETS, hidden, mode="sum", include_last_offset=True)
        self.scenario = nn.Embedding(6, hidden)
        self.encoder = nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.Tanh())
        self.posterior = nn.Linear(2 * hidden, hidden * 2)
        self.decoder = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, vocabulary))
        nn.init.normal_(self.inputs.weight, std=.05)
        nn.init.normal_(self.scenario.weight, std=.02)

    def forward(self, seeds, ptr, scenario, random=None):
        norm = (ptr[1:] - ptr[:-1]).clamp_min(1).sqrt()[:, None]
        pooled = self.inputs(seeds, ptr) / norm + self.scenario(scenario)
        mean, log_variance = self.posterior(self.encoder(pooled)).float().chunk(2, dim=1)
        if self.variational and self.training:
            log_variance = log_variance.clamp(-8., 3.)
            noise = torch.randn(mean.shape, generator=random, device=mean.device)
            sample = mean + (.5 * log_variance).exp() * noise
            kl = .5 * (mean.square() + log_variance.exp() - 1 - log_variance).sum(1)
        else:
            sample, kl = mean, torch.zeros_like(mean[:, 0])
        return self.decoder(sample).float(), kl


class Vocabulary:
    def __init__(self, ids, counts, present):
        self.ids, self.counts, self.present = ids, counts, present
        self.decoder = np.full(len(present), -1, dtype=np.int32)
        self.decoder[ids] = np.arange(len(ids), dtype=np.int32)
        # The high bits of a fixed multiplicative hash share input capacity across the tail.
        self.encoder = (np.arange(len(present), dtype=np.uint32) * np.uint32(2_654_435_761) >> np.uint32(18)).astype(np.int32)
        self.encoder += len(ids)
        self.encoder[ids] = self.decoder[ids]
        self.encoder[~present] = -1

    @classmethod
    def from_training(cls, playlist_ptr, playlist_ids, excluded, n_tracks, width):
        count = np.zeros(n_tracks, dtype=np.int32)
        for lo in range(0, len(playlist_ids), 1_000_000):
            np.add.at(count, playlist_ids[lo:lo + 1_000_000], 1)
        for index in excluded:
            np.add.at(count, playlist_ids[playlist_ptr[index]:playlist_ptr[index + 1]], -1)
        if np.any(count < 0) or np.count_nonzero(count) < width:
            raise ValueError("The clean raw playlists cannot support the requested decoder vocabulary.")
        ids = np.argsort(-count, kind="stable")[:width].astype(np.int32)
        return cls(ids, count[ids], count > 0)

    def save(self, path):
        np.savez_compressed(path, ids=self.ids, counts=self.counts, n_tracks=len(self.present),
                            present=np.packbits(self.present))

    @classmethod
    def restore(cls, path):
        with np.load(path, allow_pickle=False) as data:
            n_tracks = int(data["n_tracks"])
            present = np.unpackbits(data["present"], count=n_tracks).astype(bool)
            return cls(data["ids"], data["counts"], present)


def fitting_data(root):
    ptr, idx = (load(root, f"proc/train_{field}.npy") for field in ("indptr", "indices"))
    with load(root, "proc/holdout.npz") as holdout:
        excluded = holdout["pl"]
    n_tracks = len(load(root, "proc/track_artist.npy"))
    if (ptr[0] or ptr[-1] != len(idx) or np.any(np.diff(ptr) < 0) or idx.min() < 0 or idx.max() >= n_tracks
            or excluded.min() < 0 or excluded.max() >= len(ptr) - 1 or len(np.unique(excluded)) != len(excluded)):
        raise ValueError("Raw playlist pointers, ID mapping, or holdout exclusions are invalid.")
    available = np.ones(len(ptr) - 1, dtype=bool)
    available[excluded] = False
    available &= np.diff(ptr) >= 6
    return ptr, idx, excluded, np.flatnonzero(available), n_tracks


def ragged(arrays):
    offsets = np.r_[0, np.cumsum([len(row) for row in arrays], dtype=np.int64)]
    return np.concatenate(arrays).astype(np.int64, copy=False), offsets


def pack(visible, vocab):
    inputs = [vocab.encoder[row] for row in visible]
    tokens, ptr = ragged([ids[ids >= 0] for ids in inputs])
    observed, blocked_ptr = ragged([ids[(ids >= 0) & (ids < len(vocab.ids))] for ids in inputs])
    blocked_rows = np.repeat(np.arange(len(visible)), np.diff(blocked_ptr))
    return tokens, ptr, blocked_rows, observed


def masks(rows, scenarios, ptr, idx, vocab, random):
    seen, targets, used = [], [], []
    for row, scenario in zip(rows, scenarios, strict=True):
        track = np.asarray(list(dict.fromkeys(idx[ptr[row]:ptr[row + 1]].tolist())), dtype=np.int32)
        if len(track) < 2:
            continue
        if len(track) <= VISIBLE[scenario]:
            scenario = 4 if len(track) > 10 else 2 if len(track) > 5 else 1
        count = VISIBLE[scenario]
        if scenario == 5:
            selected = np.zeros(len(track), dtype=bool)
            selected[random.choice(len(track), count, replace=False)] = True
            visible, hidden = track[selected], track[~selected]
        else:
            visible, hidden = track[:count], track[count:]
        target = vocab.decoder[hidden]
        target = target[target >= 0]
        if len(target) and np.any(vocab.encoder[visible] >= 0):
            seen.append(visible)
            targets.append(target)
            used.append(scenario)
    return seen, targets, np.asarray(used, dtype=np.int64)


def tensor(array, device):
    return torch.from_numpy(array).to(device, non_blocking=True)


def objective(model, packed, targets, scenario, beta, device, random):
    seeds, ptr, blocked_rows, blocked_ids = [tensor(array, device) for array in packed]
    target_ids, target_ptr = ragged(targets)
    lengths = np.diff(target_ptr)
    target_rows = tensor(np.repeat(np.arange(len(targets)), lengths), device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits, kl = model(seeds, ptr, tensor(scenario, device), random)
    logits[blocked_rows, blocked_ids] = -torch.inf
    weights = tensor(lengths, device).reciprocal().float()
    targets = logits[target_rows, tensor(target_ids, device)]
    likelihood = logits.logsumexp(1).mean() - (targets * weights[target_rows]).sum() / len(lengths)
    regularization = (kl * weights).mean()
    return likelihood + beta * regularization, likelihood.detach(), regularization.detach()


def train(args, arm, ptr, idx, available, vocab, device):
    torch.manual_seed(SEED)
    model = SparseAutoencoder(len(vocab.ids), args.hidden, arm == "vae").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.rate, weight_decay=.0001, fused=True)
    random = np.random.default_rng(SEED)
    latent = torch.Generator(device=device).manual_seed(SEED + 1)
    mix = SCENARIO_COUNTS / SCENARIO_COUNTS.sum()
    updates = 0
    history = []
    began = monotonic()
    for epoch in range(args.epochs):
        rows = random.choice(available, args.draws, replace=False, shuffle=True)
        scenarios = random.choice(FIT_SCENARIOS, len(rows), p=mix)
        values = torch.zeros(3, dtype=torch.float32, device=device)
        fitted = 0
        model.train()
        for lo in range(0, len(rows), args.batch):
            part = slice(lo, lo + args.batch)
            seen, targets, modes = masks(rows[part], scenarios[part], ptr, idx, vocab, random)
            if not len(modes):
                continue
            beta = .2 * min(1., (updates + 1) / (args.draws / args.batch)) if arm == "vae" else 0.
            optimizer.zero_grad(set_to_none=True)
            loss, ce, kl = objective(model, pack(seen, vocab), targets, modes, beta, device, latent)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            values += len(modes) * torch.stack((loss.detach(), ce, kl))
            fitted += len(modes)
            updates += 1
            if updates == 128:
                print(f"{arm} | 128 updates in {monotonic() - began:.1f}s", flush=True)
        if not fitted:
            raise ValueError(f"No eligible masked playlists in {arm} epoch {epoch + 1}.")
        objective_value, ce, kl = (values.cpu().numpy() / fitted).tolist()
        if not np.isfinite(objective_value):
            raise FloatingPointError(f"The {arm} fit has nonfinite loss at epoch {epoch + 1}.")
        history.append({"draws": len(rows), "fitted": fitted, "objective": objective_value,
                        "mean_hidden_nll": ce, "kl_per_hidden": kl, "beta": beta, "seconds": monotonic() - began})
        print(f"{arm} epoch {epoch + 1} | {fitted:,}/{len(rows):,} playlists | NLL {ce:.5f} | KL {kl:.5f} | {monotonic() - began:.1f}s", flush=True)
    return model, history


@torch.inference_mode()
def score_panel(model, vocab, panel_path, rows, device, batch):
    with np.load(panel_path, allow_pickle=False) as data:
        if not np.array_equal(data["rows"], rows):
            raise ValueError(f"The requested panel is not in official query order at {panel_path}.")
        seed_ptr, seed_idx, scenario, head = (data[key] for key in ("seed_ptr", "seed_idx", "scenario", "ids"))
    head_values = np.full(head.shape, -np.inf, dtype=np.float32)
    top_ids = np.full((len(rows), WIDTH), -1, dtype=np.int32)
    top_values = np.full(top_ids.shape, -np.inf, dtype=np.float32)
    gallery_ids = tensor(vocab.ids, device)
    model.eval()
    for lo in range(0, len(rows), batch):
        part = slice(lo, lo + batch)
        visible = [seed_idx[seed_ptr[k]:seed_ptr[k+1]] for k in range(lo, min(lo+batch, len(rows)))]
        seeds, ptr, blocked_rows, blocked_ids = pack(visible, vocab)
        logits, _ = model(tensor(seeds, device), tensor(ptr, device), tensor(scenario[part].astype(np.int64), device))
        logits[tensor(blocked_rows, device), tensor(blocked_ids, device)] = -torch.inf
        active = tensor((scenario[part] != 0) & (np.diff(ptr) > 0), device)
        logits[~active] = -torch.inf
        native = head[part]
        columns = vocab.decoder[native.clip(min=0)]
        columns[native < 0] = -1
        known = tensor(columns, device)
        gathered = torch.gather(logits, 1, known.clamp_min(0).long())
        head_values[part] = gathered.masked_fill(known < 0, -torch.inf).cpu().numpy()
        values, tracks = logits.topk(WIDTH, dim=1)
        values_cpu = values.cpu().numpy()
        top_ids[part] = np.where(np.isfinite(values_cpu), gallery_ids[tracks].cpu().numpy(), -1)
        top_values[part] = values_cpu
    return {"rows": rows, "ids": top_ids, "scores": top_values, "anchor_ids": head, "anchor_scores": head_values}


def render(args, model, vocab, arm, device, panels):
    destination = args.output / arm
    for name, rows in panels.items():
        result = score_panel(model, vocab, args.reference / f"{name}.npz", rows, device, args.batch)
        np.savez_compressed(destination / f"{name}.npz", **result)
        print(f"{arm} scored {name} | {len(rows):,} playlists", flush=True)


def run(args):
    device = torch.device("cuda")
    if torch.cuda.mem_get_info(device)[0] < args.min_free_gib * 2 ** 30:
        raise RuntimeError("Insufficient free A100 memory for the sparse-autoencoder run.")
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    arms = ARMS if args.arm == "both" else (args.arm,)
    if args.test or args.render_evaluation:
        vocab = Vocabulary.restore(args.output / "vocabulary.npz")
        panels = {"test": np.arange(7000)} if args.test else {name: PANELS[name] for name in args.panel or PANELS}
        for arm in arms:
            saved = torch.load(args.output / arm / "model.pt", map_location="cpu", weights_only=True)
            if saved["arm"] != arm or saved["vocabulary"] != len(vocab.ids):
                raise ValueError("Saved model belongs to a different arm or vocabulary.")
            model = SparseAutoencoder(len(vocab.ids), saved["hidden"], arm == "vae").to(device)
            model.load_state_dict(saved["state"])
            render(args, model, vocab, arm, device, panels)
            del model, saved
        return
    ptr, idx, excluded, available, n_tracks = fitting_data(args.root)
    if args.draws > len(available):
        raise ValueError("The requested number of fit draws exceeds available raw playlists.")
    args.output.mkdir(parents=True, exist_ok=True)
    vocab = Vocabulary.from_training(ptr, idx, excluded, n_tracks, args.vocab)
    vocab.save(args.output / "vocabulary.npz")
    print(f"{len(available):,} eligible raw playlists after excluding {len(excluded):,} held-out IDs; {args.vocab:,} decoder tracks", flush=True)
    for arm in arms:
        destination = args.output / arm
        destination.mkdir(exist_ok=False)
        model, history = train(args, arm, ptr, idx, available, vocab, device)
        torch.save({"state": model.state_dict(), "arm": arm, "hidden": args.hidden, "vocabulary": len(vocab.ids), "seed": SEED},
                   destination / "model.pt")
        report = {"paper": SOURCE, "arm": arm, "seed": SEED, "decoder_width": len(vocab.ids), "hash_buckets": HASH_BUCKETS,
                  "fit_rows_excluded": len(excluded), "fit_rows_eligible": len(available), "history": history}
        (destination / "train.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if not args.train_only:
            render(args, model, vocab, arm, device, PANELS)
        del model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=("both", *ARMS), default="both")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train-only", action="store_true", help="Save model weights before frozen heads exist.")
    mode.add_argument("--render-evaluation", action="store_true", help="Score frozen evaluation heads from fitted checkpoints.")
    mode.add_argument("--test", action="store_true", help="Score official test heads from fitted checkpoints.")
    parser.add_argument("--panel", choices=tuple(PANELS), action="append", help="Render only the specified evaluation panels.")
    parser.add_argument("--draws", type=int, default=200_000)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--vocab", type=int, default=120_000)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--rate", type=float, default=.001)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--min-free-gib", type=float, default=55.)
    args = parser.parse_args()
    if args.vocab < WIDTH + max(VISIBLE) or min(args.epochs, args.draws, args.batch, args.hidden, args.rate) <= 0:
        parser.error("Invalid sparse model size or training parameters.")
    if args.panel and not args.render_evaluation:
        parser.error("Use --panel with --render-evaluation.")
    run(args)


if __name__ == "__main__":
    main()
