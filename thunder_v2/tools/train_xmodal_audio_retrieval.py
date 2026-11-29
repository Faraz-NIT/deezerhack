"""Masked audio and collaborative retrieval trained on actual hidden Deezer tracks."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from adapt_neural_retrieval import sampled_ids, seed_matrix
from tail_ceiling import load


FIT = np.r_[10_000:50_000, 80_000:110_000]
DEV = np.arange(60_000, 65_000)
VAL = np.arange(10_000)
MODES = ("joint", "collab_view", "audio_view")
COLLAB_SCALE, AUDIO_SCALE = .60, 1.25


class MaskedRetriever(nn.Module):
    def __init__(self, collab_width, audio_width, hidden=128):
        super().__init__()
        self.audio = nn.Linear(audio_width, hidden, bias=False)
        self.collab = nn.Linear(collab_width, hidden, bias=False)
        self.query = nn.Linear(collab_width, hidden, bias=False)
        self.scene = nn.Embedding(6, hidden)
        self.positions = nn.Embedding(25, hidden)
        self.observed = nn.Linear(2, hidden, bias=False)
        self.seed_norm = nn.LayerNorm(hidden)
        layer = nn.TransformerEncoderLayer(hidden, 4, 256, dropout=.10, batch_first=True,
                                           activation="gelu", norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.output = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 256), nn.SiLU())
        self.predict_c = nn.Linear(256, collab_width)
        self.predict_a = nn.Linear(256, audio_width)

    def forward(self, q, seed_c, seed_a, valid_c, valid_a, scenario, hide_a, hide_c):
        vc = valid_c & ~hide_c[:, None]
        va = valid_a & ~hide_a[:, None]
        context = self.scene(scenario) + self.query(F.normalize(q.float(), dim=1) * 12) * (~hide_c[:, None])
        visible = self.collab(seed_c * 12) * vc[:, :, None] + self.audio(seed_a * 12) * va[:, :, None]
        confidence = torch.stack((vc, va), dim=-1).float()
        position = self.positions(torch.arange(visible.shape[1], device=q.device))[None] * (scenario != 5)[:, None, None]
        observed = self.seed_norm(visible + self.observed(confidence) + position)
        encoded = self.encoder(torch.cat((context[:, None], observed), dim=1),
                               src_key_padding_mask=F.pad(~(vc | va), (1, 0), value=False))
        middle = self.output(encoded[:, 0])
        return F.normalize(self.predict_c(middle).float(), dim=1), F.normalize(self.predict_a(middle).float(), dim=1)


def catalog(root, device):
    collab = torch.as_tensor(np.load(root / "nn/out_v2/item_emb.npy", mmap_mode="c", allow_pickle=False),
                             dtype=torch.float16, device=device)
    audio = torch.as_tensor(np.load(root / "proc/audio_pca128.npy", mmap_mode="c", allow_pickle=False),
                            dtype=torch.float16, device=device)
    audio_present = torch.as_tensor(np.load(root / "proc/audio_has.npy", allow_pickle=False), dtype=torch.bool, device=device)
    item_bias = torch.as_tensor(np.load(root / "nn/out_v2/item_bias.npy", allow_pickle=False), device=device).half()
    if not (len(collab) == len(audio) == len(audio_present) == len(item_bias)):
        raise ValueError("Archived audio, collaborative and bias arrays disagree on the track catalog.")
    norm = torch.empty(len(collab), dtype=torch.float32, device=device)
    for start in range(0, len(collab), 65_536):
        rows = slice(start, start + 65_536)
        norm[rows] = collab[rows].float().norm(dim=1).clamp_min(1e-5)
        audio[rows] = (F.normalize(audio[rows].float(), dim=1) * audio_present[rows, None]).to(audio.dtype)
    return collab, norm, audio, audio_present, item_bias


def seed_features(seed_ids, gallery):
    collab, norm, audio, audio_present, _ = gallery
    visible = seed_ids >= 0
    ids = seed_ids.clamp_min(0)
    reference = collab[ids].float() / norm[ids, None]
    sound = audio[ids].float()
    return reference, sound, visible & (norm[ids] > 1e-5), visible & audio_present[ids]


def objective(model, q, seeds, scenario, ids, scale, gallery, popularity=None):
    collab, norm, audio, has_audio, bias = gallery
    seed_c, seed_a, present_c, present_a = seed_features(seeds, gallery)
    random = torch.rand(len(q), device=q.device)
    hide_c = (random < .28) & present_a.any(1)
    hide_a = (random >= .28) & (random < .56) & present_c.any(1)
    pc, pa = model(q, seed_c, seed_a, present_c, present_a, scenario, hide_a, hide_c)
    positions = ids.clamp_min(0)
    target_c = collab[positions].float()
    target_a = audio[positions].float()
    base = (target_c @ q[:, :, None]).squeeze(-1) + bias[positions]
    c = (target_c @ pc[:, :, None]).squeeze(-1) / norm[positions]
    a = (target_a @ pa[:, :, None]).squeeze(-1)
    valid = ids >= 0
    positive = valid[:, :12]
    action = base / scale[:, None] * (~hide_c[:, None]) + COLLAB_SCALE * c + AUDIO_SCALE * a
    if popularity is not None:
        prior_strength = model.popularity_strength(scenario)
        action += prior_strength[:, None] * popularity[positions] * hide_c[:, None]

    def soft_loss(logit, mask):
        choice = mask[:, :12] & positive
        likelihood = logit.float().masked_fill(~(mask & valid), -1000.).log_softmax(1)[:, :12]
        return -(likelihood * choice).sum(1) / choice.sum(1).clamp_min(1)

    ranking = soft_loss(action / .20, valid)
    # The hidden-track target still carries the withheld modality. This trains both directions explicitly.
    target_audio = soft_loss(a / .09, has_audio[positions])
    target_cf = soft_loss(c / .09, norm[positions] > 1e-5)
    loss = (ranking + .25 * target_audio * hide_a + .25 * target_cf * hide_c).mean()
    if popularity is not None:
        loss += .08 * (prior_strength - .18).square().mean()
    return loss


@torch.no_grad()
def search(model, queries, scenes, seeds, gap, gallery, mode, width, batch, popularity=None):
    collab, norm, audio, _, bias = gallery
    finished, confidence = [], []
    device = collab.device
    for start in range(0, len(queries), batch):
        row = slice(start, start + batch)
        q, scenario, mask, scale = queries[row], scenes[row], seeds[row], gap[row]
        seed_c, seed_a, present_c, present_a = seed_features(mask, gallery)
        hide_a = torch.full((len(q),), mode == "collab_view", dtype=torch.bool, device=device)
        hide_c = torch.full((len(q),), mode == "audio_view", dtype=torch.bool, device=device)
        pc, pa = model(q, seed_c, seed_a, present_c, present_a, scenario, hide_a, hide_c)
        prior_strength = model.popularity_strength(scenario) if popularity is not None and mode == "audio_view" else None
        active = present_a.any(1) if mode == "audio_view" else torch.ones(len(q), dtype=torch.bool, device=device)
        row_ids = torch.arange(len(q), device=device)[:, None].expand_as(mask)
        score = torch.full((len(q), width), -torch.inf, device=device)
        ids = torch.full((len(q), width), -1, dtype=torch.int32, device=device)
        for lo in range(0, len(collab), 131072):
            hi = min(lo + 131072, len(collab))
            if mode == "audio_view":
                base = torch.zeros((len(q), hi - lo), device=device)
            else:
                base = torch.addmm(bias[None, lo:hi], q.half(), collab[lo:hi].T).float() / scale[:, None]
            base += COLLAB_SCALE * (pc.half() @ collab[lo:hi].T).float() / norm[None, lo:hi]
            if mode != "collab_view":
                base += AUDIO_SCALE * (pa.half() @ audio[lo:hi].T).float()
            if prior_strength is not None:
                base += prior_strength[:, None] * popularity[None, lo:hi]
            in_chunk = (mask >= lo) & (mask < hi)
            base[row_ids[in_chunk], mask[in_chunk].long() - lo] = -torch.inf
            block_score, loc = base.topk(width, sorted=False, dim=1)
            score, order = torch.cat((score, block_score), dim=1).topk(width, sorted=True, dim=1)
            ids = torch.cat((ids, (loc + lo).int()), dim=1).gather(1, order)
        finished.append(ids.masked_fill(~active[:, None], -1).cpu().numpy())
        confidence.append(score.masked_fill(~active[:, None], -torch.inf).cpu().numpy())
    return np.concatenate(finished), np.concatenate(confidence)


def run(args):
    begin = monotonic()
    device = torch.device("cuda")
    if torch.cuda.mem_get_info(device)[0] < args.min_free_gib * 1024 ** 3:
        raise RuntimeError("Insufficient free GPU memory to stage the two archived item modalities safely.")
    torch.manual_seed(20267)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=False)
    root = args.root
    gallery = catalog(root, device)
    with load(root, "proc/holdout.npz") as archive:
        masks = {name: archive[name] for name in ("seed_ptr", "seed_idx", "hid_ptr", "hid_idx", "scenario")}
    seeds = torch.as_tensor(seed_matrix(np.arange(110_000), masks["seed_ptr"], masks["seed_idx"]), device=device)
    scenes = torch.as_tensor(masks["scenario"], dtype=torch.int64, device=device)
    queries = torch.as_tensor(np.load(root / "nn/out_v2/q_holdout.npy", allow_pickle=False), device=device)
    native = load(root, "nn/out_v2/holdout_ix.npy")
    values = load(root, "nn/out_v2/holdout_sc.npy")
    if native.shape != values.shape or len(queries) != len(native) or queries.shape[1] != gallery[0].shape[1]:
        raise ValueError("The frozen B+C shortlist disagrees with its query/item lookup.")
    scale = torch.as_tensor(np.nan_to_num(values[:, 0] - values[:, 49], nan=1.).clip(.35, 40).astype(np.float32), device=device)
    rng = np.random.default_rng(20267)
    fit = np.sort(rng.choice(FIT, args.fit, replace=False))
    model = MaskedRetriever(gallery[0].shape[1], gallery[2].shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00055, weight_decay=.025)
    print(f"Loaded {len(gallery[0]):,} catalog tracks in {monotonic() - begin:.1f}s", flush=True)
    losses = []
    for epoch in range(1, args.epochs + 1):
        positive, negative = sampled_ids(fit, masks, native, 12, 100, rng)
        candidates = torch.as_tensor(np.column_stack((positive, negative)), device=device)
        fitting = torch.as_tensor(fit, device=device)
        model.train()
        loss_total = torch.zeros((), device=device)
        for ix in torch.randperm(len(fit), device=device).split(args.train_batch):
            rows = fitting[ix]
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model, queries[rows], seeds[rows], scenes[rows], candidates[ix], scale[rows], gallery)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            loss_total += loss.detach()
        losses.append(float(loss_total) / int(np.ceil(len(fit) / args.train_batch)))
        print(f"Epoch {epoch} | training objective {losses[-1]:.5f} | {monotonic() - begin:.1f}s", flush=True)
    model.eval()
    torch.save({"state": model.state_dict(), "loss": losses, "seed": 20267, "fit_playlists": len(fit)}, args.output / "model.pt")
    rows = np.r_[DEV, VAL]
    archive = {"rows": rows}
    for mode in MODES:
        ids, scores = search(model, queries[rows], scenes[rows], seeds[rows], scale[rows], gallery, mode,
                             args.width, args.query_batch)
        archive[mode + "_ids"] = ids
        archive[mode + "_scores"] = scores
        print(f"Retrieved {mode} track candidates on {len(rows):,} playlists in {monotonic() - begin:.1f}s", flush=True)
    np.savez_compressed(args.output / "candidates.npz", **archive)
    report = {"fit_windows": [[10_000, 50_000], [80_000, 110_000]], "fit_playlists": len(fit),
              "development_rows": [60_000, 65_000], "validation_rows": [0, 10_000],
              "modes": MODES, "source_width": args.width, "losses": losses, "seconds": monotonic() - begin}
    (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit", type=int, default=45_000)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--train-batch", type=int, default=240)
    parser.add_argument("--query-batch", type=int, default=160)
    parser.add_argument("--width", type=int, default=180)
    parser.add_argument("--threads", type=int, default=2, choices=(1, 2))
    parser.add_argument("--min-free-gib", type=float, default=35.)
    args = parser.parse_args()
    if not (1 <= args.fit <= len(FIT) and min(args.epochs, args.train_batch, args.query_batch) >= 1 and 50 <= args.width <= 500):
        parser.error("Supply a valid fit size, epochs, batch sizes and candidate width.")
    run(args)


if __name__ == "__main__":
    main()
