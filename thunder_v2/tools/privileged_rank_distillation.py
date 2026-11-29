"""Train matched visible-only rerankers with cross-fitted playlist teachers."""

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tail_ceiling import DISCOUNT, IDEAL, WEIGHTS, load, summarize
from train_top50_ranker import top50_loss


SEED = 20269
FIT = np.r_[10_000:50_000, 80_000:110_000]
ARMS = ("supervised", "distilled")
TOP = 50
FOLDS = 3
PRIVILEGE = 5
FEATURES = 23
PRIVILEGED_FEATURES = 12
TEMPERATURE = .45
DISTILLATION_WEIGHT = .12
REFERENCES = ["https://doi.org/10.1145/3394486.3403309", "https://proceedings.mlr.press/v130/reddi21a.html"]


def row_digest(rows):
    return hashlib.sha256(np.asarray(rows, dtype="<i8").tobytes()).hexdigest()


def seed_matrix(ptr, index, rows):
    if np.max(ptr[rows + 1] - ptr[rows], initial=0) > 25:
        raise ValueError("The original Deezer scenario exceeds 25 observed tracks.")
    visible = np.full((len(rows), 25), -1, dtype=np.int32)
    for i, row in enumerate(rows):
        tracks = index[ptr[row]:ptr[row + 1]]
        visible[i, :len(tracks)] = tracks
    return visible


def sorted_unique(tracks):
    tracks = tracks[tracks >= 0]
    return tracks[np.sort(np.unique(tracks, return_index=True)[1])]


def split_hidden(hidden, visible, song, random):
    hidden = np.setdiff1d(hidden, visible)
    if len(hidden) <= 1:
        return np.empty(0, dtype=np.int32), hidden
    visible_group = song[visible]
    # Canonical versions of visible seeds cannot supply any additional information.
    eligible = hidden[~np.isin(song[hidden], visible_group[visible_group >= 0])]
    count = min(PRIVILEGE, len(hidden) - 1, len(eligible), max(1, len(hidden) // 4))
    for selected in (random.choice(eligible, count, replace=False), np.empty(0, dtype=np.int32)):
        groups = song[selected]
        withheld = np.isin(hidden, selected) | np.isin(song[hidden], groups[groups >= 0])
        if np.any(~withheld):
            return selected, hidden[~withheld]
    raise ValueError("A training query must retain confirmed hidden tracks.")


def training_slates(root, size, width):
    random = np.random.default_rng(SEED)
    rows = np.sort(random.choice(FIT, size=size, replace=False))
    with load(root, "proc/holdout.npz") as data:
        masks = {name: data[name] for name in ("pl", "seed_idx", "seed_ptr", "hid_idx", "hid_ptr", "scenario")}
    playlist_ids = masks["pl"][rows]
    if len(np.unique(playlist_ids)) != size:
        raise ValueError("A playlist may not occur in both teacher training and an out-of-fold assignment.")
    folds = np.empty(size, dtype=np.int32)
    folds[random.permutation(size)] = np.arange(size) % FOLDS
    candidates = np.full((size, width), -1, dtype=np.int32)
    labels = np.zeros_like(candidates, dtype=bool)
    remaining = np.empty(size, dtype=np.int32)
    privileged = np.full((size, PRIVILEGE), -1, dtype=np.int32)
    visible = seed_matrix(masks["seed_ptr"], masks["seed_idx"], rows)
    collab = load(root, "nn/out_v2/holdout_ix.npy")
    audio = load(root, "nn/out_mm/holdout_ix.npy")
    song = load(root, "feat/track_song2.npy")
    dropped = 0
    for i, row in enumerate(rows):
        left, right = masks["hid_ptr"][row:row + 2]
        seen = visible[i, visible[i] >= 0]
        extra, truth = split_hidden(masks["hid_idx"][left:right], seen, song, random)
        extra_group = song[extra]
        initial = sorted_unique(np.r_[collab[row, :int(.70 * width)], audio[row], collab[row]])
        unavailable = np.isin(initial, np.r_[seen, extra]) | np.isin(song[initial], extra_group[extra_group >= 0])
        dropped += int(unavailable.sum())
        use = initial[~unavailable][:width]
        if len(use) < TOP or not len(truth) or np.isin(extra, truth).any() or np.isin(extra_group[extra_group >= 0], song[truth]).any():
            raise ValueError(f"Invalid privileged split or shortlist on training row {row}.")
        candidates[i, :len(use)] = use
        labels[i, :len(use)] = np.isin(use, truth)
        privileged[i, :len(extra)] = extra
        remaining[i] = len(truth)
    return {"rows": rows, "playlist_ids": playlist_ids, "fold": folds, "ids": candidates, "relevant": labels,
            "visible": visible, "privileged": privileged, "scenario": masks["scenario"][rows], "remaining": remaining,
            "candidate_privilege_exclusions": dropped}


class FeatureBank:
    def __init__(self, root, device):
        self.device = device
        self.items = self.array(load(root, "nn/out_v2/item_emb.npy"), torch.float16)
        self.audio = self.array(load(root, "proc/audio_pca128.npy"), torch.float16)
        self.bias = self.array(load(root, "nn/out_v2/item_bias.npy"), torch.float32)
        self.audio_present = self.array(load(root, "proc/audio_has.npy"), torch.bool)
        self.artist = self.array(load(root, "proc/track_artist.npy"), torch.int32)
        self.album = self.array(load(root, "proc/track_album.npy"), torch.int32)
        with load(root, "feat/item_stats.npz") as data:
            self.count = self.array(data["cnt"], torch.float32)
        if len({len(x) for x in (self.items, self.audio, self.bias, self.audio_present, self.artist, self.album, self.count)}) != 1:
            raise ValueError("Aligned frozen track assets do not share a catalog.")

    def array(self, values, dtype):
        # Preserve memory mapping for the large frozen catalogs and avoid a host-side duplicate.
        return torch.as_tensor(values, dtype=dtype, device=self.device)

    @staticmethod
    def similarity(comparison, tracks, valid):
        similarity = (comparison @ tracks.transpose(1, 2)).float()
        masked = similarity.masked_fill(~valid[:, None, :], -torch.inf)
        best = masked.topk(min(2, tracks.shape[1]), dim=2).values
        best = best.masked_fill(~best.isfinite(), 0.)
        denominator = valid.sum(1, keepdim=True).clamp_min(1)
        mean = similarity.masked_fill(~valid[:, None, :], 0.).sum(2) / denominator
        variance = ((similarity - mean[:, :, None]).square().masked_fill(~valid[:, None, :], 0.).sum(2) / denominator).sqrt()
        index = (valid * torch.arange(tracks.shape[1], device=tracks.device)[None]).max(1).values
        last = similarity.gather(2, index[:, None, None].expand(-1, similarity.shape[1], -1)).squeeze(2)
        last = last * valid.any(1, keepdim=True)
        return best[:, :, 0], best.mean(2), mean, variance, last

    def context(self, ids, collab, audio, visible):
        active = visible >= 0
        context = visible.clamp_min(0)
        context_c_raw = self.items[context].float()
        context_a_raw = self.audio[context].float()
        exists_a = self.audio_present[context] & active
        exists_c = (context_c_raw.norm(dim=2) > 1e-5) & active
        c = self.similarity(collab, F.normalize(context_c_raw, dim=2), exists_c)
        a = self.similarity(audio, F.normalize(context_a_raw, dim=2), exists_a)
        entity = []
        for group in (self.artist, self.album):
            seed = group[context]
            candidate = group[ids]
            same = (candidate[:, :, None] == seed[:, None, :]) & (seed[:, None, :] >= 0) & active[:, None, :]
            entity.append(same.float().sum(2) / active.sum(1, keepdim=True).clamp_min(1).sqrt())
        return (*c, *a, *entity)

    @torch.no_grad()
    def features(self, candidate, visible, query, privileged=None):
        valid = candidate >= 0
        ids = candidate.clamp_min(0)
        raw_c = self.items[ids].float()
        c = F.normalize(raw_c, dim=2)
        a = F.normalize(self.audio[ids].float(), dim=2)
        score = (raw_c @ query.float().unsqueeze(2)).squeeze(2) + self.bias[ids]
        sorted_score = score.masked_fill(~valid, -torch.inf).topk(TOP, dim=1).values
        spread = (sorted_score[:, 0] - sorted_score[:, -1]).clamp_min(.10)[:, None]
        prior = ((score - sorted_score[:, -1, None]) / spread).clamp(-6, 3).masked_fill(~valid, -100.)
        nearest = self.context(ids, c, a, visible)
        observations = (visible >= 0).sum(1, keepdim=True).expand_as(score) / 25
        location = torch.arange(ids.shape[1], device=ids.device)[None].expand_as(score)
        visible_values = torch.stack((prior.clamp(min=-6), score / 8, self.bias[ids] / 8,
                                      (c @ F.normalize(query.float(), dim=1).unsqueeze(2)).squeeze(2),
                                      self.count[ids].log1p() / 10, raw_c.norm(dim=2) / 10, self.audio_present[ids].float(),
                                      observations, location.log1p() / 6, self.artist[ids].ge(0).float(), self.album[ids].ge(0).float(), *nearest), dim=2)
        values = visible_values.masked_fill(~valid[:, :, None], 0.).half()
        if privileged is not None:
            extra = self.context(ids, c, a, privileged)
            values = torch.cat((values, torch.stack(extra, dim=2).masked_fill(~valid[:, :, None], 0.).half()), dim=2)
        return values, prior


class VisibleRanker(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        width = 96
        self.project = nn.Sequential(nn.Linear(n_features + 6, width), nn.LayerNorm(width), nn.SiLU())
        self.out = nn.Sequential(nn.Linear(width * 2, width), nn.SiLU(), nn.Dropout(.08), nn.Linear(width, 1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, features, scenario, valid):
        case = F.one_hot(scenario, 6).to(features.dtype)[:, None].expand(-1, features.shape[1], -1)
        embedded = self.project(torch.cat((features, case), dim=2).float())
        top = embedded[:, :TOP].mean(1, keepdim=True).expand_as(embedded)
        deltas = 1.5 * self.out(torch.cat((embedded, top), dim=2)).squeeze(2).float().tanh()
        return deltas.masked_fill(~valid, 0.)


def soft_ordering(student, teacher, valid, active):
    """Adapt the RankDistil positive/negative groups to soft teacher margins."""
    order = teacher.masked_fill(~valid, -100.).argsort(dim=1, descending=True, stable=True)
    teacher = teacher.gather(1, order) / TEMPERATURE
    student = student.gather(1, order) / TEMPERATURE
    valid = valid.gather(1, order)
    teacher_top = teacher[:, :TOP]
    student_top = student[:, :TOP]
    within = F.kl_div(student_top.log_softmax(1), teacher_top.softmax(1), reduction="none").sum(1)
    margins = student_top[:, :, None] - student[:, None, TOP:]
    target = (teacher_top[:, :, None] - teacher[:, None, TOP:]).sigmoid()
    cross = F.binary_cross_entropy_with_logits(margins, target, reduction="none")
    allowed = valid[:, None, TOP:]
    between = (cross * allowed).sum((1, 2)) / (TOP * allowed.sum((1, 2)).clamp_min(1))
    return ((within + .7 * between) * active).sum() / active.sum().clamp_min(1)


def prepare_features(bank, slates, query, batch):
    device = bank.device
    count, width = slates["ids"].shape
    values = torch.empty((count, width, FEATURES + PRIVILEGED_FEATURES), dtype=torch.float16, device=device)
    prior = torch.empty((count, width), dtype=torch.float32, device=device)
    for lo in range(0, count, batch):
        subset = slice(lo, lo + batch)
        ids, visible, privileged = [bank.array(slates[key][subset], torch.int64) for key in ("ids", "visible", "privileged")]
        expanded = bank.array(query[slates["rows"][subset]], torch.float32)
        values[subset], prior[subset] = bank.features(ids, visible, expanded, privileged)
    return values, prior


def fit_model(model, index, feature_count, data, epochs, step, *, teacher=None):
    inputs, anchor, valid, labels, scenarios, remaining, context_count, weights, ideal = data
    device = inputs.device
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00065, weight_decay=.025)
    began = monotonic()
    loss_trace = []
    for epoch in range(epochs):
        random = torch.Generator(device=device).manual_seed(SEED + 43 + epoch)
        permutation = torch.randperm(len(index), generator=random, device=device)
        totals = torch.zeros(3, device=device)
        batches = 0
        model.train()
        for batch in index[permutation].split(step):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                correction = model(inputs[batch, :, :feature_count], scenarios[batch], valid[batch])
            scores = anchor[batch] + correction
            supervised = top50_loss(scores, labels[batch], valid[batch], remaining[batch], scenarios[batch], ideal, weights)
            kd = soft_ordering(scores, teacher[batch], valid[batch], context_count[batch]) if teacher is not None else scores.new_zeros(())
            loss = supervised + DISTILLATION_WEIGHT * kd
            loss += .02 * (correction.square() * valid[batch]).sum() / valid[batch].sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            totals += torch.stack((loss.detach(), supervised.detach(), kd.detach()))
            batches += 1
        row = dict(zip(("objective", "supervised", "distillation"), (totals / batches).cpu().tolist(), strict=True))
        row["seconds"] = monotonic() - began
        if not np.isfinite(row["objective"]):
            raise FloatingPointError("Rank distillation learner produced a nonfinite loss.")
        loss_trace.append(row)
    return loss_trace


@torch.inference_mode()
def predict(model, index, feature_count, data, step):
    inputs, anchor, valid, _, scenarios, *_ = data
    model.eval()
    out = []
    for batch in index.split(step):
        with torch.autocast(device_type=inputs.device.type, dtype=torch.bfloat16, enabled=inputs.device.type == "cuda"):
            correction = model(inputs[batch, :, :feature_count], scenarios[batch], valid[batch])
        out.append(anchor[batch] + correction)
    return torch.cat(out)


def oof_metrics(scores, slates):
    order = np.argsort(-scores, axis=1, kind="stable")[:, :TOP]
    hits = np.take_along_axis(slates["relevant"], order, axis=1)
    size = slates["remaining"]
    metrics = np.column_stack(((hits @ DISCOUNT) / IDEAL[size.clip(max=TOP)], hits.sum(1) / size))
    return summarize(metrics, slates["scenario"])


def guarded_device(threads, free):
    device = torch.device("cuda")
    if torch.cuda.mem_get_info(device)[0] < free * 2 ** 30:
        raise RuntimeError("Insufficient A100 memory for the privileged distillation experiment.")
    torch.set_num_threads(threads)
    torch.set_float32_matmul_precision("high")
    return device


def run(args):
    began = monotonic()
    device = guarded_device(args.threads, args.min_free_gib)
    args.output.mkdir(parents=True, exist_ok=False)
    slates = training_slates(args.root, args.fit, args.width)
    bank = FeatureBank(args.root, device)
    queries = load(args.root, "nn/out_v2/q_holdout.npy")
    features, prior = prepare_features(bank, slates, queries, args.batch)
    del bank
    scenarios = torch.as_tensor(slates["scenario"], dtype=torch.long, device=device)
    ideal = torch.as_tensor(IDEAL, dtype=torch.float32, device=device)
    frequency = (torch.bincount(scenarios, minlength=6) / len(scenarios)).cpu().numpy()
    weights = torch.as_tensor(WEIGHTS / frequency, dtype=torch.float32, device=device)
    tape = (features, prior, torch.as_tensor(slates["ids"] >= 0, device=device),
            torch.as_tensor(slates["relevant"], dtype=torch.float32, device=device), scenarios,
            torch.as_tensor(slates["remaining"], device=device, dtype=torch.long),
            torch.as_tensor((slates["privileged"] >= 0).any(1), device=device), weights, ideal)
    all_rows = torch.arange(len(scenarios), device=device)
    oof = torch.full_like(prior, torch.nan)
    written = np.zeros(len(scenarios), dtype=np.int8)
    teachers = []
    print(f"Prepared {len(scenarios):,} visible and privileged slates | {monotonic() - began:.1f}s", flush=True)
    for fold in range(FOLDS):
        held = slates["fold"] == fold
        fit_ids, val_ids = slates["playlist_ids"][~held], slates["playlist_ids"][held]
        if np.intersect1d(fit_ids, val_ids).size:
            raise ValueError("Out-of-fold teacher saw its scored playlists.")
        torch.manual_seed(SEED + fold)
        model = VisibleRanker(FEATURES + PRIVILEGED_FEATURES).to(device)
        fit, validate = (torch.as_tensor(np.flatnonzero(mask), device=device) for mask in (~held, held))
        history = fit_model(model, fit, FEATURES + PRIVILEGED_FEATURES, tape, args.teacher_epochs, args.batch)
        oof[validate] = predict(model, validate, FEATURES + PRIVILEGED_FEATURES, tape, args.batch)
        written[held] += 1
        teachers.append({"fold": fold, "fit_count": len(fit), "out_of_fold_count": len(validate),
                         "fit_playlist_sha256": row_digest(fit_ids), "out_of_fold_playlist_sha256": row_digest(val_ids), "history": history})
        print(f"Teacher fold {fold + 1}/{FOLDS} scored {len(validate):,} held rows | {monotonic() - began:.1f}s", flush=True)
        torch.save({"state": {k: v.cpu() for k, v in model.state_dict().items()}, "fold": fold,
                    "fit_playlist_sha256": row_digest(fit_ids)}, args.output / f"teacher_fold{fold}.pt")
        del model
    if not np.all(written == 1) or not oof.isfinite().all():
        raise ValueError("Every student row must have exactly one finite out-of-fold teacher prediction.")
    comparison = {"frozen": oof_metrics(prior.cpu().numpy(), slates), "privileged_teacher": oof_metrics(oof.cpu().numpy(), slates)}
    np.savez_compressed(args.output / "oof_predictions.npz", rows=slates["rows"], fold=slates["fold"], ids=slates["ids"],
                        teacher=oof.cpu().numpy(), privilege_count=(slates["privileged"] >= 0).sum(1).astype(np.int8))
    history = {}
    for arm in ARMS:
        torch.manual_seed(SEED + 51)
        model = VisibleRanker(FEATURES).to(device)
        history[arm] = fit_model(model, all_rows, FEATURES, tape, args.epochs, args.batch, teacher=oof if arm == "distilled" else None)
        torch.save({"state": {k: v.cpu() for k, v in model.state_dict().items()}, "arm": arm, "features": FEATURES,
                    "folds": FOLDS, "fit_rows_sha256": row_digest(slates["rows"])}, args.output / f"{arm}.pt")
        print(f"{arm} checkpoint saved | loss {history[arm][-1]['objective']:.6f} | {monotonic() - began:.1f}s", flush=True)
    report = {"references": REFERENCES, "fit_windows": [[10000, 50000], [80000, 110000]], "fit_count": args.fit,
              "seed": SEED, "width": args.width, "teachers": teachers, "student_history": history,
              "teacher_oof_comparison": comparison, "teacher_context_queries": int((slates["privileged"] >= 0).any(1).sum()),
              "excluded_seen_or_privileged_candidates": slates["candidate_privilege_exclusions"], "seconds": monotonic() - began}
    (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit", type=int, default=36_000)
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--teacher-epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=160)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--min-free-gib", type=float, default=55.)
    args = parser.parse_args()
    if not (1000 <= args.fit <= len(FIT) and TOP < args.width <= 250 and min(args.batch, args.epochs, args.teacher_epochs) > 0):
        parser.error("Choose supported fit, slate and optimizer sizes.")
    run(args)


if __name__ == "__main__":
    main()
