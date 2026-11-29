"""Compare a matched hard-negative control to catalog-matched audio retrieval negatives."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

from adapt_neural_retrieval import sampled_ids, seed_matrix
from tail_ceiling import load
from train_xmodal_audio_retrieval import DEV, FIT, VAL, MaskedRetriever, catalog, objective, search


SEED = 20267
RESERVE = np.arange(65_000, 70_000)
EVAL_ROWS = np.r_[DEV, RESERVE, VAL]
ARMS = ("hard", "mixed")
VIEWS = ("joint", "audio_raw", "audio_prior")
SOURCE = "https://research.google/pubs/mixed-negative-sampling-for-learning-two-tower-neural-networks-in-recommendations/"


class ShrunkRetriever(MaskedRetriever):
    def __init__(self, collab_width, audio_width):
        super().__init__(collab_width, audio_width)
        self.popularity = nn.Embedding(6, 1)
        nn.init.constant_(self.popularity.weight, float(np.log(.18 / (.70 - .18))))

    def popularity_strength(self, scenario):
        return .70 * self.popularity(scenario).squeeze(1).sigmoid()


def mixed_pool(rows, masks, hard, popularity, random):
    count = len(popularity)
    # Batched sampling shares the CDF without rebuilding it for every playlist.
    popular = random.choice(count, size=(len(rows), 46), p=popularity).astype(np.int32)
    uniform = random.integers(0, count, size=(len(rows), 46), dtype=np.int32)
    mixed = np.full_like(hard, -1)
    totals = np.zeros(4, dtype=np.int64)
    for i, row in enumerate(rows):
        h_lo, h_hi = masks["hid_ptr"][row:row + 2]
        a_lo, a_hi = masks["seed_ptr"][row:row + 2]
        excluded = set(np.r_[masks["hid_idx"][h_lo:h_hi], masks["seed_idx"][a_lo:a_hi]].tolist())
        selected = []
        for source, (values, width) in enumerate(((hard[i], 50), (popular[i], 25), (uniform[i], 25), (hard[i], 100))):
            accepted = 0
            for item in map(int, values):
                if item >= 0 and item not in excluded:
                    excluded.add(item)
                    selected.append(item)
                    accepted += 1
                    if accepted == width or len(selected) == hard.shape[1]:
                        break
            totals[source] += accepted
            if len(selected) == hard.shape[1]:
                break
        mixed[i, :len(selected)] = selected
    return mixed, totals


def train_arm(args, arm, fit, masks, native, gallery, seeds, queries, scenarios, scale, prior, mass):
    started = monotonic()
    device = gallery[0].device
    torch.manual_seed(SEED)
    model = ShrunkRetriever(gallery[0].shape[1], gallery[2].shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00055, weight_decay=.025)
    fitting = torch.as_tensor(fit, device=device)
    random = np.random.default_rng(SEED + 91)
    broad_random = np.random.default_rng(SEED + 92)
    history = []
    for epoch in range(1, args.epochs + 1):
        positive, negative = sampled_ids(fit, masks, native, 12, 100, random)
        if arm == "mixed":
            negative, counts = mixed_pool(fit, masks, negative, mass, broad_random)
        else:
            counts = np.asarray([int((negative >= 0).sum()), 0, 0, 0])
        ids = torch.as_tensor(np.column_stack((positive, negative)), device=device)
        model.train()
        losses = torch.zeros((), device=device)
        for batch in torch.randperm(len(fit), device=device).split(args.train_batch):
            rows = fitting[batch]
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model, queries[rows], seeds[rows], scenarios[rows], ids[batch], scale[rows], gallery, popularity=prior)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            losses += loss.detach()
        loss = float(losses) / int(np.ceil(len(fit) / args.train_batch))
        print(f"{arm} epoch {epoch} | objective {loss:.5f} | negatives {counts.tolist()} | {monotonic() - started:.1f}s", flush=True)
        history.append({"loss": loss, "negative_sources": counts.tolist()})
    model.eval()
    weights = model.popularity_strength(torch.arange(6, device=device)).detach().cpu().tolist()
    return model, {"last_prior_coefficients": weights, "epochs": history, "seconds": monotonic() - started}


def run(args):
    start = monotonic()
    device = torch.device("cuda")
    if torch.cuda.mem_get_info(device)[0] < args.min_free_gib * 1024 ** 3:
        raise RuntimeError("Insufficient free A100 memory to run the matched audio trials safely.")
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=True)
    root = args.root
    gallery = catalog(root, device)
    with load(root, "proc/holdout.npz") as archive:
        masks = {k: archive[k] for k in ("hid_ptr", "hid_idx", "seed_ptr", "seed_idx", "scenario")}
    with load(root, "feat/item_stats.npz") as archive:
        train_count = archive["cnt"]
    if len(train_count) != len(gallery[0]) or np.any(train_count < 0):
        raise ValueError("Training popularity counts disagree with the gallery.")
    mass = train_count.astype(np.float64) ** .75
    mass /= mass.sum()
    prior = torch.as_tensor(np.clip(np.log1p(train_count) / np.log1p(500), 0, 1.3).astype(np.float32), device=device)
    q = torch.as_tensor(np.load(root / "nn/out_v2/q_holdout.npy", allow_pickle=False), device=device)
    seeds = torch.as_tensor(seed_matrix(np.arange(110_000), masks["seed_ptr"], masks["seed_idx"]), device=device)
    scenarios = torch.as_tensor(masks["scenario"], dtype=torch.int64, device=device)
    native = load(root, "nn/out_v2/holdout_ix.npy")
    scores = load(root, "nn/out_v2/holdout_sc.npy")
    scale = torch.as_tensor(np.nan_to_num(scores[:, 0] - scores[:, 49], nan=1.).clip(.35, 40).astype(np.float32), device=device)
    if len(q) != len(seeds) or native.shape != scores.shape or len(native) != len(q):
        raise ValueError("B+C queries, masks and shortlist disagree.")
    fit = np.sort(np.random.default_rng(SEED).choice(FIT, args.fit, replace=False))
    arms = ARMS if args.arm == "both" else (args.arm,)
    print(f"Prepared {len(fit):,} matched masks and {len(prior):,} catalog tracks | {monotonic() - start:.1f}s", flush=True)
    for arm in arms:
        destination = args.output / arm
        destination.mkdir(parents=False, exist_ok=False)
        model, diagnostics = train_arm(args, arm, fit, masks, native, gallery, seeds, q, scenarios, scale, prior, mass)
        torch.save({"state": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
                    "arm": arm, "seed": SEED, "fit_playlists": len(fit), "prior": "log1p counts clipped, bounded scenario strength"},
                   destination / "model.pt")
        archive = {"rows": EVAL_ROWS}
        for mode in VIEWS:
            ids, values = search(model, q[EVAL_ROWS], scenarios[EVAL_ROWS], seeds[EVAL_ROWS], scale[EVAL_ROWS], gallery,
                                 "joint" if mode == "joint" else "audio_view", args.width, args.query_batch,
                                 popularity=prior if mode == "audio_prior" else None)
            archive[mode + "_ids"], archive[mode + "_scores"] = ids, values
            print(f"{arm} {mode} exact catalog search | {monotonic() - start:.1f}s", flush=True)
        np.savez_compressed(destination / "candidates.npz", **archive)
        report = {"arm": arm, "source_paper": SOURCE, "fixed_fit_seed": SEED, "fit_playlists": len(fit),
                  "fit_windows": [[10000, 50000], [80000, 110000]], "negative_order": ["hard", "popularity", "uniform", "hard_fallback"],
                  "candidate_modes": VIEWS, "width": args.width, **diagnostics}
        (destination / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        del model, archive


def test_search(args):
    device = torch.device("cuda")
    if torch.cuda.mem_get_info(device)[0] < args.min_free_gib * 1024 ** 3:
        raise RuntimeError("Insufficient free A100 memory to render the qualified test candidates safely.")
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    rows = np.arange(7000)
    with np.load(args.test_heads, allow_pickle=False) as archive:
        if not np.array_equal(rows, archive["rows"]):
            raise ValueError("Read the official seven thousand test heads in their frozen row order.")
        seeds = torch.as_tensor(seed_matrix(rows, archive["seed_ptr"], archive["seed_idx"]), device=device)
        scenarios = torch.as_tensor(archive["scenario"], device=device, dtype=torch.long)
    with load(args.root, "feat/item_stats.npz") as archive:
        count = archive["cnt"]
    prior = torch.as_tensor(np.clip(np.log1p(count) / np.log1p(500), 0, 1.3).astype(np.float32), device=device)
    gallery = catalog(args.root, device)
    q = torch.as_tensor(np.load(args.root / "nn/out_v2/q_test.npy", allow_pickle=False), device=device)
    base = load(args.root, "nn/out_v2/test_sc.npy")
    scale = torch.as_tensor(np.nan_to_num(base[:, 0] - base[:, 49], nan=1.).clip(.35, 40).astype(np.float32), device=device)
    if not (len(q) == len(base) == len(seeds) == len(rows) and len(prior) == len(gallery[0])):
        raise ValueError("Official test retrieval inputs are misaligned.")
    for arm in ARMS:
        destination = args.output / arm
        data = torch.load(destination / "model.pt", map_location="cpu", weights_only=True)
        if data["arm"] != arm:
            raise ValueError("Qualified test model belongs to the wrong training arm.")
        model = ShrunkRetriever(gallery[0].shape[1], gallery[2].shape[1]).to(device)
        model.load_state_dict(data["state"])
        model.eval()
        result = {"rows": rows}
        for view in VIEWS:
            ids, scores = search(model, q, scenarios, seeds, scale, gallery, "joint" if view == "joint" else "audio_view",
                                 args.width, args.query_batch, popularity=prior if view == "audio_prior" else None)
            result[view + "_ids"], result[view + "_scores"] = ids, scores
        np.savez_compressed(destination / "test_candidates.npz", **result)
        print(f"Rendered official candidates for {arm}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--test-heads", type=Path, help="Render official test candidates from the existing matched weights.")
    parser.add_argument("--arm", choices=("both", *ARMS), default="both")
    parser.add_argument("--fit", type=int, default=45_000)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--train-batch", type=int, default=240)
    parser.add_argument("--query-batch", type=int, default=180)
    parser.add_argument("--width", type=int, default=180)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--min-free-gib", type=float, default=45.)
    args = parser.parse_args()
    if not (1 <= args.fit <= len(FIT) and min(args.epochs, args.train_batch, args.query_batch) > 0 and 120 <= args.width <= 500):
        parser.error("Select valid batch sizes, fit size and candidate width.")
    if args.test_heads:
        test_search(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
