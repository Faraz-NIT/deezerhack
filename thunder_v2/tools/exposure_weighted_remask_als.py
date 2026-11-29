"""Fit exposure-aware implicit ALS, then fold visible remasked seeds into frozen factors."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from entity_collaboration_ranker import Catalog
from poisson_playlist_graph import padded
from remask_recall_benchmark import CATALOG
from spectral_playlist_graph import interactions


ARMS = ("exposure_als", "archived_wrmf", "spectral")
WIDTH = 1_048_576
RANK = 48
ALPHA = 160.
REG = 1.5
EPOCHS = 5
SEED = 66183
DEPTH = 96
BATCH = 64


def load(path):
    with np.load(path, allow_pickle=False) as file:
        return {key:file[key] for key in file.files}


class Compressed:
    def __init__(self, csr, device):
        self.ptr = torch.as_tensor(csr.indptr, device=device, dtype=torch.long)
        self.ids = torch.as_tensor(csr.indices, device=device, dtype=torch.int32)
        lengths = np.diff(csr.indptr)
        self.order = np.argsort(-lengths, kind="stable").astype(np.int32)
        self.lengths = lengths[self.order]


def solve(system, rhs):
    chol, status = torch.linalg.cholesky_ex(system)
    return torch.cholesky_solve(rhs.unsqueeze(-1), chol).squeeze(-1), status


@torch.inference_mode()
def update(index, factors, missing, donor, *, users):
    device = factors.device
    rank = factors.shape[1]
    output = torch.zeros((len(index.order), rank), device=device)
    eye = torch.eye(rank, device=device)
    gram = factors.T @ (factors * missing[:, None]) if users else factors.T @ factors
    order = torch.as_tensor(index.order, device=device)
    failures = torch.zeros((), dtype=torch.int32, device=device)
    i = 0
    while i < len(order) and index.lengths[i]:
        longest = int(index.lengths[i])
        n = max(1, min(8192, 520_000 // longest, len(order)-i))
        rows = order[i:i+n].long()
        step = torch.arange(longest, device=device)
        slot = index.ptr[rows, None] + step
        mask = slot < index.ptr[rows + 1, None]
        other = index.ids[slot.clamp(max=len(index.ids)-1)].long()
        values = factors[other]
        if users:
            bonus = (ALPHA * donor[rows])[:, None].expand_as(mask)
            target = (missing[other] + bonus) * mask
            system = (gram + REG * eye).expand(n, rank, rank)
        else:
            bonus = ALPHA * donor[other]
            target = (missing[rows, None] + bonus) * mask
            system = missing[rows, None, None] * gram + REG * eye
        weighted = values * torch.sqrt(bonus * mask).unsqueeze(-1)
        system = torch.baddbmm(system, weighted.transpose(1, 2), weighted)
        rhs = (values * target.unsqueeze(-1)).sum(1)
        settled, errors = solve(system, rhs)
        output[rows] = settled
        failures += torch.count_nonzero(errors)
        i += n
    if int(failures) or not torch.isfinite(output).all():
        raise ValueError("The weighted normal equations lost positive definiteness or numerical finiteness.")
    return output


@torch.inference_mode()
def training_loss(X, Y, u_src, i_src, edges, missing, donor):
    score = (X[u_src] * Y[i_src]).sum(1)
    base = missing[i_src]
    actual_weight = base + ALPHA * donor[u_src]
    observed = ((1-score).square() * actual_weight - base * score.square()).mean()
    normalizer = ((X.T @ X) * (Y.T @ (missing[:, None] * Y))).sum()
    ridge = REG * (X.square().sum() + Y.square().sum())
    return float(observed + (normalizer + ridge) / edges)


@torch.inference_mode()
def train(csr, device):
    rng = np.random.default_rng(SEED)
    lengths = np.diff(csr.indptr)
    degree = np.bincount(csr.indices, minlength=csr.shape[1]).astype(np.float32)
    typical = float(np.median(lengths[lengths > 0]))
    sampling = rng.choice(csr.nnz, 262144, replace=False)
    u_src = torch.as_tensor(np.searchsorted(csr.indptr, sampling, side="right")-1, device=device)
    i_src = torch.as_tensor(csr.indices[sampling], device=device)
    miss = np.clip((degree / np.median(degree)) ** .35, .25, 7.)
    miss /= miss.mean()
    missing = torch.as_tensor(miss, device=device)
    donor = torch.as_tensor(np.clip(((typical + 5)/(lengths+5)) ** .60, .3, 2.5), device=device, dtype=torch.float32)
    user_graph = Compressed(csr, device)
    item_graph = Compressed(csr.T.tocsr(), device)
    gen = torch.Generator(device=device).manual_seed(SEED)
    Y = .012 * torch.randn((csr.shape[1], RANK), generator=gen, device=device)
    trace = []
    for stage in range(EPOCHS):
        start = monotonic()
        X = update(user_graph, Y, missing, donor, users=True)
        Y = update(item_graph, X, missing, donor, users=False)
        estimate = training_loss(X, Y, u_src, i_src, csr.nnz, missing, donor)
        trace.append({"epoch":stage+1, "observed_correction_sample_training_objective_per_edge":estimate, "seconds":monotonic()-start})
        print(f"ALS epoch {stage+1}/{EPOCHS}, estimated objective {estimate:.4f}, {monotonic()-start:.1f}s", flush=True)
    return Y, missing, typical, trace


@torch.inference_mode()
def query_factors(seeds, factors, missing, typical, alpha, regularization):
    degree = (seeds >= 0).sum(1)
    factors = factors.float()
    present = seeds >= 0
    ids = seeds.clamp_min(0)
    base = (factors.T @ (factors * missing[:, None])) + regularization*torch.eye(factors.shape[1], device=factors.device)
    profiles = []
    for sl in range(0, len(ids), 640):
        s = slice(sl, sl+640)
        y = factors[ids[s]]
        bonus = torch.full((len(y), 1), alpha, device=factors.device)
        if typical:
            bonus *= (((typical + 5)/(degree[s, None]+5)) ** .60).clamp(.3, 2.5)
        correction = bonus * present[s]
        weighted = y * correction.sqrt().unsqueeze(-1)
        system = torch.baddbmm(base.expand(len(y), -1, -1), weighted.transpose(1, 2), weighted)
        rhs = (y * (present[s] * (missing[ids[s]]+bonus)).unsqueeze(-1)).sum(1)
        fitted, status = solve(system, rhs)
        if int(status.count_nonzero()):
            raise ValueError("Query fold-in did not solve its positive-definite equations.")
        profiles.append(fitted)
    return torch.cat(profiles)


@torch.inference_mode()
def render(data, native, vocabulary, factors, missing, typical=0., alpha=1000., regularization=1., degree=None):
    device = factors.device
    mapping = np.full(CATALOG, -1, dtype=np.int32)
    mapping[vocabulary] = np.arange(len(vocabulary), dtype=np.int32)
    # Membership evidence uses only visible seeds. The roster's hidden arrays are never accessed here.
    seeds, support = padded([s[(s>=0)&(s<CATALOG)] for s in data["seeds"]], mapping, device)
    if degree is None:
        query = query_factors(seeds, factors, missing, typical, alpha, regularization)
    else:
        selected = seeds.clamp_min(0)
        query = ((factors[selected] / degree[selected, None]) * (seeds >= 0)[:, :, None]).sum(1)
        factors = factors * degree[:, None]
    gpu_items = factors.half().contiguous()
    ref = torch.as_tensor(mapping[native], device=device, dtype=torch.long)
    candidate = np.full((len(ref), DEPTH), -1, dtype=np.int32)
    weight = np.zeros(candidate.shape, dtype=np.float32)
    projection = np.full(native.shape, np.nan, dtype=np.float32)
    query = query.half().contiguous()
    use = np.flatnonzero(support > 0)
    for k in range(0, len(use), BATCH):
        rows = use[k:k+BATCH]
        related = (query[rows] @ gpu_items.T).float()
        n = ref[rows]
        score = related.gather(1,n.clamp_min(0)).cpu().numpy()
        projection[rows] = np.where(n.cpu().numpy() >= 0, score, np.nan)
        # Mask every existing native candidate and every visible seed before exact novel search.
        r = torch.arange(len(rows), device=device)[:, None]
        for blocked in (n, seeds[rows]):
            rr = r.expand_as(blocked)
            valid = blocked >= 0
            related[rr[valid], blocked[valid]] = -torch.inf
        off = related.topk(DEPTH, dim=1)
        amount, found = off.values.cpu().numpy(), off.indices.cpu().numpy()
        legitimate = np.isfinite(amount) & (amount > 0)
        candidate[rows], weight[rows] = np.where(legitimate, vocabulary[found], -1), np.where(legitimate, amount, 0.)
    return candidate, weight, projection, support


def run(args):
    start = monotonic()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda")
    if torch.cuda.mem_get_info(device)[0] < 24 * 1024 ** 3:
        raise RuntimeError("Require 24 GiB free on the shared A100 for the exact weighted factorization.")
    torch.cuda.reset_peak_memory_stats()
    p = load(args.fresh / "panels.npz")
    native = load(args.fresh / "native.npz")["ids"]
    if native.shape != (14700,400) or native.min() < 0 or native.max() >= CATALOG:
        raise ValueError("Remasked native candidate inputs differ from the frozen roster or metadata catalog.")
    catalog = Catalog(args.root)
    if len(catalog.keep)-int(catalog.keep.sum()) != 110000 or np.any(catalog.keep[p["aliases"]] != 0):
        raise ValueError("One or more evaluation source playlists was not withheld from the train-only factors.")
    args.output.mkdir(parents=True, exist_ok=False)
    csr, vocab, _, _, report = interactions(catalog, CATALOG, WIDTH)
    print(f"ALS fit on {csr.nnz:,} binary observed edges, {len(vocab):,} metadata tracks, {len(catalog.keep)-110000:,} raw train donors", flush=True)
    items, miss, typical, trace = train(csr, device)
    np.savez(args.output / "model.npz", factors=items.cpu().numpy(), track_ids=vocab, missing_weight=miss.cpu().numpy(),
             median_donor_length=typical, alpha=ALPHA, regularization=REG)
    del csr, catalog
    out = [render(p, native, vocab, items, miss, typical=typical, alpha=ALPHA, regularization=REG)]
    del items, miss
    print(f"Rendered train-only exposure factors in {monotonic()-start:.1f}s", flush=True)
    old = np.load(args.root / "seq/wrmf_vocab.npy", mmap_mode="r")
    legal = old < CATALOG
    mem = np.load(args.root / "seq/wrmf_Y.npy", mmap_mode="r")
    old_items = torch.empty((int(legal.sum()), mem.shape[1]), device=device)
    for lo in range(0, len(old), 65536):
        hi = min(len(old), lo+65536)
        n = int(legal[:lo].sum())
        block = torch.as_tensor(mem[lo:hi][legal[lo:hi]], device=device)
        old_items[n:n+len(block)] = block
    out.append(render(p, native, old[legal], old_items, torch.ones(len(old_items),device=device)))
    del old_items
    print(f"Rendered archived WRMF in {monotonic()-start:.1f}s", flush=True)
    spectral = load(args.spectral)
    s, degree = (torch.as_tensor(spectral[x], device=device) for x in ("basis","sqrt_degree"))
    out.append(render(p, native, spectral["track_ids"], s, None, degree=degree))
    peak = torch.cuda.max_memory_allocated()
    if peak > 12 * 1024 ** 3:
        raise ValueError("The proposed workload exceeded its bounded twelve-GiB memory allocation.")
    keys = ("ids", "scores", "on_native", "support")
    np.savez_compressed(args.output / "proposals.npz", rows=p["rows"], names=np.asarray(ARMS),
                        **{key:np.stack(v) for key,v in zip(keys,zip(*out,strict=True),strict=True)})
    recipe = {"training":report, "all_heldout_aliases_excluded":110000, "item_count":WIDTH, "rank":RANK, "epochs":EPOCHS,
              "observed_bonus":ALPHA, "regularization":REG, "missing_exposure_power":.35, "donor_exponent":.60,
              "degrees_from":"distinct raw train-only playlist occurrence among eligible tracks",
              "initialization_seed":SEED, "objective_note":"Exact alternating normal equations. Stochastic diagnostic uses fixed sampled observed correction and exact missing/regularizer terms.",
              "trace":trace, "archive_control_items":int(legal.sum()), "spectral_control_items":len(s), "proposal_depth":DEPTH,
              "gpu_peak_bytes":peak, "seconds":monotonic()-start}
    (args.output / "recipe.json").write_text(json.dumps(recipe,indent=2)+"\n",encoding="utf-8")
    print(f"Saved all remasked matched source proposals in {monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home()/"dz")
    for key in ("fresh", "spectral", "output"):
        p.add_argument("--"+key,type=Path,required=True)
    run(p.parse_args())
