"""Fit an item neighborhood encoder with disjoint donor and contrastive playlists."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

from entity_collaboration_ranker import Catalog, Panel
from poisson_playlist_graph import PANELS, TOP, padded
from spectral_playlist_graph import CATALOG, interactions


ARMS = ("graph", "self_only", "shuffled_graph")
DIM = 64
NEIGHBORS = 12
SV_INPUT = 64
MODEL_SEED = 24017
SPLIT_SEED = 533031
GPU_CAP = 12 * 1024 ** 3


def donor_split(csr, degree):
    rng = np.random.default_rng(SPLIT_SEED)
    viable = np.flatnonzero(np.diff(csr.indptr) >= 2)
    chosen = rng.permutation(viable)
    split = int(.85 * len(chosen))
    walk_users, loss_users = np.sort(chosen[:split]), np.sort(chosen[split:])
    walk = csr[walk_users]
    reverse = walk.tocsc()
    reverse_counts = np.diff(reverse.indptr)
    walk_lengths = np.diff(walk.indptr)
    topology = np.empty((len(degree), NEIGHBORS), dtype=np.int32)
    for lo in range(0, len(topology), 8192):
        hi = min(lo + 8192, len(topology))
        item = np.arange(lo, hi, dtype=np.int32)[:, None]
        count = reverse_counts[lo:hi, None]
        offsets = reverse.indptr[lo:hi, None] + (rng.random((hi - lo, NEIGHBORS)) * count).astype(np.int64)
        rows = reverse.indices[np.minimum(offsets, reverse.nnz - 1)]
        length = walk_lengths[rows]
        visits = walk.indptr[rows] + (rng.random(rows.shape) * length).astype(np.int64)
        peers = walk.indices[visits]
        # The item itself has its own residual branch. Skip self routes by stepping within the donor.
        visits = walk.indptr[rows] + ((visits - walk.indptr[rows] + 1) % length)
        peers = np.where(peers == item, walk.indices[visits], peers)
        topology[lo:hi] = np.where(count > 0, peers, -1)
    loss = csr[loss_users]
    # Row permutation within degree bands controls for hub frequency and preserves sampled neighborhoods.
    perm = np.arange(len(degree), dtype=np.int32)
    groups = np.floor(8 * np.log2(degree)).astype(np.int32)
    for band in np.unique(groups):
        slots = np.flatnonzero(groups == band)
        perm[slots] = rng.permutation(slots)
    audit = {"walk_donors":len(walk_users), "loss_donors":len(loss_users), "walk_edges":walk.nnz,
             "loss_edges":loss.nnz, "seed":SPLIT_SEED, "neighbors_per_item":NEIGHBORS,
             "graph_supported_items":int(np.any(topology >= 0, axis=1).sum()),
             "shuffled_items":int(np.count_nonzero(perm != np.arange(len(perm))))}
    return topology, perm, loss, audit


class SampledEncoder(nn.Module):
    def __init__(self, intrinsic):
        super().__init__()
        self.register_buffer("intrinsic", intrinsic, persistent=False)
        self.track = nn.Embedding(len(intrinsic), DIM, sparse=True)
        nn.init.normal_(self.track.weight, std=.035)
        self.message = nn.Sequential(nn.Linear(DIM, DIM), nn.GELU())
        self.update = nn.Sequential(nn.Linear(2 * DIM, DIM), nn.LayerNorm(DIM), nn.GELU(), nn.Linear(DIM, DIM))

    def features(self, ids):
        return self.track(ids) + self.intrinsic[ids]

    def forward(self, ids, topology, degree):
        own = self.features(ids)
        if topology is None:
            pooled = self.message(own)
        else:
            neighbors = topology[ids]
            keep = neighbors >= 0
            peers = neighbors.clamp_min(0).long()
            weights = degree[peers].pow(-.25) * keep
            messages = self.message(self.features(peers))
            pooled = (messages * weights.unsqueeze(2)).sum(1) / weights.sum(1, keepdim=True).clamp_min(1e-6)
            pooled = torch.where(keep.any(1, keepdim=True), pooled, self.message(own))
        return F.normalize(own + self.update(torch.cat((own, pooled), dim=1)), dim=1)


def fit(intrinsic, topology, degree, loss, steps, batch, device):
    torch.manual_seed(MODEL_SEED)
    model = SampledEncoder(intrinsic).to(device)
    dense = torch.optim.AdamW([p for k, p in model.named_parameters() if k != "track.weight"], lr=.001)
    sparse = torch.optim.SparseAdam(model.track.parameters(), lr=.025)
    rows = torch.as_tensor(loss.indptr, device=device, dtype=torch.long)
    items = torch.as_tensor(loss.indices, device=device, dtype=torch.long)
    lengths = rows[1:] - rows[:-1]
    random = torch.Generator(device=device).manual_seed(MODEL_SEED + 4)
    slots = torch.arange(batch, device=device)
    trace = []
    for step in range(steps):
        playlists = torch.randint(len(lengths), (batch,), generator=random, device=device)
        count = lengths[playlists]
        a = (torch.rand(batch, generator=random, device=device) * count).long()
        b = (torch.rand(batch, generator=random, device=device) * (count - 1)).long()
        b += b >= a
        source, target = items[rows[playlists] + a], items[rows[playlists] + b]
        u, v = model(torch.cat((source, target)), topology, degree).chunk(2)
        tuple_scores = u @ v.T * 12.
        direct_duplicates = (target[:, None] == target[None, :]) | (source[:, None] == target[None, :])
        inverse_duplicates = (source[:, None] == source[None, :]) | (target[:, None] == source[None, :])
        direct_duplicates.fill_diagonal_(False)
        inverse_duplicates.fill_diagonal_(False)
        direct = tuple_scores - .5 * degree[target].log()[None, :]
        reverse = tuple_scores.T - .5 * degree[source].log()[None, :]
        cross = .5 * (F.cross_entropy(direct.masked_fill(direct_duplicates, -torch.inf), slots)
                      + F.cross_entropy(reverse.masked_fill(inverse_duplicates, -torch.inf), slots))
        dense.zero_grad(set_to_none=True)
        sparse.zero_grad(set_to_none=True)
        cross.backward()
        dense.step()
        sparse.step()
        if step == 0 or (step + 1) % 200 == 0 or step + 1 == steps:
            trace.append({"step":step+1, "same_playlist_nce":float(cross.detach())})
    return model.eval(), trace


@torch.inference_mode()
def gallery(model, topology, degree):
    return torch.cat([model(ids, topology, degree) for ids in torch.arange(len(degree), device=degree.device).split(4096)]).contiguous()


@torch.inference_mode()
def render(panel, embeddings, vocabulary, mapping, degree):
    device = degree.device
    candidate = np.full((len(ARMS), len(panel.frozen), TOP), -1, dtype=np.int32)
    features = np.zeros((len(ARMS), *panel.frozen.shape), dtype=np.float32)
    support = np.zeros(len(panel.frozen), dtype=np.int32)
    for lo in range(0, len(panel.frozen), 96):
        hi = min(len(panel.frozen), lo + 96)
        seeds, lengths = padded(panel.seeds[lo:hi], mapping, device)
        support[lo:hi] = lengths
        keep = seeds >= 0
        where = torch.arange(hi - lo, device=device)[:, None].expand_as(seeds)
        on_head = mapping[panel.frozen[lo:hi].clip(min=0)]
        eligible = (on_head >= 0) & (panel.frozen[lo:hi] >= 0)
        index = torch.as_tensor(on_head.clip(min=0), device=device, dtype=torch.long)
        for arm, vectors in enumerate(embeddings):
            query = F.normalize((vectors[seeds.clamp_min(0)] * keep[:, :, None]).sum(1), dim=1)
            scores = query @ vectors.T
            value = scores.gather(1, index).clamp_min(0).cpu().numpy()
            features[arm, lo:hi] = np.where(eligible & (lengths > 0)[:, None], value, 0)
            scores[where[keep], seeds[keep]] = -torch.inf
            score, track = scores.topk(TOP, dim=1)
            candidate[arm, lo:hi] = np.where((score.cpu().numpy() > 0) & (lengths > 0)[:, None],
                                            vocabulary[track.cpu().numpy()], -1)
    return candidate, features, support


def run(args):
    start = monotonic()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    if torch.cuda.mem_get_info(device)[0] < 18 * 1024 ** 3:
        raise RuntimeError("The shared A100 needs at least 18 GiB free before sampled graph work.")
    torch.cuda.reset_peak_memory_stats()
    catalog = Catalog(args.root)
    if len(catalog.keep) - int(catalog.keep.sum()) != 110_000:
        raise ValueError("The full held-out alias set was not excluded.")
    limit = pq.ParquetFile(args.root / "proc/track_text.parquet").metadata.num_rows
    csr, vocabulary, mapping, sqrt_degree, audit = interactions(catalog, limit, CATALOG)
    with np.load(args.spectral, allow_pickle=False) as base:
        if not np.array_equal(base["track_ids"], vocabulary) or not np.array_equal(base["sqrt_degree"], sqrt_degree):
            raise ValueError("Expected the frozen normalized spectral vocabulary and train donor mask.")
        intrinsic = .5 * F.normalize(torch.as_tensor(base["basis"][:, :SV_INPUT].copy(), device=device), dim=1)
    degree = torch.as_tensor(sqrt_degree ** 2, device=device)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.weights:
        with np.load(args.weights / "topology.npz", allow_pickle=False) as saved:
            if not np.array_equal(saved["track_ids"], vocabulary):
                raise ValueError("The graph checkpoint uses another vocabulary.")
            topology, perm = saved["neighbors"], saved["shuffle"]
        recipe = json.loads((args.weights / "recipe.json").read_text())
        split, training = recipe["donor_split"], recipe["training"]
    else:
        topology, perm, loss, split = donor_split(csr, sqrt_degree ** 2)
        print(f"Prepared sparse donor graph from {audit['binary_edges']:,} edges; {split}", flush=True)
        np.savez_compressed(args.output / "topology.npz", track_ids=vocabulary, neighbors=topology, shuffle=perm)
        training = {}
    del csr
    graphs = (torch.as_tensor(topology, device=device), None, torch.as_tensor(topology[perm], device=device))
    vectors = []
    for name, graph in zip(ARMS, graphs, strict=True):
        if args.weights:
            model = SampledEncoder(intrinsic).to(device)
            model.load_state_dict(torch.load(args.weights / f"{name}.pt", map_location=device, weights_only=True))
            model.eval()
        else:
            model, trace = fit(intrinsic, graph, degree, loss, args.steps, args.batch, device)
            training[name] = trace
            stage = args.output / f"{name}.part.pt"
            torch.save(model.state_dict(), stage)
            stage.replace(args.output / f"{name}.pt")
            print(f"Completed {name} after {monotonic() - start:.1f}s, loss {trace[0]['same_playlist_nce']:.4f} to {trace[-1]['same_playlist_nce']:.4f}", flush=True)
        vectors.append(gallery(model, graph, degree))
    for stem in args.panels:
        path = args.reserve if stem == "reserve_65000_70000" and args.reserve else args.heads / f"{stem}.npz"
        panel = Panel(path, PANELS[stem], labelled=stem != "test")
        candidate, features, support = render(panel, vectors, vocabulary, mapping, degree)
        if not np.isfinite(features).all() or np.any(candidate >= limit):
            raise ValueError("An output contains an invalid score or recording ID.")
        stage = args.output / f"{stem}.part.npz"
        np.savez_compressed(stage, rows=panel.raw["rows"], heads=panel.frozen, ids=candidate, projection=features,
                            support=support, sources=np.asarray(ARMS))
        stage.replace(args.output / f"{stem}.npz")
        print(f"Rendered {stem} after {monotonic() - start:.1f}s", flush=True)
    with args.spectral.open("rb") as handle:
        spectral_sha = file_digest(handle, "sha256").hexdigest()
    peak = torch.cuda.max_memory_allocated()
    if peak >= GPU_CAP:
        raise ValueError("The sampled graph run exceeded its 12 GiB allocation ceiling.")
    report = {"graph":audit, "donor_split":split, "spectral_sha256":spectral_sha, "training":training,
              "training_seed":MODEL_SEED, "steps":args.steps, "batch":args.batch, "heldout_donor_aliases":110_000,
              "gpu_peak_bytes":peak, "seconds":monotonic() - start}
    (args.output / "recipe.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    for name in ("heads", "spectral", "reserve", "output", "weights"):
        p.add_argument("--" + name, type=Path, required=name in ("heads", "spectral", "output"))
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--panels", choices=tuple(PANELS), nargs="+", default=("development_60000_65000", "validation", "reserve_65000_70000"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
