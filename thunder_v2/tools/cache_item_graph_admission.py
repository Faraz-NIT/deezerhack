"""Rebuild exact item-encoder galleries from the frozen contrastive checkpoint."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from entity_collaboration_ranker import Panel
from poisson_playlist_graph import PANELS
from train_sampled_item_graph import ARMS, DIM, SampledEncoder, gallery, render


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    if torch.cuda.mem_get_info(device)[0] < 8 * 1024 ** 3:
        raise RuntimeError("The shared A100 needs at least 8 GiB free before graph gallery replay.")
    with np.load(args.weights / "topology.npz", allow_pickle=False) as stored:
        tracks, neighbors, shuffle = (stored[k] for k in ("track_ids", "neighbors", "shuffle"))
    study = json.loads((args.weights / "study" / "metrics.json").read_text())
    for name, checksum in study["asset_sha256"].items():
        if digest(args.weights / name) != checksum:
            raise ValueError(f"The frozen {name} checkpoint no longer matches the verified training run.")
    if digest(args.spectral) != study["training"]["spectral_sha256"]:
        raise ValueError("The previous trial used a different spectral input table.")
    with np.load(args.spectral, allow_pickle=False) as source:
        if not np.array_equal(source["track_ids"], tracks):
            raise ValueError("The topology and spectral checkpoint use different track vocabularies.")
        features = .5 * F.normalize(torch.as_tensor(source["basis"][:, :DIM].copy(), device=device), dim=1)
        degree = torch.as_tensor(source["sqrt_degree"] ** 2, device=device)
    graphs = (torch.as_tensor(neighbors, device=device), None, torch.as_tensor(neighbors[shuffle], device=device))
    arrays = []
    for arm, topology in zip(ARMS, graphs, strict=True):
        model = SampledEncoder(features).to(device)
        model.load_state_dict(torch.load(args.weights / f"{arm}.pt", map_location=device, weights_only=True))
        arrays.append(gallery(model.eval(), topology, degree))
    args.output.mkdir(parents=True, exist_ok=True)
    stage = args.output / "gallery.part.npz"
    np.savez(stage, ids=tracks, vectors=torch.stack(arrays).cpu().numpy(), sources=np.asarray(ARMS))
    stage.replace(args.output / "gallery.npz")
    if args.test:
        panel = Panel(args.test, PANELS["test"], labelled=False)
        mapping = np.full(max(int(panel.frozen.max()), int(tracks.max())) + 1, -1, dtype=np.int32)
        if any(len(s) and s.max() >= len(mapping) for s in panel.seeds):
            mapping = np.pad(mapping, (0, max(int(s.max()) for s in panel.seeds if len(s)) - len(mapping) + 1), constant_values=-1)
        mapping[tracks] = np.arange(len(tracks), dtype=np.int32)
        ids, projection, support = render(panel, arrays, tracks, mapping, degree)
        stage = args.output / "test.part.npz"
        np.savez_compressed(stage, rows=panel.raw["rows"], heads=panel.frozen, ids=ids, projection=projection, support=support, sources=np.asarray(ARMS))
        stage.replace(args.output / "test.npz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "spectral", "output", "test"):
        parser.add_argument("--" + name, type=Path, required=name != "test")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
