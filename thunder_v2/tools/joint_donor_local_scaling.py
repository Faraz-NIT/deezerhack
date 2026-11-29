"""Retrieve raw donor playlists jointly by visible set and lexical title with local scaling."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import HashingVectorizer
import torch
from torch.nn import functional as F

from entity_collaboration_ranker import Catalog, Panel
from poisson_playlist_graph import PANELS, padded
from spectral_playlist_graph import CATALOG, interactions, sparse_csr


ARMS = ("locally_scaled", "ordinary", "shuffled_scale")
MODAL = ((.72, .28), (1., 0.), (0., 1.))
SET_WIDTH = 96
TITLE_WIDTH = 128
HASH_SIZE = 32_768
REFERENCE = 8192
RADIUS = 12
DONORS = 64
PROPOSALS = 160
SEED = 77142
GPU_GUARD = 24 * 1024 ** 3


def lexical(text):
    return HashingVectorizer(analyzer="char_wb", ngram_range=(2, 4), n_features=HASH_SIZE, alternate_sign=False,
                             norm=None, binary=True, dtype=np.float32, strip_accents="unicode").transform(text).tocsr()


def title_vectors(matrix, idf, projection, torch_device):
    matrix.data *= idf[matrix.indices]
    matrix.sort_indices()
    return F.normalize(torch.sparse.mm(sparse_csr(matrix, torch_device), projection), dim=1).half()


def degrees_from_popularity(catalog, rows, title_counts):
    length = np.diff(catalog.play_ptr)[rows]
    positions = np.r_[0, np.cumsum(np.log1p(catalog.track_count[catalog.play_idx]), dtype=np.float64)]
    typical = (positions[catalog.play_ptr[rows + 1]] - positions[catalog.play_ptr[rows]]) / np.maximum(length, 1)
    bins = np.column_stack((np.minimum(np.log2(np.maximum(length, 1)).astype(int), 10),
                            np.floor(typical * 1.5).astype(int), np.minimum(np.log2(1 + title_counts).astype(int), 16)))
    _, membership = np.unique(bins, return_inverse=True, axis=0)
    rng = np.random.default_rng(SEED + 81)
    lookup = np.arange(len(rows), dtype=np.int32)
    order = np.argsort(membership, kind="stable")
    bounds = np.r_[0, np.flatnonzero(np.diff(membership[order])) + 1, len(rows)]
    for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
        selection = order[lo:hi]
        lookup[selection] = rng.permutation(selection)
    return lookup


@torch.inference_mode()
def density(track_bank, title_bank, rng):
    device = track_bank.device
    reference = torch.as_tensor(rng.choice(len(track_bank), REFERENCE, replace=False), device=device)
    reverse = torch.full((len(track_bank),), -1, dtype=torch.long, device=device)
    reverse[reference] = torch.arange(len(reference), device=device)
    set_reference, title_reference = track_bank[reference], title_bank[reference]
    distribution = torch.empty((len(MODAL), len(track_bank)), device=device, dtype=torch.float32)
    for lo in range(0, len(track_bank), 1024):
        hi = min(lo + 1024, len(track_bank))
        song = (track_bank[lo:hi] @ set_reference.T).float()
        name = (title_bank[lo:hi] @ title_reference.T).float()
        same = reverse[lo:hi]
        hit = torch.where(same >= 0)[0]
        for k, (s, t) in enumerate(MODAL):
            sim = song * s + name * t
            sim[hit, same[hit]] = -torch.inf
            distribution[k, lo:hi] = sim.topk(RADIUS, dim=1).values.mean(1)
    return distribution, reference.cpu().numpy()


@torch.inference_mode()
def donor_search(track_query, title_query, modes, track_bank, title_bank, normal, permuted, gallery_rows):
    result = np.full((len(ARMS), len(modes), DONORS), -1, dtype=np.int32)
    for mode in range(len(MODAL)):
        used = np.flatnonzero(modes == mode)
        sw, tw = MODAL[mode]
        for cursor in range(0, len(used), 96):
            batch = used[cursor:cursor + 96]
            left = torch.as_tensor(batch, device=track_bank.device, dtype=torch.long)
            if sw and tw:
                sim = (track_query[left] @ track_bank.T).float() * sw + (title_query[left] @ title_bank.T).float() * tw
            elif sw:
                sim = (track_query[left] @ track_bank.T).float()
            else:
                sim = (title_query[left] @ title_bank.T).float()
            for i, penalty in enumerate((normal[mode], None, permuted[mode])):
                raw = sim if penalty is None else sim - .5 * penalty
                donor = raw.topk(DONORS, dim=1).indices
                result[i, batch] = gallery_rows[donor.cpu().numpy()]
    return result


def vote(catalog, donors, seed_ids, dense, near, metadata_limit):
    if not len(donors):
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    starts, stops = catalog.play_ptr[donors], catalog.play_ptr[donors + 1]
    lengths = stops - starts
    songs = [np.unique(catalog.play_idx[a:b]) for a, b in zip(starts, stops, strict=True)]
    flat = np.concatenate(songs)
    weight = 1 / np.sqrt((1 + np.arange(len(donors))) * np.maximum(lengths, 1))
    combined = np.repeat(weight, [len(s) for s in songs])
    use = flat < metadata_limit
    tracks, inverse = np.unique(flat[use], return_inverse=True)
    scores = np.bincount(inverse, weights=combined[use]) / np.maximum(catalog.track_count[tracks], 1.) ** .12
    outside = ~np.isin(tracks, np.r_[seed_ids, dense, near])
    rank = np.argsort(-scores[outside], kind="stable")[:PROPOSALS]
    return tracks[outside][rank], scores[outside][rank].astype(np.float32)


def save_panel(path, panel, donors, catalog, metadata_limit):
    shape = (*donors.shape[:2], PROPOSALS)
    ids, scores = np.full(shape, -1, dtype=np.int32), np.zeros(shape, dtype=np.float32)
    # The ordinary/scaled controls each vote over exactly the same number of donors.
    widths = (donors >= 0).sum(axis=2).min(axis=0)
    for i, count in enumerate(widths):
        if count:
            dense, _ = panel.head(i)
            near, _, _ = panel.sparse(i)
            for arm in range(len(ARMS)):
                ranked, values = vote(catalog, donors[arm, i, :count], panel.seeds[i], dense, near, metadata_limit)
                ids[arm, i, :len(ranked)], scores[arm, i, :len(ranked)] = ranked, values
    stage = path.with_suffix(".part.npz")
    np.savez_compressed(stage, rows=panel.raw["rows"], ids=ids, votes=scores, donors=donors,
                        donor_budget=widths, sources=np.asarray(ARMS))
    stage.replace(path)


def run(args):
    start = monotonic()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    if torch.cuda.mem_get_info(device)[0] < GPU_GUARD:
        raise RuntimeError("Need at least 24GiB A100 free for the batched exact donor scans.")
    torch.cuda.reset_peak_memory_stats()
    catalog = Catalog(args.root)
    rows = np.flatnonzero(catalog.keep).astype(np.int32)
    if len(catalog.keep) - len(rows) != 110_000:
        raise ValueError("The parent training catalog must exclude all original 110,000 holdout aliases.")
    limit = pq.ParquetFile(args.root / "proc/track_text.parquet").metadata.num_rows
    proc = args.root / "proc"
    train_title = pq.read_table(proc / "train_meta.parquet", columns=["title"]).column(0).to_pylist()
    with np.load(proc / "holdout.npz", allow_pickle=False) as masks:
        hidden_donors = masks["pl"]
    if len(catalog.keep) != len(train_title) or np.isin(rows, hidden_donors).any():
        raise ValueError("A title source contains a hidden donor or an unaligned raw playlist.")
    rng = np.random.default_rng(SEED)
    donor_titles = [train_title[i] or "" for i in rows]
    names = list(dict.fromkeys(donor_titles))
    by_name = {name:i for i, name in enumerate(names)}
    title_inverse = np.fromiter((by_name[t] for t in donor_titles), count=len(donor_titles), dtype=np.int32)
    title_count = np.bincount(title_inverse, minlength=len(names))
    hashed = lexical(names)
    # Train-only document frequencies are computed on donors, including repeated titles.
    frequency = np.bincount(hashed.indices, np.repeat(title_count, np.diff(hashed.indptr)), minlength=HASH_SIZE)
    idf = (np.log((len(rows) + 1) / (1 + frequency)) + 1).astype(np.float32)
    projection = torch.as_tensor(rng.standard_normal((HASH_SIZE, TITLE_WIDTH), dtype=np.float32) / TITLE_WIDTH ** .5, device=device)
    title_bank = title_vectors(hashed, idf, projection, device)[torch.as_tensor(title_inverse, device=device)]
    del hashed
    csr, vocabulary, mapping, degree, base_audit = interactions(catalog, limit, CATALOG)
    with np.load(args.spectral, allow_pickle=False) as spec:
        if not np.array_equal(vocabulary, spec["track_ids"]) or not np.array_equal(degree, spec["sqrt_degree"]):
            raise ValueError("The latent set features must use the identical normalized train graph vocabulary.")
        item = F.normalize(torch.as_tensor(spec["basis"][:, :SET_WIDTH].copy(), device=device), dim=1)
    track_bank = F.normalize(torch.sparse.mm(sparse_csr(csr, device), item), dim=1).half()
    del csr
    if not torch.isfinite(track_bank).all() or not torch.isfinite(title_bank).all():
        raise ValueError("The donor feature bank has non-finite entries.")
    switched = degrees_from_popularity(catalog, rows, title_count[title_inverse])
    print(f"Built latent set/title bank across {len(rows):,} eligible donors after {monotonic() - start:.1f}s", flush=True)
    common_density, calibration = density(track_bank, title_bank, rng)
    random_density = common_density[:, torch.as_tensor(switched, device=device)]
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "density.npz", donors=rows, density=common_density.cpu().numpy(),
                        permutation=switched, reference=rows[calibration], idf=idf)
    print(f"Estimated donor neighborhoods from {REFERENCE:,} train-only reference playlists after {monotonic() - start:.1f}s", flush=True)
    test_titles = None
    dt = torch.as_tensor(degree, device=device)
    for stem in args.panels:
        path = args.reserve if stem == "reserve_65000_70000" else args.heads / f"{stem}.npz"
        panel = Panel(path, PANELS[stem], labelled=stem != "test")
        if stem == "test":
            test_titles = pq.read_table(proc / "test_meta.parquet", columns=["title"]).column(0).to_pylist()
        titles = test_titles if stem == "test" else [train_title[hidden_donors[x]] for x in panel.raw["rows"]]
        visible_title = [t or "" if s in (0, 1, 4, 5) else "" for t, s in zip(titles, panel.raw["scenario"], strict=True)]
        tq = title_vectors(lexical(visible_title), idf, projection, device)
        seeds, count = padded(panel.seeds, mapping, device)
        positions = seeds.clamp_min(0)
        sums = ((item[positions] / dt[positions, None]) * (seeds >= 0).unsqueeze(2)).sum(dim=1)
        sq = F.normalize(sums, dim=1).half()
        have_set, have_title = count > 0, tq.abs().sum(1).cpu().numpy() > 0
        modes = np.where(have_title, np.where(have_set, 0, 2), np.where(have_set, 1, -1))
        fetched = donor_search(sq, tq, modes, track_bank, title_bank, common_density, random_density, rows)
        if np.any(catalog.keep[fetched[fetched >= 0]] == 0):
            raise ValueError("A held-out training playlist appeared in the retrieved donors.")
        save_panel(args.output / f"{stem}.npz", panel, fetched, catalog, limit)
        print(f"Rendered {stem} after {monotonic() - start:.1f}s", flush=True)
    peak = torch.cuda.max_memory_allocated()
    if peak >= 12 * 1024 ** 3:
        raise ValueError("Donor retrieval exceeded its planned 12 GiB GPU cap.")
    report = {"seed":SEED, "sources":ARMS, "train_donors":len(rows), "heldout_aliases_excluded":110000,
              "title_documents":len(names), "lexical_hash_space":HASH_SIZE, "title_width":TITLE_WIDTH, "track_width":SET_WIDTH,
              "density_reference_donors":REFERENCE, "density_local_neighbors":RADIUS, "donors_per_query":DONORS,
              "proposals_before_budget_match":PROPOSALS, "set_weight_when_both":MODAL[0][0], "title_weight_when_both":MODAL[0][1],
              "shuffle_within":["donor_length", "train_track_popularity", "donor_title_count"], "gpu_peak_bytes":peak,
              "set_bank":base_audit, "seconds":monotonic() - start}
    (args.output / "retrieval_recipe.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    for name in ("heads", "reserve", "spectral", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--panels", choices=tuple(PANELS), nargs="+", default=("development_60000_65000", "validation", "reserve_65000_70000"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
