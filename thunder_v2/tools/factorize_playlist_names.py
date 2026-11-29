"""Compare track- and artist-level factorizations of donor playlist titles."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse
import torch

from lexical_title_neighbors import CATALOG, PARENT_SCORE, SCOPES, TitleIndex, clean, prediction
from bag_wider_interest import select_rows
from directional_sequence_control import export, read_panel, score, validate_lists
from paired_playlist_score import evaluate


def factors(matrix, rank=48):
    """Compute a rank-48 randomized SVD with two power steps on the GPU."""
    matrix = matrix.tocsr().astype(np.float32, copy=True)
    matrix.data = np.log1p(matrix.data)
    row_norm = np.maximum(1, np.asarray(matrix.sum(axis=1)).ravel())
    col_norm = np.maximum(1, np.asarray(matrix.sum(axis=0)).ravel())
    matrix = matrix.multiply(row_norm[:, None] ** -.5).multiply(col_norm[None, :] ** -.35).tocsr()
    def upload(x):
        return torch.sparse_csr_tensor(torch.from_numpy(x.indptr).cuda(), torch.from_numpy(x.indices).cuda(),
                                       torch.from_numpy(x.data).cuda(), size=x.shape, device="cuda")
    left, right = upload(matrix), upload(matrix.T.tocsr())
    sketch = torch.randn((matrix.shape[1], rank + 12), device="cuda")
    basis = torch.linalg.qr(torch.sparse.mm(left, sketch), mode="reduced").Q
    for _ in range(2):
        projected = torch.linalg.qr(torch.sparse.mm(right, basis), mode="reduced").Q
        basis = torch.linalg.qr(torch.sparse.mm(left, projected), mode="reduced").Q
    projected = torch.sparse.mm(right, basis)
    values, small = torch.linalg.eigh(projected.T @ projected)
    order = torch.argsort(values, descending=True)[:rank]
    singular = values[order].clamp_min(1e-9).sqrt()
    small = small[:, order]
    query = (basis @ small) * singular.sqrt()
    item = (projected @ small) / singular.sqrt()
    # Cosine controls the dominance of the most frequently observed title groups.
    def normalize(table):
        return torch.nn.functional.normalize(table, dim=1).cpu().numpy()
    return normalize(query), normalize(item), singular.cpu().tolist()


class NameFactors(TitleIndex):
    def __init__(self, root, out):
        super().__init__(root)
        torch.manual_seed(16538)
        torch.set_num_threads(2)
        freq = np.asarray(self.songs[:, :CATALOG].sum(axis=0)).ravel()
        self.vocab = np.sort(np.argpartition(freq, -262144)[-262144:])
        artist_ids = np.load(root / "proc/track_artist.npy")[:CATALOG].astype(np.int32)
        # Allow all metadata songs to use their artist, including outside the track-factor vocabulary.
        available = artist_ids >= 0
        support = np.bincount(artist_ids[available], weights=freq[available])
        retained = np.sort(np.argpartition(support, -131072)[-131072:])
        artist_map = np.full(len(support), -1, np.int32)
        artist_map[retained] = np.arange(len(retained))
        self.artist = np.full(CATALOG, -1, np.int32)
        self.artist[available] = artist_map[artist_ids[available]]
        self.track = np.full(CATALOG, -1, np.int32)
        self.track[self.vocab] = np.arange(len(self.vocab))
        song_artist = np.flatnonzero(self.artist >= 0)
        links = sparse.csr_matrix((np.ones(len(song_artist), np.float32), (song_artist, self.artist[song_artist])),
                                  shape=(CATALOG, len(retained)))
        self.tq, self.ti, tv = factors(self.songs[:, self.vocab])
        self.aq, self.ai, av = factors(self.songs[:, :CATALOG] @ links)
        self.info.update(track_singular=tv, artist_singular=av, ranked_tracks=len(self.vocab), ranked_artists=len(retained))
        np.savez_compressed(out / "factors.npz", track_queries=self.tq.astype(np.float16),
                            artist_queries=self.aq.astype(np.float16), tracks=self.ti.astype(np.float16),
                            artists=self.ai.astype(np.float16), vocabulary=self.vocab, artist_vocabulary=retained,
                            titles=np.asarray(self.names, dtype=str))
        print("Fitted track and artist name factors", tv[:3], av[:3], flush=True)

    def corrections(self, panel, name):
        source = self.test_titles if name == "test" else self.train_titles
        rows = panel["rows"] if name == "test" else self.held[panel["rows"]]
        titles = [clean(source[r]) if s in SCOPES["all_titles"] else ""
                  for r,s in zip(rows, panel["scenario"], strict=True)]
        self.lookup(titles)
        out = {arm: np.zeros(panel["ids"].shape, np.float32) for arm in ("track", "artist", "hybrid", "permuted")}
        for i, (title, length) in enumerate(zip(titles, panel["lengths"], strict=True)):
            groups = self.neighbors.get(title, [])
            if not groups:
                continue
            ids = panel["ids"][i, :length]
            group = np.array([k for k,_ in groups])
            weights = np.array([s**4 for _,s in groups], np.float32) * np.minimum(1, np.sqrt(self.counts[group] / 5))
            if self.ids.get(title) in group:
                weights[group == self.ids[title]] *= 3
            for permute in (False, True):
                donor = self.shuffled[group] if permute else group
                parts = []
                for table, library, mapping in ((self.tq,self.ti,self.track), (self.aq,self.ai,self.artist)):
                    query = weights @ table[donor]
                    values = np.zeros(len(ids), np.float32)
                    indices = mapping[ids]
                    valid = indices >= 0
                    values[valid] = (library[indices[valid]] @ query) / max(np.linalg.norm(query), 1e-6)
                    # Missing features contribute a neutral value after query-local centering.
                    if valid.any():
                        values[valid] -= np.median(values[valid])
                    parts.append(values)
                if permute:
                    out["permuted"][i, :length] = .65 * parts[0] + .35 * parts[1]
                else:
                    out["track"][i, :length], out["artist"][i, :length] = parts
                    out["hybrid"][i, :length] = .65 * parts[0] + .35 * parts[1]
        return out


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    index = NameFactors(args.root, args.out)
    paths = {"development": args.parent / "development_60000_65000.npz",
             "validation": args.parent / "validation.npz", "reserve": args.reserve, "test": args.parent / "test.npz"}
    report = {"fit": index.info, "reference": "https://www.cs.toronto.edu/~mvolkovs/recsys2018_challenge.pdf"}
    for name, path in paths.items():
        panel = read_panel(path)
        if name == "development":
            panel = select_rows(panel, 62000, 65000)
        delta = index.corrections(panel, name)
        if name == "development":
            select = panel["rows"] < 63500
            grid = []
            # Rank once per arm and strength. Scenario scope is a row-wise selector.
            for weight in (0, .025, .08, .2):
                for arm in ("hybrid", "track", "artist"):
                    full = prediction(panel, delta, arm, "all_titles", weight)
                    for scope, scenarios in SCOPES.items():
                        ranked = np.where(np.isin(panel["scenario"], scenarios)[:, None], full, panel["final_ids"])
                        grid.append((score(panel, ranked, select)["overall"]["score"], arm, scope, weight))
            _, arm, scope, weight = max(grid, key=lambda v:v[0])
            report["selected"] = [arm, scope, weight]
            report["grid"] = grid
        matched = weight or .08
        ranked = {model: prediction(panel, delta, model, scope, matched) for model in delta}
        ranked["selected"] = prediction(panel, delta, arm, scope, weight)
        ranked["parent"] = panel["final_ids"]
        if name == "development":
            report[name] = {model: [score(panel, ranks, mask)["overall"] for mask in (select,~select)]
                            for model, ranks in ranked.items()}
        elif name == "test":
            validate_lists(panel, ranked["selected"])
            if report["promoted"]:
                report["csv_sha256"] = export(args.root, args.out / "submission.csv", panel, ranked["selected"])
        else:
            report[name] = {model: score(panel, ranks)["overall"] for model,ranks in ranked.items()}
            report[name]["paired"] = evaluate(panel, ranked["selected"], 800, 37140)
            if name == "validation" and abs(report[name]["parent"]["score"] - PARENT_SCORE) > 1e-12:
                raise ValueError("Unexpected fixed parent rankings")
            if name == "reserve":
                dev = report["development"]
                report["promoted"] = (all(a["score"] > b["score"] for a,b in zip(dev["selected"],dev["parent"]))
                                      and all(report[n]["paired"]["score_difference"] > 0 for n in ("validation","reserve")))
        np.savez_compressed(args.out / (name + ".npz"), rows=panel["rows"], **ranked)
        (args.out / "metrics.json").write_text(json.dumps(report, indent=2))
        print(name, report["selected"], report.get("promoted"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    p.add_argument("--parent", type=Path, default=Path("/dev/shm/deezer_native_sl001_round13_heads"))
    p.add_argument("--reserve", type=Path, default=Path("/dev/shm/deezer_native_aligned_reserve_r13/reserve_65000_70000.npz"))
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
