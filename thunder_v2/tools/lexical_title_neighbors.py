"""Retrieve donor playlists by title and rerank the frozen native candidate lists."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from bag_wider_interest import select_rows
from directional_sequence_control import export, read_panel, score, validate_lists
from item_effect_rerank import rerank
from paired_playlist_score import evaluate


PARENT_SCORE = 0.2278138917706327
CATALOG = 8_249_131
SCOPES = {"title_only": (0,), "at_most_one_seed": (0, 1), "all_titles": (0, 1, 4, 5)}
ARMS = ("lexical", "exact", "shuffled")
WEIGHTS = (0, .015, .05, .12)


def clean(title):
    if not title:
        return ""
    text = unicodedata.normalize("NFKD", title.casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    parts = re.findall(r"[^\W_]+|[^\w\s]", text)
    return " ".join(p for p in parts if p.isalnum() or unicodedata.category(p[0]).startswith("S"))[:120].strip()


def terms(title):
    words = title.split()
    result = ["w=" + w for w in words]
    result.extend("b=" + a + "_" + b for a, b in zip(words, words[1:]))
    for w in words:
        padded = "^" + w + "$"
        result.extend("c=" + padded[i:i + 3] for i in range(len(padded) - 2))
    return result


class TitleIndex:
    def __init__(self, root):
        proc = root / "proc"
        self.train_titles = pq.read_table(proc / "train_meta.parquet", columns=["title"]).column(0).to_pylist()
        self.test_titles = pq.read_table(proc / "test_meta.parquet", columns=["title"]).column(0).to_pylist()
        with np.load(proc / "holdout.npz") as holdout:
            self.held = holdout["pl"]
        keep = np.ones(len(self.train_titles), dtype=bool)
        keep[self.held] = False
        self.names = []
        self.ids = {}
        donor_rows = []
        group_rows = []
        for row in np.flatnonzero(keep):
            title = clean(self.train_titles[row])
            if title:
                if title not in self.ids:
                    self.ids[title] = len(self.names)
                    self.names.append(title)
                donor_rows.append(row)
                group_rows.append(self.ids[title])
        self.counts = np.bincount(group_rows, minlength=len(self.names))
        # Binary song presence gives each eligible donor a single vote per track.
        ptr = np.load(proc / "train_indptr.npy")
        idx = np.load(proc / "train_indices.npy")
        train = sparse.csr_matrix((np.ones(len(idx), np.float32), idx, ptr),
                                  shape=(len(keep), int(idx.max()) + 1))
        train.sum_duplicates()
        train.data.fill(1)
        by_title = sparse.csr_matrix((np.ones(len(donor_rows), np.float32), (group_rows, donor_rows)),
                                     shape=(len(self.names), len(keep)))
        self.songs = (by_title @ train).tocsr()
        self.songs.sort_indices()
        print("Indexed donors, titles, track counts", len(donor_rows), len(self.names), self.songs.nnz, flush=True)
        self.vectorizer = CountVectorizer(analyzer=terms, min_df=2, max_df=.20, binary=True, dtype=np.float32)
        docs = self.vectorizer.fit_transform(self.names)
        frequency = np.bincount(docs.indices, minlength=docs.shape[1])
        self.idf = np.log1p((len(self.names) - frequency + .5) / (frequency + .5)).astype(np.float32)
        lengths = np.diff(docs.indptr)
        length_factor = 2.2 / (1 + 1.2 * (.65 + .35 * lengths / max(lengths.mean(), 1)))
        self.postings = docs.multiply(length_factor.astype(np.float32)[:, None]).T.tocsr()
        self.shuffled = np.arange(len(self.names))
        rng = np.random.default_rng(320067)
        bands = np.floor(np.log2(self.counts)).astype(int)
        for band in np.unique(bands):
            rows = np.flatnonzero(bands == band)
            self.shuffled[rows] = rng.permutation(rows)
        self.neighbors = {}
        self.info = {"training_playlists": len(donor_rows), "distinct_titles": len(self.names),
                     "indexed_song_counts": self.songs.nnz, "terms": docs.shape[1],
                     "excluded_playlists": len(self.held)}

    def lookup(self, titles):
        missing = sorted(set(titles) - self.neighbors.keys() - {""})
        for start in range(0, len(missing), 64):
            names = missing[start:start + 64]
            q = self.vectorizer.transform(names).multiply(self.idf).tocsr()
            sim = (q @ self.postings).tocsr()
            for i, title in enumerate(names):
                row = sim.getrow(i)
                values = row.data / max(float(q.getrow(i).sum()), 1e-6)
                if len(values) > 12:
                    candidates = np.argpartition(values, -12)[-12:]
                    groups, values = row.indices[candidates], values[candidates]
                else:
                    groups = row.indices
                accepted = values >= .32
                found = dict(zip(groups[accepted].tolist(), np.minimum(values[accepted], 1.).tolist()))
                exact = self.ids.get(title)
                if exact is not None:
                    found[exact] = 1.
                self.neighbors[title] = sorted(found.items(), key=lambda t: (-t[1], t[0]))[:12]

    @lru_cache(maxsize=24_000)
    def group_votes(self, group):
        start, end = self.songs.indptr[group:group + 2]
        songs, counts = self.songs.indices[start:end], self.songs.data[start:end]
        # Select by count with stable eligibility and ID tie-breaking.
        if len(songs) > 600:
            order = np.lexsort((songs, -counts))[:600]
            order.sort()
            songs, counts = songs[order], counts[order]
        return songs, np.sqrt(counts / (self.counts[group] + 3))

    def corrections(self, frame, name):
        title_data = self.test_titles if name == "test" else self.train_titles
        rows = frame["rows"] if name == "test" else self.held[frame["rows"]]
        titles = [clean(title_data[row]) if scenario in SCOPES["all_titles"] else ""
                  for row, scenario in zip(rows, frame["scenario"], strict=True)]
        self.lookup(titles)
        delta = {arm: np.zeros(frame["ids"].shape, np.float32) for arm in ARMS}
        for i, (title, length) in enumerate(zip(titles, frame["lengths"], strict=True)):
            if not title:
                continue
            targets = frame["ids"][i, :length]
            for group, similarity in self.neighbors[title]:
                for arm, donor in (("lexical", group), ("shuffled", self.shuffled[group])):
                    songs, votes = self.group_votes(donor)
                    if not len(songs):
                        continue
                    where = np.searchsorted(songs, targets)
                    hits = (where < len(songs)) & (songs[np.minimum(where, len(songs)-1)] == targets)
                    weight = similarity ** 3
                    delta[arm][i, :length][hits] += weight * votes[where[hits]]
                    if arm == "lexical" and group == self.ids.get(title):
                        delta["exact"][i, :length][hits] = votes[where[hits]]
        for array in delta.values():
            array /= np.maximum(array.max(axis=1, keepdims=True), .25)
        return delta


def prediction(panel, delta, arm, scope, weight):
    if not weight:
        return panel["final_ids"].copy()
    active = np.isin(panel["scenario"], SCOPES[scope]) & np.any(delta[arm] != 0, axis=1)
    ranked = rerank(panel, delta[arm], weight)
    ranked[~active] = panel["final_ids"][~active]
    return ranked


def run(args):
    args.out.mkdir(exist_ok=False, parents=True)
    index = TitleIndex(args.root)
    paths = {"development": args.parent / "development_60000_65000.npz",
             "validation": args.parent / "validation.npz", "reserve": args.reserve,
             "test": args.parent / "test.npz"}
    result = {"index": index.info, "references": ["https://web-ainf.aau.at/pub/jannach/files/Workshop_RecSys_Challenge_2018.pdf",
              "https://www.microsoft.com/en-us/research/uploads/prod/2018/07/recsys-challenge-2018-kallumadi.pdf"]}
    for name, path in paths.items():
        panel = read_panel(path)
        if name == "development":
            panel = select_rows(panel, 62000, 65000)
        delta = index.corrections(panel, name)
        if name == "development":
            selection = panel["rows"] < 63500
            grid = []
            for weight in WEIGHTS:
                for scope in SCOPES:
                    top = prediction(panel, delta, "lexical", scope, weight)
                    grid.append((score(panel, top, selection)["overall"]["score"], scope, weight))
            _, scope, weight = max(grid, key=lambda entry: entry[0])
            result["selected"] = [scope, weight]
            result["selection_grid"] = grid
            matched_weight = weight or .05
            ranks = {arm: prediction(panel, delta, arm, scope, matched_weight) for arm in ARMS}
            ranks["parent"] = panel["final_ids"]
            ranks["selected"] = prediction(panel, delta, "lexical", scope, weight)
            result[name] = {arm: [score(panel, ranked, section)["overall"] for section in (selection, ~selection)]
                            for arm, ranked in ranks.items()}
        elif name == "test":
            chosen = prediction(panel, delta, "lexical", scope, weight)
            validate_lists(panel, chosen)
            if result["promoted"]:
                result["csv_sha256"] = export(args.root, args.out / "submission.csv", panel, chosen)
            ranks = {"selected": chosen}
        else:
            ranks = {arm: prediction(panel, delta, arm, scope, matched_weight) for arm in ARMS}
            ranks["selected"] = prediction(panel, delta, "lexical", scope, weight)
            result[name] = {arm: score(panel, ranked)["overall"] for arm, ranked in ranks.items()}
            result[name]["paired"] = evaluate(panel, ranks["selected"], 800, 17301)
            if name == "validation" and abs(result[name]["paired"]["parent"]["overall"]["score"] - PARENT_SCORE) > 1e-12:
                raise ValueError("Unexpected native parent replay")
            if name == "reserve":
                dev = result["development"]
                result["promoted"] = (all(a["score"] > b["score"] for a, b in zip(dev["selected"], dev["parent"]))
                                      and all(result[n]["paired"]["score_difference"] > 0 for n in ("reserve", "validation")))
        ranks.setdefault("parent", panel["final_ids"])
        np.savez_compressed(args.out / (name + ".npz"), rows=panel["rows"], **ranks)
        (args.out / "metrics.json").write_text(json.dumps(result,indent=2))
        print(name, result.get("selected"), result.get("promoted"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--parent", type=Path, default=Path("/dev/shm/deezer_native_sl001_round13_heads"))
    parser.add_argument("--reserve", type=Path, default=Path("/dev/shm/deezer_native_aligned_reserve_r13/reserve_65000_70000.npz"))
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
