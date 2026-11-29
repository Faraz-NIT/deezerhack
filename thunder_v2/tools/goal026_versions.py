"""Evaluate and learn exact track-version choice within the frozen canonical song slots."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np

from goal026_titles import base_scores, mmap
from thunder_residual import SCENARIOS, WEIGHTS, rank_metrics


FIT_START, FIT_END, DEV_END = 60_000, 65_000, 70_000
HEAD, TOP = 300, 50
KNOWN_SCORE = 0.22492408842021955


class SongGroups:
    def __init__(self, root):
        proc = root / "proc"
        self.artists = mmap(proc / "track_artist.npy")
        self.albums = mmap(proc / "track_album.npy")
        self.lyrics = mmap(proc / "track_lyrics.npy")
        self.song_keys = mmap(root / "feat/track_songkey.npy")
        if not all(table.ndim == 1 and table.shape == self.artists.shape
                   for table in (self.albums, self.lyrics, self.song_keys)):
            raise ValueError("Canonical metadata arrays do not share the track catalog.")

    def labels(self, tracks):
        # Links can be transitive across the two keys. Same-artist matching
        # deliberately separates lyrics shared between distinct cover artists.
        parent = np.arange(len(tracks), dtype=np.int32)

        def leader(index):
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        artist = self.artists[tracks].astype(np.int64)
        lyrics = self.lyrics[tracks].astype(np.int64)
        keys = (self.song_keys[tracks], np.where((artist >= 0) & (lyrics >= 0), (artist << 32) | lyrics, -1))
        for column in keys:
            first = {}
            for i, key in enumerate(column):
                if key < 0:
                    continue
                other = first.setdefault(key, i)
                if other != i:
                    a, b = leader(i), leader(other)
                    parent[b] = a
        return np.fromiter((leader(i) for i in range(len(tracks))), dtype=np.int32, count=len(tracks))


def in_order(ids, scores):
    order = np.argsort(-np.where(ids >= 0, scores, -1e9), axis=1)
    return np.take_along_axis(ids, order, axis=1), np.take_along_axis(scores, order, axis=1)


def top_metrics(recommendations, masks, rows):
    order_scores = np.broadcast_to(np.arange(TOP, 0, -1, dtype=np.float32), recommendations.shape)
    return rank_metrics(recommendations, order_scores, masks, rows)


def view_for_row(masks, row):
    seeds = masks["seed_idx"][masks["seed_ptr"][row]:masks["seed_ptr"][row + 1]]
    hidden = masks["hid_idx"][masks["hid_ptr"][row]:masks["hid_ptr"][row + 1]]
    return seeds, hidden


def oracle(candidates, metadata, masks, rows):
    outputs = {name: np.full((len(rows), TOP), -1, dtype=np.int32)
               for name in ("slate", "catalog")}
    details = np.zeros((len(rows), 6), dtype=np.int32)
    for i, (row, old) in enumerate(zip(rows, candidates, strict=True)):
        slate = old[old >= 0]
        _, hidden = view_for_row(masks, row)
        slate_keys = metadata.labels(slate)
        # The catalog oracle uses hidden recordings only as an upper bound.
        # It even allows hidden catalog recordings to connect candidate groups.
        new_hidden = hidden[~np.isin(hidden, slate)]
        union = np.r_[slate, new_hidden]
        union_keys = metadata.labels(union)
        slate_is_hidden = np.isin(slate, hidden)
        positives = np.r_[slate_is_hidden, np.ones(len(new_hidden), dtype=bool)]
        visible_groups = set(slate_keys[:TOP])
        candidates_per_group = np.bincount(slate_keys, minlength=len(slate))
        hits_per_group = np.bincount(slate_keys[slate_is_hidden], minlength=len(slate))
        details[i, 0] = sum(candidates_per_group[j] > 1 for j in visible_groups)
        details[i, 1] = sum(candidates_per_group[j] > 1 and hits_per_group[j] == 1 for j in visible_groups)
        details[i, 2] = sum(candidates_per_group[j] > 1 and hits_per_group[j] > 1 for j in visible_groups)
        details[i, 3] = TOP - len(visible_groups)
        for mode, ids, keys, hits in (("slate", slate, slate_keys, slate_is_hidden),
                                       ("catalog", union, union_keys, positives)):
            result = outputs[mode][i]
            for group in set(keys[:TOP]):
                slots = np.flatnonzero(keys[:TOP] == group)
                family = np.flatnonzero(keys == group)
                reordered = family[np.argsort(~hits[family], kind="stable")]
                result[slots] = ids[reordered[:len(slots)]]
            details[i, 4 if mode == "slate" else 5] = np.count_nonzero(np.isin(result, hidden))
    by_scenario = {}
    for code, scenario in enumerate(SCENARIOS):
        part = details[masks["scenario"][rows] == code]
        aggregates = part.mean(axis=0)
        by_scenario[scenario] = dict(zip(
            ("ambiguous_top50_groups", "ambiguous_with_one_hidden_version", "ambiguous_with_multiple_hidden_versions",
             "repeated_canonical_slots", "oracle_slate_hits", "oracle_catalog_hits"), map(float, aggregates)))
    return {mode: top_metrics(ids, masks, rows) for mode, ids in outputs.items()}, by_scenario


def load_masks(root):
    with np.load(root / "proc/holdout.npz", allow_pickle=False) as archive:
        return {name: archive[name] for name in ("hid_ptr", "hid_idx", "seed_ptr", "seed_idx", "scenario")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    timer = monotonic()
    masks = load_masks(args.root)
    metadata = SongGroups(args.root)
    rows = np.arange(10_000)
    ids, scores = base_scores(args.root, masks, rows, 1)
    candidates, _ = in_order(ids, scores)
    baseline = top_metrics(candidates[:, :TOP], masks, rows)
    if abs(baseline["overall"]["score"] - KNOWN_SCORE) > 1e-10:
        raise ValueError("The archived winning stack did not reproduce.")
    scores, details = oracle(candidates, metadata, masks, rows)
    report = {"baseline": baseline, "oracle": scores, "canonical_groups": details,
              "elapsed": monotonic() - timer}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "oracle_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"baseline": baseline["overall"], **{k: v["overall"] for k, v in scores.items()}}), flush=True)


if __name__ == "__main__":
    main()
