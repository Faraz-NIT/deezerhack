"""Use re-release track IDs as extra neighborhood evidence for playlist queries."""

from hashlib import blake2b
import re

import numpy as np
import pyarrow as pa

from .data import batches, normalized_title, paths
from .retrieval import highest


REMASTER = re.compile(
    r"\s*(?:[\[(]|\s[-–—]\s)(?:\d{4}\s+)?(?:digital\s+)?remaster(?:ed)?"
    r"(?:\s+(?:in\s+)?\d{4})?(?:\s+version)?[\])]?\s*$",
    re.IGNORECASE,
)


def title_key(title):
    # Remove packaging tags while retaining signals such as live, remix and acoustic.
    if title:
        title = normalized_title(REMASTER.sub("", title))
    if not title:
        return 0
    return int.from_bytes(blake2b(title.encode("utf-8"), digest_size=8).digest(), "little") or 1


class AliasTracks:
    feature_names = ("alias_neighbor_vote", "alias_position_vote", "alias_version_vote")

    def __init__(self, retriever, dataset, seed_tracks=None):
        self.retriever = retriever
        size = len(retriever.catalog.ids)
        artists = retriever.catalog.artist
        frequency = retriever.frequency
        keys = np.zeros(size, dtype=np.uint64)
        included = None
        if seed_tracks is not None:
            included = frequency > 0
            included[np.fromiter(seed_tracks, dtype=np.int32)] = True
        metadata = paths(dataset, "tracks")
        found_titles = False
        for batch in batches(metadata, ("song_id", "song_title"), size=65536):
            if "song_title" not in batch.schema.names:
                continue
            found_titles = True
            ids = np.fromiter((retriever.catalog.index.get(song, -1) for song in batch["song_id"].to_pylist()),
                              dtype=np.int32, count=len(batch))
            rows = np.flatnonzero(ids >= 0)
            rows = rows[artists[ids[rows]] > 0]
            if included is not None:
                rows = rows[included[ids[rows]]]
            values = batch["song_title"].take(pa.array(rows)).to_pylist()
            keys[ids[rows]] = np.fromiter(map(title_key, values), dtype=np.uint64, count=len(rows))
        if not found_titles:
            raise ValueError("Re-release matching needs song_title in the track metadata.")

        available = np.flatnonzero(keys).astype(np.int32)
        order = np.lexsort((available, -frequency[available], keys[available], artists[available]))
        sorted_ids = available[order]
        del available, order
        sorted_keys, sorted_artists = keys[sorted_ids], artists[sorted_ids]
        del keys
        boundaries = (sorted_keys[1:] != sorted_keys[:-1]) | (sorted_artists[1:] != sorted_artists[:-1])
        offsets = np.r_[0, np.flatnonzero(boundaries) + 1, len(sorted_ids)] if len(sorted_ids) else np.zeros(1, np.int64)
        sizes = np.diff(offsets)
        selected = (sizes >= 2) & (sizes <= 32) & (frequency[sorted_ids[offsets[:-1]]] > 0)
        self.members = sorted_ids[np.repeat(selected, sizes)]
        self.offsets = np.r_[0, np.cumsum(sizes[selected])]
        self.lookup = np.full(size, -1, dtype=np.int32)
        self.lookup[self.members] = np.repeat(np.arange(len(self.offsets) - 1, dtype=np.int32), sizes[selected])
        print(f"Re-release aliases: {len(self.offsets) - 1:,} song groups, {len(self.members):,} track IDs", flush=True)

    def group(self, track):
        code = self.lookup[track]
        if code < 0:
            return self.members[:0]
        start, end = self.offsets[code:code + 2]
        return self.members[start:end]

    def evidence(self, seed, variants):
        retriever = self.retriever
        rarity = np.log1p(len(retriever.lengths) / (retriever.frequency[variants].max(initial=0) + 35))
        rows, positions, trusts, replacements = [], [], [], []
        weak_seed = retriever.frequency[seed] < 12
        for track in variants:
            postings, order = retriever.seed_postings(int(track), 4200)
            if len(postings):
                substitute = track != seed
                confidence = (0.95 if weak_seed else 0.72) if substitute else 1.0
                rows.append(postings)
                positions.append(order)
                trusts.append(np.full(len(postings), confidence, np.float32))
                replacements.append(np.full(len(postings), substitute, dtype=bool))
        if not rows:
            return None
        rows, positions, trusts, replacements = map(np.concatenate, (rows, positions, trusts, replacements))
        order = np.lexsort((positions, -trusts, rows))
        sorted_rows = rows[order]
        keep = order[np.r_[True, sorted_rows[1:] != sorted_rows[:-1]]]
        return rows[keep], positions[keep], trusts[keep] * rarity, replacements[keep], rarity

    def score(self, query, title_matches=None):
        seeds = query.seeds
        if not len(seeds) or not (self.lookup[seeds] >= 0).any():
            return self.members[:0], np.empty((0, len(self.feature_names)), dtype=np.float32)
        retriever = self.retriever
        frequency = retriever.frequency
        visible = set(seeds.tolist())
        seen_groups = set()
        rows, weights, alternate, gaps = [], [], [], []
        rarity_sum = 0.0
        for position, seed in enumerate(seeds, start=1):
            group_code = int(self.lookup[seed])
            if group_code >= 0 and group_code in seen_groups:
                continue
            if group_code >= 0:
                seen_groups.add(group_code)
            group = self.group(seed)
            variants = [int(track) for track in group if track not in visible and frequency[track] > 0][:4]
            variants = np.asarray([seed, *variants], dtype=np.int32)
            evidence = self.evidence(seed, variants)
            if evidence is not None:
                matched_rows, order, trust, substituted, rarity = evidence
                rows.append(matched_rows)
                weights.append(trust)
                alternate.append(substituted)
                gaps.append(order - position)
                rarity_sum += rarity
        if not rows or not any(substituted.any() for substituted in alternate):
            return self.members[:0], np.empty((0, len(self.feature_names)), dtype=np.float32)

        rows, weights, alternate, gaps = map(np.concatenate, (rows, weights, alternate, gaps))
        playlists, inverse = np.unique(rows, return_inverse=True)
        overlap = np.bincount(inverse, weights=weights) / rarity_sum
        replaced = np.bincount(inverse, weights=weights * alternate) / rarity_sum
        active = np.flatnonzero(replaced > 0)
        length_weight = (retriever.lengths[playlists] + 12) ** -0.34
        regular = overlap ** 2.2 * (0.35 + replaced) * length_weight
        ordered = query.scenario != "title_random_25"
        if ordered:
            alignment = np.bincount(inverse, weights=weights / (1 + np.abs(gaps) / 5)) / rarity_sum
            shift = np.bincount(inverse, weights=weights * gaps) / (overlap * rarity_sum)
            positional = regular * alignment
            selected = np.union1d(highest(active, regular[active], 320)[0],
                                  highest(active, positional[active], 150)[0])
        else:
            positional = np.zeros(len(playlists))
            shift = np.zeros(len(playlists))
            selected = highest(active, regular[active], 320)[0]

        neighbors = retriever.matrix[playlists[selected]]
        sizes = np.diff(neighbors.indptr)
        blocked = np.concatenate([seeds, *(self.group(seed) for seed in seeds if self.lookup[seed] >= 0)])
        unseen = ~np.isin(neighbors.indices, blocked)
        tracks, inverse = np.unique(neighbors.indices[unseen], return_inverse=True)
        base = np.repeat(regular[selected], sizes)[unseen]
        directional = np.repeat(positional[selected], sizes)[unseen]
        if ordered:
            gap = neighbors.data[unseen] - np.repeat(shift[selected] + query.seed_count, sizes)[unseen]
            directional *= np.where(gap > 0, 1 + 2 / (1 + gap.clip(min=0) / 9), 0.30)
        discount = (frequency[tracks] + 8) ** 0.18
        votes = np.bincount(inverse, weights=base) / discount
        order_votes = np.bincount(inverse, weights=directional) / discount
        return self.project_versions(tracks, votes, order_votes, seen_groups)

    def project_versions(self, tracks, votes, ordered, seed_groups):
        versions = {}
        best = highest(np.arange(len(tracks)), votes + ordered, 180)[0]
        frequency = self.retriever.frequency
        for idx in best:
            source = tracks[idx]
            code = self.lookup[source]
            if code < 0 or code in seed_groups:
                continue
            for destination in self.group(source)[:5]:
                if destination != source and frequency[destination] > 0:
                    confidence = min(1.0, ((frequency[destination] + 6) / (frequency[source] + 6)) ** 0.25)
                    vote = (votes[idx] + 0.5 * ordered[idx]) * confidence
                    versions[destination] = max(versions.get(destination, 0.0), vote)
        alias_ids = np.fromiter(versions, dtype=np.int32)
        combined = np.union1d(tracks, alias_ids)
        features = np.zeros((len(combined), len(self.feature_names)), dtype=np.float32)
        locations = np.searchsorted(combined, tracks)
        features[locations, 0] = votes
        features[locations, 1] = ordered
        features[np.searchsorted(combined, alias_ids), 2] = np.fromiter(versions.values(), dtype=np.float32)
        return combined, features

    @staticmethod
    def proposals(track_ids, scores, limit=420):
        if not len(track_ids):
            return track_ids
        normalized = scores / np.maximum(scores.max(axis=0), 1e-9)
        values = normalized @ np.array([1.0, 0.85, 0.45], dtype=np.float32)
        valid = values > 0
        return highest(track_ids[valid], values[valid], limit)[0]

    @classmethod
    def features(cls, ids, track_ids, scores):
        values = np.zeros((len(ids), len(cls.feature_names)), dtype=np.float32)
        positions = np.searchsorted(track_ids, ids)
        valid = positions < len(track_ids)
        valid[valid] = track_ids[positions[valid]] == ids[valid]
        values[valid] = scores[positions[valid]]
        return values
