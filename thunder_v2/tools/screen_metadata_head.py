"""Evaluate fixed metadata adjustments to archived v3t3 validation scores."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_v3t3 import K, M, SCENARIOS, TAG, harmonic


# Relative to each playlist's frozen score gap from rank 20 to rank 50.
PRESETS = {
    "baseline": (0, 0, 0, 0),
    "version_mild": (0.18, 0.28, 0, 0),
    "version_strong": (0.35, 0.48, 0, 0),
    "continuation": (0, 0, 0.16, 0.07),
    "combined": (0.18, 0.28, 0.16, 0.07),
}
PEERS = 25


def track_values(table, ids):
    values = table[ids.clip(min=0)].astype(np.int64)
    values[ids < 0] = -1
    return values


class MetadataHead:
    def __init__(self, artists, albums, song_keys=None, lyrics=None):
        tables = (artists, albums, *(array for array in (song_keys, lyrics) if array is not None))
        if (artists.ndim != 1 or not len(artists)
                or any(table.shape != artists.shape or table.dtype.kind not in "iu" for table in tables)):
            raise ValueError("Metadata vectors must use the same one-dimensional integer track catalog.")
        self.artists = artists
        self.albums = albums
        self.song_keys = song_keys
        self.lyrics = lyrics

    def keys(self, ids, artists):
        if self.song_keys is not None:
            yield track_values(self.song_keys, ids)
        if self.lyrics is not None:
            lyrics = track_values(self.lyrics, ids)
            usable = (artists >= 0) & (lyrics >= 0)
            # Matching lyrics across different artists are often legitimate covers.
            yield np.where(usable, (artists << 32) | lyrics, -1)

    @staticmethod
    def group_support(seed_codes, candidate_codes, distinct_peers, ordered):
        support = np.zeros(len(candidate_codes), dtype=np.float32)
        if len(seed_codes) < 2:
            return support
        matches = (candidate_codes[:, None] == seed_codes) & (candidate_codes[:, None] >= 0)
        matched = matches.sum(axis=1)
        fraction = matched / len(seed_codes)
        dominant = (matched >= 2) & (fraction >= 0.24)
        if ordered:
            endpoint = matches[:, -2:].all(axis=1)
        else:
            endpoint = np.zeros(len(candidate_codes), dtype=bool)
        peers = (candidate_codes[:, None] == candidate_codes[:PEERS]) & distinct_peers
        peers[np.arange(PEERS), np.arange(PEERS)] = False
        corroboration = (peers.sum(axis=1) / 3).clip(max=1)
        # A second candidate can corroborate a run only if it is another recording.
        support[:] = (dominant | endpoint) * corroboration * (0.40 + 0.45 * fraction + 0.15 * endpoint)
        return support

    def signals(self, seeds, scenario, candidates):
        """Use catalog groups, observed seeds and frozen rank order to compute corrections."""
        artist = track_values(self.artists, candidates)
        seed_artist = track_values(self.artists, seeds)
        keys = tuple(self.keys(candidates, artist))
        seed_keys = tuple(self.keys(seeds, seed_artist))
        duplicate = np.zeros(len(candidates), dtype=bool)
        seen = np.zeros(len(candidates), dtype=bool)
        novel_peer = np.ones(PEERS, dtype=bool)
        distinct_peers = np.ones((len(candidates), PEERS), dtype=bool)
        for key, seed_key in zip(keys, seed_keys, strict=True):
            known = key >= 0
            _, first = np.unique(key, return_index=True)
            repeated = known.copy()
            repeated[first] = False
            duplicate |= repeated
            seen |= known & np.isin(key, seed_key[seed_key >= 0])
            novel_peer &= ~repeated[:PEERS]
            distinct_peers &= ~((key[:, None] == key[:PEERS]) & known[:, None])
        eligible = candidates >= 0
        distinct_peers &= eligible[:, None] & eligible[:PEERS] & novel_peer & ~seen[:PEERS]
        album = self.group_support(track_values(self.albums, seeds), track_values(self.albums, candidates),
                                   distinct_peers, scenario != 5)
        artist_signal = self.group_support(seed_artist, artist, distinct_peers, scenario != 5)
        # Strong album evidence already carries the same-artist signal.
        artist_signal *= 1 - album
        return duplicate, seen, album, artist_signal


def compute_rankings(ids, raw, base_order, seed_ptr, seed_ids, scenario, metadata):
    rankings = {name: np.empty((len(ids), K), np.int32) for name in PRESETS}
    if ids.shape[1] < K or not np.isfinite(raw).all():
        raise ValueError("Expected a complete finite archived validation head.")
    if np.any(ids < -1) or np.any(ids >= len(metadata.artists)):
        raise ValueError("An archived candidate is outside the metadata catalog.")
    for row, order in enumerate(base_order):
        ranked = ids[row, order]
        seeds = seed_ids[seed_ptr[row]:seed_ptr[row + 1]]
        visible = np.isin(ranked, seeds)
        if visible.any() or len(np.unique(ranked[ranked >= 0])) != np.count_nonzero(ranked >= 0):
            raise ValueError(f"Archived candidates repeat or contain visible seeds at row {row}.")
        values = raw[row, order].astype(np.float64)
        if np.any(values[1:] > values[:-1]):
            raise ValueError(f"Archived rank order disagrees with frozen scores at row {row}.")
        rankings["baseline"][row] = ranked[:K]
        duplicate, seen, album, artist = metadata.signals(seeds, scenario[row], ranked)
        span = max(values[19] - values[K - 1], 0)
        for name, (d, s, a, r) in PRESETS.items():
            if name == "baseline":
                continue
            correction = span * (a * album + r * artist - np.maximum(d * duplicate, s * seen))
            corrected = np.where(ranked >= 0, values + correction, -np.inf)
            rankings[name][row] = ranked[np.argsort(-corrected, kind="stable")[:K]]
    return rankings


def evaluate(rankings, hidden_ptr, hidden_ids, scenarios):
    discounts = 1 / np.log2(np.arange(2, K + 2))
    ideal = np.r_[0, np.cumsum(discounts)]
    baseline = rankings["baseline"]
    reports = {}
    for name, recommendations in rankings.items():
        results = np.empty((len(scenarios), 4), dtype=np.float64)
        for row, ranked in enumerate(recommendations):
            hidden = hidden_ids[hidden_ptr[row]:hidden_ptr[row + 1]]
            if not len(hidden):
                raise ValueError(f"No hidden tracks for holdout row {row}.")
            hits = np.isin(ranked, hidden)
            results[row] = (hits.dot(discounts) / ideal[min(K, len(hidden))], np.count_nonzero(hits) / len(hidden),
                            np.any(ranked != baseline[row]), np.count_nonzero(~np.isin(ranked, baseline[row])))
        result = {}
        weighted = np.zeros(4)
        for key, (scenario, weight) in enumerate(SCENARIOS.items()):
            mask = scenarios == key
            ndcg, recall, changed, replacements = means = results[mask].mean(axis=0)
            result[scenario] = {"playlists": int(mask.sum()), "ndcg_at_50": ndcg, "recall_at_50": recall,
                                "score": harmonic(ndcg, recall), "changed_order_fraction": changed,
                                "mean_tracks_replaced": replacements}
            weighted += weight / 7000 * means
        ndcg, recall, changed, replacements = weighted
        result["overall"] = {"playlists": len(scenarios), "ndcg_at_50": ndcg, "recall_at_50": recall,
                             "score": harmonic(ndcg, recall), "changed_order_fraction": changed,
                             "mean_tracks_replaced": replacements}
        reports[name] = result
    return reports


def run(root):
    feat, proc = root / "feat", root / "proc"

    def load(path):
        return np.load(path, mmap_mode="r", allow_pickle=False)

    def optional(path):
        return load(path) if path.is_file() else None

    artist_path, album_path = proc / "track_artist.npy", proc / "track_album.npy"
    song_path, lyrics_path = feat / "track_songkey.npy", proc / "track_lyrics.npy"
    metadata = MetadataHead(load(artist_path), load(album_path), optional(song_path), optional(lyrics_path))
    candidates = load(feat / f"{TAG}_val_cand.npy")
    scores = load(feat / f"{TAG}_val_pred.npy")
    if candidates.shape != (M, 300) or scores.shape != candidates.shape:
        raise ValueError("Expected the archived 10,000 by 300 v3t3 validation head.")
    tie_path = root / "replay/v3t3_order.npz"
    if tie_path.is_file():
        with load(tie_path) as ties:
            order = ties["validation_order"]
    else:
        order = np.argsort(-scores, axis=1)
    if (order.shape != scores.shape or order.dtype.kind not in "iu"
            or not np.array_equal(np.sort(order, axis=1), np.broadcast_to(np.arange(300), order.shape))):
        raise ValueError("Expected original v3t3 tie ordering for every validation playlist.")
    with load(proc / "holdout.npz") as holdout:
        seed_ptr, seed_ids, scenarios = (holdout[field] for field in ("seed_ptr", "seed_idx", "scenario"))
        scenarios = scenarios[:M]
        if (len(scenarios) != M or len(seed_ptr) <= M or seed_ptr[0] != 0 or seed_ptr[M] > len(seed_ids)
                or np.any(seed_ptr[1:M + 1] < seed_ptr[:M]) or np.any(seed_ids[:seed_ptr[M]] < 0)
                or np.any(seed_ids[:seed_ptr[M]] >= len(metadata.artists))
                or set(scenarios.tolist()) != set(range(len(SCENARIOS)))):
            raise ValueError("Expected original visible seeds for the validation playlists.")
        predictions = compute_rankings(candidates, scores, order, seed_ptr, seed_ids, scenarios, metadata)
        reports = evaluate(predictions, holdout["hid_ptr"], holdout["hid_idx"], scenarios)
    baseline = reports["baseline"]["overall"]["score"]
    archive = json.loads((feat / f"{TAG}_r3_metrics.json").read_text(encoding="utf-8"))["score"]
    if abs(baseline - archive) > 1e-12:
        raise ValueError(f"Baseline {baseline:.12f} differs from archived score {archive:.12f}.")
    channels = ("duplicate_version", "visible_version", "album", "artist")
    return {"presets": {name: dict(zip(channels, values, strict=True)) for name, values in PRESETS.items()},
            "has_song_title_key": metadata.song_keys is not None,
            "has_same_artist_lyrics_key": metadata.lyrics is not None, "validation": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "dz")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run(args.root)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".part")
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.output)
    print(json.dumps({name: measures["overall"] for name, measures in report["validation"].items()}, indent=2))


if __name__ == "__main__":
    main()
