"""Capture ranked heads and fuse them without rebuilding either retrieval graph."""

import argparse
from dataclasses import dataclass
from hashlib import blake2b
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .__main__ import K, ranking, write_submission
from .data import load_catalog, load_queries
from .slate_fusion import HEAD, METHODS, fuse, order_by_score


def update_seed_hash(digest, seeds):
    values = np.asarray(seeds, dtype="<i4")
    digest.update(len(values).to_bytes(4, "little"))
    digest.update(values.tobytes())


def catalog_hash(ids, catalog):
    digest = blake2b(digest_size=16)
    for track in np.unique(ids):
        value = catalog.ids[int(track)].encode("utf-8")
        digest.update(len(value).to_bytes(4, "little"))
        digest.update(value)
    return digest.hexdigest()


def save_head(path, playlist_ids, offsets, ids, scores, seed_hash, track_hash):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode="w+b", dir=path.parent, prefix=path.name + ".", suffix=".part", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            np.savez_compressed(stream, playlist_ids=playlist_ids, offsets=offsets, ids=ids, scores=scores,
                                seed_hash=seed_hash, track_hash=track_hash)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def capture_top50(queries, scored, path, *, catalog=None):
    """Yield the ordinary recommendations and save scored top heads when exhausted."""
    path = Path(path)
    playlist_ids, offsets, tracks, values = [], [0], [], []
    seed_hash = blake2b(digest_size=16)
    for query, (ids, scores) in zip(queries, scored, strict=True):
        ids, scores = np.asarray(ids), np.asarray(scores)
        if (ids.ndim != 1 or scores.shape != ids.shape or ids.dtype.kind not in "iu" or scores.dtype.kind not in "iuf"
                or len(ids) < K or np.any(ids < 0) or not np.isfinite(scores).all()):
            raise ValueError(f"Invalid scored candidates for playlist {query.id!r}.")
        order = order_by_score(ids, scores, HEAD)
        head = ids[order]
        if head.max() > np.iinfo(np.int32).max or (catalog is not None and head.max() >= len(catalog.ids)):
            raise ValueError(f"Captured track IDs exceed the catalog range on playlist {query.id!r}.")
        if len(np.unique(head)) != len(head) or np.isin(head, query.seeds).any():
            raise ValueError(f"The scored head repeats tracks or contains visible seeds on playlist {query.id!r}.")
        tracks.append(head.astype(np.int32, copy=False))
        values.append(scores[order])
        playlist_ids.append(query.id)
        offsets.append(offsets[-1] + len(head))
        update_seed_hash(seed_hash, query.seeds)
        yield head[:K]
    if not playlist_ids or len(set(playlist_ids)) != len(playlist_ids):
        raise ValueError("The captured playlists must be nonempty and have distinct IDs.")
    ids = np.concatenate(tracks)
    track_hash = catalog_hash(ids, catalog) if catalog is not None else ""
    save_head(path, np.asarray(playlist_ids, dtype=np.str_), np.asarray(offsets, dtype=np.int64),
              ids, np.concatenate(values), seed_hash.hexdigest(), track_hash)
    print(f"Captured {len(ids):,} scored tracks for {len(playlist_ids):,} playlists in {path}", flush=True)


@dataclass(frozen=True)
class CapturedHead:
    playlist_ids: np.ndarray
    offsets: np.ndarray
    ids: np.ndarray
    scores: np.ndarray
    seed_hash: str
    track_hash: str

    @classmethod
    def read(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            head = cls(*(archive[name] for name in ("playlist_ids", "offsets", "ids", "scores")),
                       archive["seed_hash"].item(), archive["track_hash"].item())
        if (head.playlist_ids.ndim != 1 or not len(head.playlist_ids) or head.playlist_ids.dtype.kind != "U"
                or head.offsets.shape != (len(head.playlist_ids) + 1,) or head.offsets.dtype.kind != "i"
                or head.offsets[0] != 0 or head.offsets[-1] != len(head.ids)
                or head.ids.ndim != 1 or head.ids.dtype.kind not in "iu" or head.scores.shape != head.ids.shape
                or head.scores.dtype.kind not in "iuf" or not np.isfinite(head.scores).all()):
            raise ValueError(f"Malformed captured head in {path}.")
        sizes = np.diff(head.offsets)
        if np.any(sizes < K) or np.any(sizes > HEAD) or np.any(head.ids < 0):
            raise ValueError(f"Invalid slate sizes or track IDs in {path}.")
        return head

    def playlist(self, row):
        lo, hi = self.offsets[row:row + 2]
        return self.ids[lo:hi], self.scores[lo:hi]

    def verify(self, queries, catalog):
        if not np.array_equal(self.playlist_ids, [query.id for query in queries]):
            raise ValueError("Captured playlist IDs or order differ from the official test dataset.")
        if self.ids.max() >= len(catalog.ids):
            raise ValueError("A captured track ID is outside the dataset catalog.")
        if self.track_hash and self.track_hash != catalog_hash(self.ids, catalog):
            raise ValueError("The captured track positions differ from the dataset catalog.")
        seed_hash = blake2b(digest_size=16)
        for row, query in enumerate(queries):
            ids, _ = self.playlist(row)
            if len(np.unique(ids)) != len(ids) or np.isin(ids, query.seeds).any():
                raise ValueError(f"Captured tracks repeat or include visible seeds on playlist {query.id!r}.")
            update_seed_hash(seed_hash, query.seeds)
        if seed_hash.hexdigest() != self.seed_hash:
            raise ValueError("Captured visible seed positions differ from the official test dataset.")


def combined_predictions(left, components, queries):
    for row, query in enumerate(queries):
        ids, scores = left.playlist(row)
        for head, weight, scenario, method in components:
            if scenario is None or query.scenario == scenario:
                other_ids, other_scores = head.playlist(row)
                ids, scores = fuse(ids, scores, other_ids, other_scores, method, weight)
        yield ranking(ids, scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--method", choices=METHODS, default="boundary_score")
    parser.add_argument("--right-weight", type=float, required=True)
    parser.add_argument("--third", type=Path, help="Optional scored head to blend with the first two heads.")
    parser.add_argument("--third-weight", type=float)
    parser.add_argument("--third-scenario", help="Apply the third head only on this playlist scenario.")
    parser.add_argument("--extend", nargs=3, action="append", default=[], metavar=("HEAD", "WEIGHT", "SCENARIO"),
                        help="Blend an additional scored head, in order. Use 'all' for every scenario.")
    parser.add_argument("--extend-with-method", nargs=4, action="append", default=[],
                        metavar=("HEAD", "WEIGHT", "SCENARIO", "METHOD"),
                        help="Append a blend with its own calibration after the ordinary extensions.")
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--output", type=Path, required=True, help="Destination submission.csv path.")
    args = parser.parse_args()
    if not 0 <= args.right_weight <= 1:
        parser.error("The right weight must be between zero and one.")
    if ((args.third is None) != (args.third_weight is None)
            or (args.third_weight is not None and not 0 <= args.third_weight <= 1)
            or (args.third_scenario is not None and args.third is None)):
        parser.error("Supply both third-head arguments and a third weight between zero and one.")

    parts = [(args.right, args.right_weight, None, args.method)]
    if args.third:
        parts.append((args.third, args.third_weight, args.third_scenario, args.method))
    extensions = [(*part, args.method) for part in args.extend] + args.extend_with_method
    for path, raw_weight, scenario, method in extensions:
        try:
            weight = float(raw_weight)
        except ValueError:
            parser.error("Extension weights must be numbers from zero to one.")
        if not 0 <= weight <= 1:
            parser.error("Extension weights must be numbers from zero to one.")
        if method not in METHODS:
            parser.error(f"Unknown blend method {method!r}.")
        parts.append((Path(path), weight, None if scenario == "all" else scenario, method))

    left = CapturedHead.read(args.left)
    catalog = load_catalog(args.dataset, audio=False, collaborative_embeddings=False)
    queries = load_queries(args.dataset, catalog)
    scenarios = {query.scenario for query in queries}
    left.verify(queries, catalog)
    components = []
    for path, weight, scenario, method in parts:
        if scenario is not None and scenario not in scenarios:
            raise ValueError(f"Scenario {scenario!r} does not appear in the test queries.")
        head = CapturedHead.read(path)
        head.verify(queries, catalog)
        components.append((head, weight, scenario, method))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions = combined_predictions(left, components, queries)
    write_submission(args.output, queries, predictions, catalog)


if __name__ == "__main__":
    main()
