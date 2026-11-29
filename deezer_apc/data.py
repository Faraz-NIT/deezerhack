from array import array
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
import re
import unicodedata

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy import sparse


FAMILIES = {
    "train": "train/*.parquet",
    "test": "queries/*.parquet",
    "tracks": "catalog/*.parquet",
    "audio": "audio/*.parquet",
}
# Balance the supported masking scenarios for locally supplied training data.
SCENARIOS = {
    "title_only": (True, 0, 1),
    "title_first_1": (True, 1, 1),
    "first_5": (False, 5, 1),
    "first_10": (False, 10, 1),
    "title_first_10": (True, 10, 1),
    "title_random_25": (True, 25, 1),
}


def paths(root, family):
    files = sorted(file for file in root.glob(FAMILIES[family]) if file.is_file())
    if not files and family != "audio":
        raise FileNotFoundError(f"Expected {root / FAMILIES[family]}")
    return files


def batches(files, wanted, size=32768, *, required=()):
    for file in files:
        parquet = pq.ParquetFile(file)
        names = parquet.schema_arrow.names
        missing = sorted(set(required).difference(names))
        if missing:
            raise ValueError(f"{file.name} is missing required columns: {', '.join(missing)}")
        columns = [name for name in wanted if name in names]
        yield from parquet.iter_batches(batch_size=size, columns=columns)


def column(batch, name, default=None):
    if name in batch.schema.names:
        return batch[name].to_pylist()
    return [default] * len(batch)


def normalized_title(value):
    text = unicodedata.normalize("NFKD", (value or "").casefold())
    text = "".join(char for char in text if not unicodedata.combining(char))
    words = re.findall(r"[^\W_]+", text, flags=re.UNICODE)
    return " ".join(words) or " ".join(text.split())


TITLE_BOILERPLATE = frozenset({"mix", "playlist", "playlists", "songs", "music", "musiques", "titres"})


def canonical_title(title):
    """A second lookup key for equivalent music titles and harmless title decorations."""
    text = re.sub(r"\bhip\s+hop\b", "hiphop", title)
    text = re.sub(r"\br\s+(?:(?:and|n)\s+)?b\b", "rnb", text)
    text = re.sub(r"\b(?:19)?([5-9]0)\s*s\b", r"\1s", text)
    tokens = text.split()
    first, last = 0, len(tokens)
    while last - first > 1 and tokens[first] in TITLE_BOILERPLATE:
        first += 1
    while last - first > 1 and tokens[last - 1] in TITLE_BOILERPLATE:
        last -= 1
    return " ".join(tokens[first:last])


@dataclass
class Embeddings:
    vectors: np.ndarray
    scale: np.ndarray
    magnitude: np.ndarray


@dataclass
class Catalog:
    ids: list[str]
    index: dict[str, int]
    popularity: np.ndarray
    artist: np.ndarray
    album: np.ndarray
    collaborative: Embeddings | None
    audio: Embeddings | None
    artist_names: dict[int, str] = field(default_factory=dict)


def load_embeddings(files, field, index):
    vectors = None
    scales = np.zeros(len(index), np.float32)
    magnitudes = np.zeros_like(scales)
    for batch in batches(files, ("song_id", field, field + "_scale"), size=8192):
        if field not in batch.schema.names:
            continue
        values = batch[field]
        offsets = None
        if pa.types.is_fixed_size_list(values.type):
            lengths = np.full(len(values), values.type.list_size)
        else:
            offsets = values.offsets.to_numpy()
            lengths = np.diff(offsets)
        ids = np.asarray([index.get(song, -1) for song in batch["song_id"].to_pylist()])
        if field + "_scale" in batch.schema.names:
            scale = np.asarray(batch[field + "_scale"].to_numpy(zero_copy_only=False), dtype=np.float32)
        else:
            scale = np.ones(len(values), dtype=np.float32)
        usable = values.is_valid().to_numpy(zero_copy_only=False) & (ids >= 0)
        usable &= (lengths > 0) & np.isfinite(scale) & (scale > 0)
        if not usable.any():
            continue
        width = int(lengths[usable][0]) if vectors is None else vectors.shape[1]
        if np.any(lengths[usable] != width):
            raise ValueError(f"Inconsistent {field} dimensions")
        if vectors is None:
            vectors = np.zeros((len(index), width), dtype=np.float32)
        if offsets is None:
            starts = (np.flatnonzero(usable) + values.offset) * width
        else:
            starts = offsets[:-1][usable]
        take = (starts[:, None] + np.arange(width)).ravel()
        flat = pc.take(values.values, pa.array(take))
        decoded = flat.to_numpy(zero_copy_only=False).astype(np.float32).reshape(-1, width)
        decoded *= scale[usable, None]
        magnitude = np.linalg.norm(decoded, axis=1)
        good = np.isfinite(magnitude) & (magnitude > 0)
        encoded_ids = ids[usable][good]
        vectors[encoded_ids] = decoded[good] / magnitude[good, None]
        scales[encoded_ids] = scale[usable][good]
        magnitudes[encoded_ids] = magnitude[good]
    if vectors is None:
        return None
    print(f"{field}: {np.count_nonzero(magnitudes):,} usable {vectors.shape[1]}-dimensional vectors", flush=True)
    return Embeddings(vectors, scales, magnitudes)


def load_catalog(root: Path, audio: bool, title_metadata=False, collaborative_embeddings=True):
    files = paths(root, "tracks")
    ids, index = [], {}
    popularity, artists, albums = array("i"), array("i"), array("i")
    artist_index, album_index, artist_names = {}, {}, {}
    columns = ("song_id", "popularity_rank", "artist_id", "album_id", "artist_name")
    for batch in batches(files, columns if title_metadata else columns[:-1], required=("song_id",)):
        for song, rank, artist, album, name in zip(*(column(batch, key) for key in columns)):
            if not song:
                continue
            if song in index:
                raise ValueError(f"Duplicate catalog song ID {song!r}. Check for mixed dataset releases.")
            index[song] = len(ids)
            ids.append(song)
            popularity.append(rank or 0)
            artist_code = artist_index.setdefault(artist, len(artist_index) + 1) if artist else 0
            artists.append(artist_code)
            albums.append(album_index.setdefault(album, len(album_index) + 1) if album else 0)
            if artist_code and name and artist_code not in artist_names:
                artist_names[artist_code] = normalized_title(name)
    if len(ids) < 50:
        raise ValueError("The catalog needs at least 50 tracks.")
    print(f"Catalog: {len(ids):,} tracks", flush=True)
    collaborative = load_embeddings(files, "collaborative_embedding", index) if collaborative_embeddings else None
    if audio and not paths(root, "audio"):
        raise FileNotFoundError(f"--audio requires {root / FAMILIES['audio']}")
    audio_vectors = load_embeddings(paths(root, "audio"), "audio_embedding", index) if audio else None
    return Catalog(ids, index, np.frombuffer(popularity, np.int32), np.frombuffer(artists, np.int32),
                   np.frombuffer(albums, np.int32), collaborative, audio_vectors, artist_names)


@dataclass
class Query:
    id: str
    title: str
    seeds: np.ndarray
    seed_count: int
    scenario: str
    target: np.ndarray | None = None
    target_count: int = 0
    raw_title: str | None = None
    seed_ids: list[str] | None = None
    target_ids: list[str] | None = None


def scenario_of(title, count):
    return next((name for name, (has_title, seeds, _) in SCENARIOS.items()
                 if (bool(title), count) == (has_title, seeds)), "other")


def load_queries(root, catalog, retain_ids=False):
    queries = []
    seen = set()
    files = paths(root, "test")
    for batch in batches(files, ("playlist_id", "title", "tracks"), required=("playlist_id", "tracks")):
        for pid, raw_title, raw in zip(*(column(batch, name) for name in ("playlist_id", "title", "tracks"))):
            if not pid:
                continue
            if pid in seen:
                raise ValueError(f"Duplicate test playlist ID {pid!r}")
            seen.add(pid)
            title = normalized_title(raw_title)
            seeds = list(dict.fromkeys(song for song in (raw or []) if song))
            known = np.asarray([catalog.index[song] for song in seeds if song in catalog.index], dtype=np.int32)
            query = Query(pid, title, known, len(seeds), scenario_of(title, len(seeds)))
            if retain_ids:
                query.raw_title = raw_title
                query.seed_ids = seeds
            queries.append(query)
    if not queries:
        raise ValueError("No test playlists with IDs were found.")
    return queries


def scenario_schedule(count, rng):
    weights = np.asarray([size for _, _, size in SCENARIOS.values()])
    desired = weights / weights.sum() * count
    quotas = desired.astype(int)
    quotas[np.argsort(quotas - desired)[:count - quotas.sum()]] += 1
    result = np.repeat(list(SCENARIOS), quotas).tolist()
    rng.shuffle(result)
    return result


def mask_playlist(pid, title, tracks, scenario, index, rng, raw_title=None, retain_ids=False):
    with_title, seeds, _ = SCENARIOS[scenario]
    if len(tracks) <= seeds or (with_title and not title):
        return None
    if seeds == 25:
        sampled = set(rng.choice(len(tracks), seeds, replace=False))
        visible = [song for i, song in enumerate(tracks) if i in sampled]
        hidden = [song for i, song in enumerate(tracks) if i not in sampled]
    else:
        visible, hidden = tracks[:seeds], tracks[seeds:]
    known = np.asarray([index[song] for song in visible if song in index], dtype=np.int32)
    targets = np.asarray([index[song] for song in hidden if song in index], dtype=np.int32)
    query = Query(pid, title if with_title else "", known, seeds, scenario, targets, len(hidden))
    if retain_ids:
        query.raw_title = raw_title if with_title else None
        query.seed_ids = visible
        query.target_ids = hidden
    return query


def load_training(root, catalog, rank_count, validation_count, seed, ordered=False, audit=False, retain_ids=False,
                  background_attributes=None):
    files = paths(root, "train")
    total = sum(pq.ParquetFile(file).metadata.num_rows for file in files)
    rng = np.random.default_rng(seed)
    schedule = [(False, name) for name in scenario_schedule(rank_count, rng)]
    schedule.extend((True, name) for name in scenario_schedule(validation_count, rng))
    rng.shuffle(schedule)
    pending = {name: deque() for name in SCENARIOS}
    for validation, name in schedule:
        pending[name].append(validation)
    reserve = min(max(0, total - 1), len(schedule) * 5)
    reserved_rows = set(rng.choice(total, reserve, replace=False).tolist())
    entries, offsets = array("i"), array("q", [0])
    titles, rank, validation = [], [], []
    seen = set()
    cleaning = Counter()
    mask_order = deque(sorted(SCENARIOS, key=lambda key: SCENARIOS[key][1], reverse=True))
    fields = {"favorites": "nb_favorites", "artists": "nb_distinct_artists", "albums": "nb_distinct_albums",
              "tracks": "nb_tracks"} if background_attributes is not None else {}
    attributes = {name: array("Q") for name in fields}
    for batch, start in enumerate_training(files, tuple(fields.values())):
        measures = {name: column(batch, field, 0) for name, field in fields.items()}
        for number, (pid, raw_title, raw) in enumerate(zip(batch["playlist_id"].to_pylist(),
                                                            column(batch, "title"), batch["tracks"].to_pylist()), start):
            if not pid:
                continue
            if pid in seen:
                raise ValueError(f"Duplicate training playlist ID {pid!r}. Check for mixed dataset releases.")
            seen.add(pid)
            raw_tracks = list(dict.fromkeys(song for song in (raw or []) if song))
            title = normalized_title(raw_title)
            query = None
            if number in reserved_rows:
                for scenario in mask_order:
                    if not pending[scenario]:
                        continue
                    query = mask_playlist(pid, title, raw_tracks, scenario, catalog.index, rng,
                                          raw_title=raw_title, retain_ids=retain_ids)
                    if query is not None:
                        (validation if pending[scenario].popleft() else rank).append(query)
                        break
                if query is not None:
                    mask_order.rotate(-1)
                    continue
            mapped = [catalog.index[song] for song in raw_tracks if song in catalog.index]
            if audit:
                cleaning["background_playlists"] += 1
                cleaning["no_title"] += not title
                cleaning["duplicate_or_empty_track_entries"] += len(raw or ()) - len(raw_tracks)
                cleaning["unknown_track_entries"] += len(raw_tracks) - len(mapped)
                cleaning["playlists_without_catalog_tracks"] += not mapped
            if mapped:
                if not ordered:
                    mapped.sort()
                entries.extend(mapped)
                offsets.append(len(entries))
                titles.append(title)
                for name, values in measures.items():
                    attributes[name].append(max(int(values[number - start] or 0), 0))
    item_ids = np.frombuffer(entries, np.int32)
    boundaries = np.frombuffer(offsets, np.int64)
    values = np.ones(len(item_ids), np.float32)
    if ordered:
        # Store one-based track positions alongside the track IDs to retain order in the transpose.
        for start in range(0, len(titles), 8192):
            block = boundaries[start:start + 8193]
            lo, hi = block[[0, -1]]
            values[lo:hi] = np.arange(lo + 1, hi + 1) - np.repeat(block[:-1], np.diff(block))
    matrix = sparse.csr_matrix((values, item_ids, boundaries),
                               shape=(len(titles), len(catalog.ids)))
    if not titles:
        raise ValueError("No training playlist tracks matched catalog IDs.")
    print(f"Retrieval index: {matrix.shape[0]:,} playlists and {matrix.nnz:,} tracks across playlists", flush=True)
    print(f"Masked playlists: {len(rank):,} for training, {len(validation):,} for validation", flush=True)
    if len(rank) != rank_count or len(validation) != validation_count:
        print("Some requested scenarios had too few eligible playlists in the sampled rows.", flush=True)
    if background_attributes is not None:
        background_attributes.update({name: np.frombuffer(values, np.uint64) for name, values in attributes.items()})
    return matrix, titles, rank, validation, dict(cleaning)


def enumerate_training(files, extra_columns=()):
    start = 0
    for batch in batches(files, ("playlist_id", "title", "tracks", *extra_columns), size=8192,
                         required=("playlist_id", "tracks")):
        yield batch, start
        start += len(batch)
