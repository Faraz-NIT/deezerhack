"""Retrieve unseen Deezer songs by predicting collaborative vectors from audio."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np

from tail_ceiling import load


def unit(matrix):
    return matrix / np.maximum(np.linalg.norm(matrix, axis=-1, keepdims=True), 1e-6)


def fit_projection(audio, collab, observed, rng):
    chosen = rng.choice(observed, size=min(190_000, len(observed)), replace=False)
    fit, test = np.sort(chosen[10_000:]), np.sort(chosen[:10_000])
    if len(fit) < 20_000:
        raise ValueError("Need at least 30,000 training-split audio/collaborative pairs.")
    inputs = audio[fit].astype(np.float32)
    center = inputs.mean(axis=0)
    scale = np.maximum(inputs.std(axis=0), 1e-6)
    inputs -= center
    inputs /= scale
    target = unit(collab[fit].astype(np.float32))
    mean = target.mean(axis=0)
    target -= mean
    gram = inputs.T @ inputs
    ridge = 0.02 * len(fit)
    coefficient = np.linalg.solve(gram + ridge * np.eye(len(center), dtype=np.float32), inputs.T @ target)
    projection = ((audio[test].astype(np.float32) - center) / scale) @ coefficient + mean
    truth = unit(collab[test].astype(np.float32))
    cosine = (unit(projection) * truth).sum(axis=1).mean()
    null = (unit(mean) * truth).sum(axis=1).mean()
    return (center, scale, coefficient, mean), {"fit_tracks": len(fit), "probe_tracks": len(test),
                                                "mean_cosine": float(cosine), "mean_only_cosine": float(null)}


class GroupIndex:
    def __init__(self, groups, candidates):
        values = groups[candidates]
        order = np.argsort(values, kind="stable")
        self.items = candidates[order]
        self.groups = values[order]

    def gather(self, codes, popularity, max_per_entity=512):
        codes = np.unique(codes[codes >= 0])
        starts = np.searchsorted(self.groups, codes, side="left")
        ends = np.searchsorted(self.groups, codes, side="right")
        groups = []
        for start, end in zip(starts, ends, strict=True):
            ids = self.items[start:end]
            if len(ids) > max_per_entity:
                index = np.argpartition(popularity[ids], -max_per_entity)[-max_per_entity:]
                ids = ids[index]
            groups.append(ids)
        return np.concatenate(groups) if groups else np.empty(0, dtype=np.int32)


class ColdSource:
    def __init__(self, root):
        self.audio = load(root, "proc/audio_pca128.npy")
        self.collab = load(root, "proc/collab_i8.npy")
        self.has_audio = load(root, "proc/audio_has.npy")
        self.has_collab = load(root, "proc/collab_scale.npy") > 0
        self.artist = load(root, "proc/track_artist.npy")
        self.album = load(root, "proc/track_album.npy")
        self.popularity = load(root, "proc/track_poprank.npy")
        self.v3 = load(root, "feat/v3_holdout_cand.npy")
        with load(root, "proc/holdout.npz") as data:
            self.masks = {key: data[key] for key in ("seed_ptr", "seed_idx", "hid_ptr", "hid_idx", "scenario")}
        with load(root, "feat/item_stats.npz") as stats:
            self.count = stats["cnt"]
        self.eligible = self.has_audio & ~self.has_collab & (self.count < 10)
        candidates = np.flatnonzero(self.eligible).astype(np.int32)
        self.artist_index = GroupIndex(self.artist, candidates)
        self.album_index = GroupIndex(self.album, candidates)
        observed = np.flatnonzero(self.has_audio & self.has_collab & (self.count > 0))
        self.parameters, self.probe = fit_projection(self.audio, self.collab, observed, np.random.default_rng(887))

    def score(self, row, width):
        mask = self.masks
        seeds = mask["seed_idx"][mask["seed_ptr"][row]:mask["seed_ptr"][row + 1]]
        cseeds, aseeds = seeds[self.has_collab[seeds]], seeds[self.has_audio[seeds]]
        if not len(cseeds) and not len(aseeds):
            return np.empty(0, np.int32), {}, 0
        from_artist = self.artist_index.gather(self.artist[seeds], self.popularity)
        from_album = self.album_index.gather(self.album[seeds], self.popularity)
        ids = np.unique(np.r_[from_artist, from_album])
        ids = ids[~np.isin(ids, np.r_[seeds, self.v3[row]])]
        if not len(ids):
            return ids, {}, 0

        content = self.audio[ids].astype(np.float32)
        np.clip(content, -1e6, 1e6, out=content)
        center, scale, coefficient, mean = self.parameters
        if len(cseeds):
            projected = unit(((content - center) / scale) @ coefficient + mean)
            references = unit(self.collab[cseeds].astype(np.float32))
            song_sim = projected @ references.T
            prediction = 0.65 * song_sim.mean(axis=1) + 0.35 * song_sim.max(axis=1)
        else:
            prediction = np.zeros(len(ids), dtype=np.float32)
        if len(aseeds):
            audio_sim = unit(content) @ unit(self.audio[aseeds].astype(np.float32)).T
            sound = 0.65 * audio_sim.mean(axis=1) + 0.35 * audio_sim.max(axis=1)
        else:
            sound = np.zeros(len(ids), dtype=np.float32)
        same_album = np.isin(ids, from_album)
        # Mean and max scores encode playlist context, while album membership is an exact entity match.
        raw = {"audio": sound + .10 * same_album, "latent": prediction + .10 * same_album,
               "joint": .5 * sound + .5 * prediction + .10 * same_album}
        results = {}
        for method, scores in raw.items():
            chosen = np.argsort(-scores, kind="stable")[:width]
            results[method] = ids[chosen], scores[chosen]
        return ids, results, len(ids)


def screen(source, rows, width):
    methods = ("audio", "latent", "joint")
    output_ids = {k: np.full((len(rows), width), -1, dtype=np.int32) for k in methods}
    output_scores = {k: np.full((len(rows), width), np.nan, dtype=np.float32) for k in methods}
    raw = {name: np.zeros(6, dtype=np.float64) for name in ("all_truth", "eligible_truth", "eligible_novel_truth", "pool", "queries", *methods)}
    masks = source.masks
    for slot, row in enumerate(rows):
        truth = np.unique(masks["hid_idx"][masks["hid_ptr"][row]:masks["hid_ptr"][row + 1]])
        eligible = truth[source.eligible[truth]]
        unseen = eligible[~np.isin(eligible, source.v3[row])]
        pool, retrieved, _ = source.score(row, width)
        code = masks["scenario"][row]
        raw["queries"][code] += 1
        raw["all_truth"][code] += len(truth)
        raw["eligible_truth"][code] += len(eligible)
        raw["eligible_novel_truth"][code] += len(unseen)
        raw["pool"][code] += np.isin(unseen, pool).sum()
        for name, (ids, scores) in retrieved.items():
            count = len(ids)
            output_ids[name][slot, :count] = ids
            output_scores[name][slot, :count] = scores
            raw[name][code] += np.isin(unseen, ids).sum()
    return {name: counts.astype(int).tolist() for name, counts in raw.items()}, output_ids, output_scores


def global_screen(source, rows, width, *, batch=128):
    import torch

    torch.manual_seed(887)
    torch.set_num_threads(1)
    gallery_ids = np.flatnonzero(source.eligible).astype(np.int32)
    dim = source.audio.shape[1]
    device = "cuda"
    gallery = torch.empty((len(gallery_ids), 2 * dim), dtype=torch.float16, device=device)
    center, scale, coefficient, mean = (torch.as_tensor(a, device=device) for a in source.parameters)
    for start in range(0, len(gallery), 32768):
        ids = gallery_ids[start:start + 32768]
        raw = torch.as_tensor(source.audio[ids], device=device).float()
        prediction = ((raw - center) / scale) @ coefficient
        gallery[start:start + len(raw), :dim] = torch.nn.functional.normalize(prediction, dim=1)
        gallery[start:start + len(raw), dim:] = torch.nn.functional.normalize(raw, dim=1)
    print(f"GPU gallery has {len(gallery):,} rare or cold tracks", flush=True)

    masks = source.masks
    query = np.zeros((len(rows), 2 * dim), dtype=np.float32)
    metric_names = ("truth", "eligible", "same_artist_hits", "novel_out_of_artist_hits", "novel_all_hits")
    scenarios = np.zeros((6, len(metric_names)), dtype=np.int64)
    outputs = np.full((len(rows), width), -1, dtype=np.int32)
    scores = np.full((len(rows), width), np.nan, dtype=np.float32)
    for slot, row in enumerate(rows):
        seeds = masks["seed_idx"][masks["seed_ptr"][row]:masks["seed_ptr"][row + 1]]
        cseeds, aseeds = seeds[source.has_collab[seeds]], seeds[source.has_audio[seeds]]
        if len(cseeds):
            vectors = unit(source.collab[cseeds].astype(np.float32)) - np.asarray(source.parameters[-1])
            query[slot, :dim] = .65 * unit(vectors.mean(axis=0))
        if len(aseeds):
            vectors = unit(source.audio[aseeds].astype(np.float32))
            query[slot, dim:] = .35 * unit(vectors.mean(axis=0))
    query = torch.as_tensor(query, dtype=torch.float16, device=device)
    for start in range(0, len(rows), batch):
        block = rows[start:start + batch]
        vectors = query[start:start + len(block)]
        values, positions = torch.topk(vectors @ gallery.T, min(4 * width, len(gallery)), dim=1)
        ids = gallery_ids[positions.cpu().numpy()]
        values = values.float().cpu().numpy()
        for i, row in enumerate(block):
            item = start + i
            scenario = masks["scenario"][row]
            truth = np.unique(masks["hid_idx"][masks["hid_ptr"][row]:masks["hid_ptr"][row + 1]])
            scenarios[scenario, 0] += len(truth)
            scenarios[scenario, 1] += source.eligible[truth].sum()
            if not np.any(values[i]):
                continue
            seeds = masks["seed_idx"][masks["seed_ptr"][row]:masks["seed_ptr"][row + 1]]
            artists = source.artist[seeds]
            valid = ~np.isin(ids[i], np.r_[seeds, source.v3[row]])
            same = np.isin(source.artist[ids[i]], artists[artists >= 0])
            broad = ids[i, valid][:width]
            away = valid & ~same
            novel, novel_scores = ids[i, away][:width], values[i, away][:width]
            scenarios[scenario, 2] += np.isin(ids[i, valid & same][:width], truth).sum()
            scenarios[scenario, 3] += np.isin(novel, truth).sum()
            scenarios[scenario, 4] += np.isin(broad, truth).sum()
            outputs[item, :len(novel)] = novel
            scores[item, :len(novel)] = novel_scores
        if start and start // batch % 25 == 0:
            print(f"GPU search evaluated {start:,}/{len(rows):,} playlists", flush=True)
    return dict(zip(metric_names, scenarios.T.tolist(), strict=True)), outputs, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--global-search", action="store_true", help="Run full-catalog out-of-artist search on CUDA.")
    args = parser.parse_args()
    if args.width < 50:
        parser.error("Candidate width must be at least 50 tracks.")
    started = monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    source = ColdSource(args.root)
    print(f"Fit the catalog projection in {monotonic() - started:.1f}s: {source.probe}", flush=True)
    if args.global_search:
        # Precommit the query mixture before evaluating the separate validation window.
        development, did, dsc = global_screen(source, np.arange(50_000, 60_000), args.width)
        validation, vid, vsc = global_screen(source, np.arange(10_000), args.width)
        selected = "global_out_of_artist"
    else:
        development, did, dsc = screen(source, np.arange(50_000, 60_000), args.width)
        selected = max(("audio", "latent", "joint"), key=lambda name: sum(development[name]))
        print(f"Development selected {selected} with {sum(development[selected]):,} novel hidden hits", flush=True)
        validation, vid, vsc = screen(source, np.arange(10_000), args.width)
        did, dsc, vid, vsc = did[selected], dsc[selected], vid[selected], vsc[selected]
    np.savez_compressed(args.output / "cold_candidates.npz", development_ids=did, development_scores=dsc,
                        validation_ids=vid, validation_scores=vsc)
    report = {"projection_probe": source.probe, "development": development, "validation": validation,
              "method": selected, "source_items": int(source.eligible.sum()), "elapsed_seconds": monotonic() - started}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
