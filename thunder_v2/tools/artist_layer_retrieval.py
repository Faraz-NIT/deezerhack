"""Retrieve precise tracks inside the artists and albums supported by playlist context."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np

from replay_native_depth import DEV, VAL
from tail_ceiling import IDEAL, load, summarize


WIDTH = 200
BUDGETS = (50, 100, 200)
MODES = ("native_deep", "artist_native", "artist_audio", "artist_rare_reserve")
NEAR = "experiment_parallel/goal026/retrieval/near_duplicate_expanded_shortlists.npz"


def levels(groups, counts):
    ids = np.flatnonzero(groups >= 0).astype(np.int32)
    order = np.lexsort((ids, -counts[ids], groups[ids]))
    ids = ids[order]
    offsets = np.r_[0, np.cumsum(np.bincount(groups[ids], minlength=int(groups.max(initial=-1))+1))]
    return ids, offsets


def norm(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-6)


def valid(values, count):
    first = values[:count]
    return first[first >= 0]


class Catalog:
    def __init__(self, root):
        self.groups = (load(root, "proc/track_artist.npy"), load(root, "proc/track_album.npy"))
        with load(root, "feat/item_stats.npz") as values:
            self.count = np.asarray(values["cnt"], dtype=np.int64)
        self.links = [levels(groups, self.count) for groups in self.groups]
        self.query = load(root, "nn/out_v2/q_holdout.npy")
        self.item = load(root, "nn/out_v2/item_emb.npy")
        self.bias = load(root, "nn/out_v2/item_bias.npy")
        self.audio = load(root, "proc/audio_pca128.npy")
        self.has_audio = np.asarray(load(root, "proc/audio_has.npy"), dtype=bool)
        self.v3 = load(root, "feat/v3_holdout_cand.npy")
        self.nn2 = load(root, "nn/out_v2/holdout_ix.npy")
        self.mm = load(root, "nn/out_mm/holdout_ix.npy")
        self.mm_tail = load(root, "nn/out_mm/tail_holdout_ix.npy")
        if any(len(a) != len(self.count) for a in (*self.groups, self.item, self.audio, self.has_audio, self.bias)):
            raise ValueError("The artist/album catalog mappings do not align.")
        if self.query.shape != (110_000, self.item.shape[1]) or self.audio.shape[1] != 128:
            raise ValueError("The exact tower vectors or audio PCA have changed.")

    def context(self, row, seeds, scenario, near_ids, confidence):
        primary = valid(self.nn2[row], 130)
        multimodal = valid(self.mm[row], 110)
        near = valid(near_ids, 55) if confidence > .68 else np.empty(0, dtype=np.int32)
        known = (3.1 if len(seeds) >= 2 else 2.0) * np.ones(len(seeds), dtype=np.float32)
        if scenario != 5:
            known *= .96 ** np.arange(len(seeds) - 1, -1, -1)
        votes = [known, .92 / (1 + .16 * np.arange(len(primary))) ** .72,
                 .62 / (1 + .16 * np.arange(len(multimodal))) ** .72,
                 (1.35 * confidence) / (1 + .11 * np.arange(len(near))) ** .62]
        evidence = np.concatenate((seeds, primary, multimodal, near))
        weight = np.concatenate(votes).astype(np.float32)
        stable = np.r_[valid(self.v3[row], 600), valid(self.nn2[row], 500), valid(self.mm[row], 500),
                       valid(self.mm_tail[row], 300), near, seeds]
        return evidence, weight, stable

    def layer(self, evidence, weights, known_tracks, kind):
        group = self.groups[kind]
        ids, ptr = self.links[kind]
        tracks, bonus, local_audio = [], [], []
        evidence_groups = group[evidence]
        valid_group = evidence_groups >= 0
        entities, inverse = np.unique(evidence_groups[valid_group], return_inverse=True)
        if not len(entities):
            empty = np.empty(0, dtype=np.int32)
            return empty, np.empty(0, dtype=np.float32), np.empty((0, self.audio.shape[1]), dtype=np.float32)
        size = ptr[entities + 1] - ptr[entities]
        evidence_weight = np.bincount(inverse, weights=weights[valid_group]) / np.log2(3 + size) ** (.67 if kind == 0 else .34)
        contained = group[known_tracks]
        has_seed = np.isin(entities, contained)
        evidence_weight *= np.where(has_seed, 1.15 if kind == 0 else 1.34, 1.0)
        order = np.argsort(-evidence_weight, kind="stable")[:(9 if kind == 0 else 8)]
        for i in order:
            entity = entities[i]
            # Keep the whole disjoint album where possible and cap very large discographies.
            cap = 650 if kind == 0 else 170
            selected = ids[ptr[entity]:min(ptr[entity]+cap, ptr[entity + 1])]
            relative = evidence_weight[i] / max(evidence_weight[order[0]], 1e-8)
            level_score = np.log(.14 + .86 * relative) * (1.65 if kind == 0 else 1.9)
            if kind == 1:
                level_score += .2 if has_seed[i] else -.25
            within = (evidence_groups == entity) & self.has_audio[evidence]
            source = evidence[within]
            source_w = weights[within]
            prototype = (norm(np.average(norm(self.audio[source].astype(np.float32)), weights=source_w, axis=0))
                         if len(source) else np.zeros(self.audio.shape[1], dtype=np.float32))
            tracks.append(selected)
            bonus.append(np.full(len(selected), level_score, dtype=np.float32))
            local_audio.append(np.broadcast_to(prototype, (len(selected), len(prototype))))
        return np.concatenate(tracks), np.concatenate(bonus), np.concatenate(local_audio)

    def search(self, row, evidence, weights, seeds, fixed):
        artists, artist_score, artist_audio = self.layer(evidence, weights, seeds, 0)
        albums, album_score, album_audio = self.layer(evidence, weights, seeds, 1)
        tracks = np.r_[artists, albums]
        keep = ~np.isin(tracks, fixed)
        tracks = tracks[keep]
        if not len(tracks):
            return [np.empty(0, dtype=np.int32)] * 3
        lift = np.r_[artist_score, album_score][keep]
        sound = np.concatenate((artist_audio, album_audio))[keep]
        unique, relation = np.unique(tracks, return_inverse=True)
        audio = norm(self.audio[unique].astype(np.float32))
        audio_match = (audio[relation] * sound).sum(axis=1)
        audio_match[~self.has_audio[tracks]] = 0
        native = self.item[unique].astype(np.float32) @ self.query[row] + self.bias[unique]
        best_group = np.full(len(unique), -np.inf, dtype=np.float32)
        best_audio = best_group.copy()
        np.maximum.at(best_group, relation, lift)
        np.maximum.at(best_audio, relation, lift + 1.65 * audio_match)
        rank_base = unique[np.argsort(-(native + best_group), kind="stable")[:WIDTH]]
        rank_audio = unique[np.argsort(-(native + best_audio), kind="stable")[:WIDTH]]
        desirability = native + best_audio - .4 * np.log1p(self.count[unique])
        under = self.count[unique] <= 25
        trailing = unique[under][np.argsort(-desirability[under], kind="stable")[:WIDTH]]
        # Alternate the audio head with a catalog-tail candidate every third slot.
        alternated = [*rank_audio[:2]]
        for i, track in enumerate(rank_audio[2:], 2):
            if i % 2 == 0 and i // 2 - 1 < len(trailing):
                alternated.append(trailing[i // 2 - 1])
            alternated.append(track)
        return rank_base, rank_audio, np.asarray(list(dict.fromkeys(alternated))[:WIDTH], dtype=np.int32)


def fill(before, fallback, width):
    if width <= 0:
        return np.empty(0, dtype=np.int32)
    seen = set()
    out = []
    for track in np.r_[before, fallback]:
        if int(track) >= 0 and int(track) not in seen:
            seen.add(int(track))
            out.append(int(track))
            if len(out) == width:
                break
    return np.asarray(out, dtype=np.int32)


def metrics(truth, selected):
    has = np.isin(truth, selected)
    count = min(50, has.sum())
    return IDEAL[count] / IDEAL[min(len(truth), 50)], count / len(truth)


def run(args):
    timer = monotonic()
    root = args.root
    catalog = Catalog(root)
    print(f"Indexed artist and album catalogs in {monotonic()-timer:.1f}s", flush=True)
    rows = np.r_[DEV, VAL]
    with np.load(args.native, allow_pickle=False) as native:
        if not np.array_equal(native["rows"], rows):
            raise ValueError("The equal-budget control uses a different split.")
        deep = native["ids"]
    with load(root, NEAR) as source:
        if not np.array_equal(source["rows"], rows):
            raise ValueError("The sparse artist evidence uses a different split.")
        sparse, confidence = source["ids"], source["confidence"]
    with load(root, "proc/holdout.npz") as archive:
        mask = {key: archive[key] for key in ("seed_ptr", "seed_idx", "hid_ptr", "hid_idx", "scenario")}
    scenarios = mask["scenario"][rows]
    scores = np.empty((len(rows), len(MODES), len(BUDGETS), 2), dtype=np.float64)
    baseline = np.empty((len(rows), 2))
    saves = np.full((len(MODES), len(rows), WIDTH), -1, dtype=np.int32)
    proposed = np.full((len(MODES) - 1, len(rows), WIDTH), -1, dtype=np.int32)
    tail_seen = np.zeros((len(rows), len(MODES)), dtype=np.int32)
    capacity = np.zeros(len(rows), dtype=np.int32)
    for i, (row, scenario) in enumerate(zip(rows, scenarios, strict=True)):
        seeds = mask["seed_idx"][mask["seed_ptr"][row]:mask["seed_ptr"][row + 1]]
        truth = np.unique(mask["hid_idx"][mask["hid_ptr"][row]:mask["hid_ptr"][row + 1]])
        evidence, weights, fixed = catalog.context(row, seeds, scenario, sparse[i], confidence[i])
        fallback = fill(deep[i][~np.isin(deep[i], fixed)], [], WIDTH)
        capacity[i] = len(fallback)
        additions = catalog.search(row, evidence, weights, seeds, fixed)
        base_match = np.isin(truth, fixed)
        baseline[i] = metrics(truth, fixed)
        for k, proposal in enumerate((fallback, *additions)):
            full = fill(proposal, fallback, len(fallback))
            saves[k, i, :len(full)] = full
            if k:
                proposed[k - 1, i, :len(proposal)] = proposal
            for j, budget in enumerate(BUDGETS):
                scores[i, k, j] = metrics(truth, np.r_[fixed, full[:budget]])
            tail_seen[i, k] = np.count_nonzero(~base_match & (catalog.count[truth] <= 25) & np.isin(truth, full[:100]))
        if (i+1) % 2500 == 0:
            print(f"Scored {i+1:,}/{len(rows):,} playlists in {monotonic()-timer:.1f}s", flush=True)
    fit_end, dev_end = len(DEV) // 2, len(DEV)
    development = summarize_grid(scores[:fit_end], scenarios[:fit_end])
    chosen = max(MODES, key=lambda name: development[f"{name}_100"]["overall"]["recall"])
    confirmation = summarize_grid(scores[fit_end:dev_end], scenarios[fit_end:dev_end])
    validation = summarize_grid(scores[dev_end:], scenarios[dev_end:])
    validation["existing"] = summarize(baseline[dev_end:], scenarios[dev_end:])
    print(f"Independent development selected {chosen}", flush=True)
    report = {"selection_rows": [int(DEV[0]), int(DEV[fit_end])], "confirmation_rows": [int(DEV[fit_end]), int(DEV[-1])+1],
              "validation_rows": [0, len(VAL)], "selected_mode": chosen, "budgets": BUDGETS,
              "development": development, "confirmation": confirmation, "validation": validation,
              "validation_rows_with_full_novel_budget": int((capacity[dev_end:] == WIDTH).sum()),
              "validation_new_rare_hidden_hits_at100": dict(zip(MODES, tail_seen[dev_end:].sum(axis=0).tolist(), strict=True)),
              "seconds": monotonic() - timer}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(args.output / "candidates.npz", rows=rows, additions=saves, entity_only=proposed, modes=np.asarray(MODES))
    print(json.dumps({name: value["overall"] for name, value in validation.items()}), flush=True)


def summarize_grid(scores, scenarios):
    return {f"{name}_{budget}": summarize(scores[:, i, j], scenarios)
            for i, name in enumerate(MODES) for j, budget in enumerate(BUDGETS)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
