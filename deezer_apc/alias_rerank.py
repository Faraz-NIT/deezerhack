"""Compare fixed recording-family penalties on cached validation rankings."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from .__main__ import K, scores_for, summarize
from .alias_tracks import title_key
from .boosted_search import write_json
from .data import batches, paths
from .slate_fusion import Slate, order_by_score


HEAD = 150
STEPS = (0.03, 0.06, 0.12)
RETAINED = (1, 2)


def track_families(dataset, wanted):
    """Read artist/title keys for sorted catalog indices without loading the catalog."""
    fields = ("song_id", "artist_id", "song_title")
    families = {}
    offset = left = 0
    for batch in batches(paths(dataset, "tracks"), fields, size=65536):
        if any(name not in batch.schema.names for name in fields):
            raise ValueError("Recording calibration requires song_id, artist_id and song_title.")
        # The catalog excludes a row only when song_id is null or empty.
        valid = pc.fill_null(pc.not_equal(batch["song_id"], ""), False).to_numpy(zero_copy_only=False)
        rows = np.flatnonzero(valid)
        past = offset + len(rows)
        right = np.searchsorted(wanted, past)
        if right > left:
            positions = pa.array(rows[wanted[left:right] - offset])
            artist_ids = batch["artist_id"].take(positions).to_pylist()
            titles = batch["song_title"].take(positions).to_pylist()
            for track, artist, title in zip(wanted[left:right], artist_ids, titles, strict=True):
                if artist and (key := title_key(title)):
                    families[int(track)] = (artist, key)
        left, offset = right, past
        if right == len(wanted):
            break
    if left != len(wanted):
        raise ValueError("Some cached track IDs fall outside the supplied track metadata.")
    return families


def family_orders(head_ids, families):
    count = Counter()
    orders = np.zeros(len(head_ids), dtype=np.int16)
    for rank, track in enumerate(head_ids):
        family = families.get(int(track))
        if family is not None:
            count[family] += 1
            orders[rank] = count[family]
    return orders


def penalty_scale(head_scores):
    boundary = min(K, len(head_scores)) - 1
    return max(0.0, float(head_scores[0] - head_scores[boundary]))


def apply_recording_penalty(ids, scores, families, step, retained=1):
    """Retain all track IDs and reduce lower ranks of a repeated recording family."""
    head = order_by_score(ids, scores, HEAD)
    rank_in_family = family_orders(ids[head], families)
    demotion = np.maximum(rank_in_family - retained, 0) * (step * penalty_scale(scores[head]))
    result = np.array(scores, dtype=np.float64, copy=True)
    result[head] -= demotion
    return result


def evaluate(slate, heads, families):
    policies = {f"retain_{retained}_step_{step:.2f}": {"retained": retained, "step": step}
                for retained in RETAINED for step in STEPS}
    metrics = defaultdict(lambda: defaultdict(list))
    coverage = defaultdict(list)
    for row, (scenario, hidden) in enumerate(zip(slate.scenario, slate.target_count, strict=True)):
        ids, labels, scores = slate.playlist(row)
        head = heads[row]
        order_in_family = family_orders(ids[head], families)
        scale = penalty_scale(scores[head])
        original = head[:K]
        retrieved = labels.sum() / hidden
        choices = {"original": original}
        adjustments = {}
        for name, policy in policies.items():
            retained, step = policy["retained"], policy["step"]
            demotion = np.maximum(order_in_family - retained, 0) * (step * scale)
            if demotion.any():
                adjusted = np.array(scores, dtype=np.float64, copy=True)
                adjusted[head] -= demotion
                chosen = order_by_score(ids, adjusted, K)
            else:
                chosen = original
            choices[name] = chosen
            adjustments[name] = (len(original) - np.intersect1d(original, chosen, assume_unique=True).size,
                                 int(labels[chosen].sum()) - int(labels[original].sum()))
        support = (int((order_in_family > 0).sum()), int((order_in_family > 1).sum()),
                   int((order_in_family[:K] > 1).sum()))
        for scenario_name in ("overall", str(scenario)):
            coverage[scenario_name].append(support)
            for name, chosen in choices.items():
                metrics[name][scenario_name].append((*scores_for(labels[chosen], int(hidden)), retrieved,
                                                     *adjustments.get(name, (0, 0))))

    report = {}
    for name, groups in metrics.items():
        report[name] = {}
        for scenario, results in groups.items():
            values = np.asarray(results)
            report[name][scenario] = {**summarize(values[:, :3]), "mean_changed_at_50": float(values[:, 3].mean()),
                                      "num_affected_playlists": int(np.count_nonzero(values[:, 3])),
                                      "mean_hit_change_at_50": float(values[:, 4].mean())}
    fields = ("known_recordings_in_head", "duplicate_recordings_in_head", "duplicate_recordings_in_top50")
    support = {name: dict(zip(fields, np.mean(values, axis=0).tolist(), strict=True)) for name, values in coverage.items()}
    return report, support, policies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore/alias_rerank.json"))
    args = parser.parse_args()
    slate = Slate.read(args.cache, args.scores)
    heads = [order_by_score(ids, scores, HEAD) for ids, _, scores in map(slate.playlist, range(len(slate.scenario)))]
    wanted = np.unique(np.concatenate([slate.playlist(row)[0][head] for row, head in enumerate(heads)]))
    families = track_families(args.dataset, wanted)
    metrics, support, policies = evaluate(slate, heads, families)
    best = max(policies, key=lambda name: metrics[name]["overall"]["score"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {"best_fixed_penalty": best, "policies": policies, "head_size": HEAD,
                             "tracks_requested": int(len(wanted)), "tracks_with_recording_keys": len(families),
                             "support_means": support, "validation": metrics})
    print(f"Read {len(families):,} recording keys for {len(wanted):,} head candidates", flush=True)
    for name, groups in metrics.items():
        overall = groups["overall"]
        print(f"{name} score={overall['score']:.6f} recall={overall['recall_at_50']:.6f} "
              f"changed_playlists={overall['num_affected_playlists']}", flush=True)


if __name__ == "__main__":
    main()
