"""Compare single-vector and spherical multi-interest retrieval at matched tail budgets."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from adapt_neural_retrieval import retrieve, seed_matrix
from interest_union import interests
from tail_ceiling import IDEAL, summarize


BASE_SIZE = 500
DEPTH = 1000
BUDGETS = (50, 100, 200)
DIRECTIONS = (.25, .60)


def discover(rows, query, old, masks, host_items, items, bias, batch):
    seeds = seed_matrix(rows, masks['seed_ptr'], masks['seed_idx'])
    infos = [interests(host_items[row[row >= 0]]) if (row >= 0).sum() >= 6 else None for row in seeds]
    active = np.asarray([record is not None and len(record[1]) >= 2 for record in infos])
    use = np.flatnonzero(active)
    initial = query[rows[use]]
    normal = np.linalg.norm(initial, axis=1, keepdims=True)
    q = torch.as_tensor(initial, device='cuda')
    baseline, _ = retrieve(q, items, bias, seeds[use], DEPTH, batch)
    experiments = {}
    for strength in DIRECTIONS:
        pairs, corrections = [], []
        for i, j in enumerate(use):
            center, centroids, mass = infos[j]
            for interest in np.argsort(-mass, kind='stable'):
                pairs.append(i)
                corrections.append(centroids[interest] - center)
        corrections = np.asarray(corrections)
        pairs = np.asarray(pairs)
        profiled = initial[pairs] + strength * normal[pairs] * corrections
        pool, _ = retrieve(torch.as_tensor(profiled, device='cuda'), items, bias, seeds[use[pairs]], BASE_SIZE, batch)
        buckets = np.r_[0, np.flatnonzero(np.diff(pairs)) + 1, len(pairs)]
        experiments[strength] = [pool[left:right].T.ravel() for left, right in zip(buckets, buckets[1:])]
    group = old[rows, :BASE_SIZE]
    return use, group, baseline, experiments


def extra_ids(walk, skip, budget):
    used = set(skip[skip >= 0])
    result = []
    for candidate in walk:
        if candidate >= 0 and candidate not in used:
            result.append(candidate)
            used.add(candidate)
            if len(result) == budget:
                break
    return np.asarray(result, dtype=np.int32)


def measures(rows, masks, fixed, plan):
    values = np.empty((len(rows), 2), np.float64)
    counts = np.zeros(len(rows), dtype=np.int32)
    for i, row in enumerate(rows):
        hidden = np.unique(masks['hid_idx'][masks['hid_ptr'][row]:masks['hid_ptr'][row + 1]])
        slate = np.r_[fixed[i], plan[i]]
        hits = np.isin(hidden, slate).sum()
        capped = min(hits, 50)
        values[i] = IDEAL[capped] / IDEAL[min(len(hidden), 50)], capped / len(hidden)
        counts[i] = len(np.unique(slate[slate >= 0]))
    report = summarize(values, masks['scenario'][rows])
    report['mean_candidate_count'] = float(counts.mean())
    return report


def evaluate(rows, mask, fixed, use, group, catalog_head, experiments, budget, strength, mode):
    slate = [g for g in group]
    added = np.full((len(rows), budget), -1, dtype=np.int32)
    for index, row in enumerate(use):
        walk = catalog_head[index] if strength == 0 else np.r_[experiments[strength][index], catalog_head[index]]
        if mode == 'matched':
            kept = group[row, :BASE_SIZE - budget]
            need = extra_ids(np.r_[walk, group[row]], np.r_[fixed[row], kept], budget)
            slate[row] = np.r_[kept, need]
        else:
            need = extra_ids(walk, np.r_[fixed[row], group[row]], budget)
            slate[row] = np.r_[group[row], need]
        added[row, :len(need)] = need
    return measures(rows, mask, fixed, slate), added


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.home() / 'dz')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--batch', type=int, default=192)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    timer = monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    root = args.root
    read = lambda relative: np.load(root / relative, mmap_mode='r', allow_pickle=False)
    queries = read('nn/out_v2/q_holdout.npy')
    older = read('nn/out_v2/holdout_ix.npy')
    v3 = read('feat/v3_holdout_cand.npy')
    mm = read('nn/out_mm/holdout_ix.npy')
    tail = read('nn/out_mm/tail_holdout_ix.npy')
    items_cpu = np.load(root / 'nn/out_v2/item_emb.npy', mmap_mode='c', allow_pickle=False)
    items_gpu = torch.as_tensor(items_cpu, device='cuda')
    bias = torch.as_tensor(read('nn/out_v2/item_bias.npy').copy(), device='cuda').half()
    with read('proc/holdout.npz') as saved:
        masks = {name: saved[name] for name in ('seed_ptr', 'seed_idx', 'hid_ptr', 'hid_idx', 'scenario')}
    print(f'Loaded catalog on GPU in {monotonic() - timer:.1f}s', flush=True)

    def window(rows):
        fixed = np.column_stack((v3[rows], mm[rows], tail[rows]))
        return fixed, discover(rows, queries, older, masks, items_cpu, items_gpu, bias, args.batch)

    def trial(rows, fixed, generated, budget, strength, mode):
        return evaluate(rows, masks, fixed, *generated, budget, strength, mode)

    dev = np.arange(63_000, 67_000)
    fixed, generated = window(dev)
    eligible_dev = len(generated[0])
    print(f'Development catalog generated in {monotonic() - timer:.1f}s', flush=True)
    development = {}
    for budget in BUDGETS:
        for strength in (0, *DIRECTIONS):
            for mode in ('matched', 'append'):
                key = f'{mode}_{budget}_{strength:g}'
                development[key], _ = trial(dev, fixed, generated, budget, strength, mode)
    chosen = max(DIRECTIONS, key=lambda strength: development[f'append_100_{strength:g}']['overall']['recall'])
    val = np.arange(10_000)
    fixed, generated = window(val)
    print(f'Validation catalog generated in {monotonic() - timer:.1f}s', flush=True)
    validation = {'existing': measures(val, masks, fixed, older[val, :BASE_SIZE])}
    for budget in BUDGETS:
        for strength in (0, chosen):
            for mode in ('matched', 'append'):
                key = f'{mode}_{budget}_{strength:g}'
                validation[key], added = trial(val, fixed, generated, budget, strength, mode)
                if budget == 100 and mode == 'append' and strength == chosen:
                    np.save(args.output / 'validation_new_candidates.npy', added, allow_pickle=False)
    report = dict(development=development, validation=validation, strength=chosen,
                  eligible_dev=eligible_dev, eligible_validation=len(generated[0]), elapsed_seconds=monotonic() - timer)
    (args.output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: result['overall'] for key, result in validation.items()}, indent=2), flush=True)


if __name__ == '__main__':
    main()
