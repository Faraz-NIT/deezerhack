"""Replay validation ranks and export the frozen multi-interest benchmark to CSV."""

import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import xgboost as xgb

from interest_union import InterestStore
from scenario_union import DEV, NEIGHBOR, VAL, dense_blend, predictions, test_store, write_submission
from tail_ceiling import DISCOUNT, IDEAL, SCENARIOS, summarize
from train_neural_union import HEAD


def rank(store, model, rows, trees, weight, *, original, width=HEAD):
    indices = np.full((len(rows), width), -1, dtype=np.int32)
    scores = np.full((len(rows), width), -np.inf, dtype=np.float64)
    for i, (_, base, learned) in enumerate(predictions(store, model, rows, use_checkpoint=original, trees=trees)):
        ids, values = dense_blend(base, learned, weight)
        length = min(width, len(ids))
        if length < 50:
            raise ValueError('A prediction has fewer than 50 valid tracks.')
        indices[i, :length] = ids[:length]
        scores[i, :length] = values[:length]
    return indices, scores


def scored(store, rows, predictions):
    metrics = np.empty((len(rows), 2), dtype=np.float64)
    for i, row in enumerate(rows):
        truth = store.truth(row)
        hits = np.isin(predictions[i, :50], truth)
        metrics[i] = hits @ DISCOUNT / IDEAL[min(len(truth), 50)], hits.sum() / len(truth)
    return summarize(metrics, store.masks['scenario'][rows])


def load_near(root):
    # The source directory also has a native ctypes library with the same basename.
    path = root / NEIGHBOR / 'near_duplicate_retrieval.py'
    spec = importlib.util.spec_from_file_location('neighbor_continuations', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def near_blend(store, model, rows, ordinary, sparse, policy, near, trees, weight, *, original):
    scenarios = store.masks['scenario'][rows]
    strengths = [policy[SCENARIOS[scenario]] for scenario in scenarios]
    active = np.asarray([rule['blend_weight'] if confidence >= rule['min_confidence'] else 0
                         for rule, confidence in zip(strengths, sparse[2], strict=True)])
    selected = np.flatnonzero(active > 0)
    ranked = ordinary[:, :50].copy()
    heads = predictions(store, model, rows[selected], use_checkpoint=original, trees=trees)
    for row, (_, base, learned) in zip(selected, heads, strict=True):
        ids, scores = dense_blend(base, learned, weight)
        ranked[row] = near.rank_candidates(ids, scores, sparse[0][row], sparse[1][row], [active[row]])[0]
    return ranked, len(selected)


def combine(args, store, model, trees, weight):
    near = load_near(args.root)
    folder = args.root / NEIGHBOR
    policy = json.loads((folder / 'near_duplicate_expanded_results.json').read_text())['policy']
    with np.load(folder / 'near_duplicate_expanded_shortlists.npz', allow_pickle=False) as archive:
        if not np.array_equal(archive['rows'], np.r_[DEV, VAL]):
            raise ValueError('The frozen sparse candidates use different validation rows.')
        sparse = [archive[label] for label in ('ids', 'scores', 'confidence')]
    results = {}
    for scope, rows, period, original in (('crosscheck', DEV, slice(len(DEV)), False),
                                         ('validation', VAL, slice(len(DEV), None), True)):
        with np.load(args.checkpoint / f'{scope}_ranks.npz', allow_pickle=False) as archive:
            if not np.array_equal(archive['rows'], rows):
                raise ValueError(f'Cached {scope} ranks use different validation rows.')
            ordinary = archive['ids']
        ranked, eligible = near_blend(store, model, rows, ordinary, [a[period] for a in sparse], policy, near,
                                     trees, weight, original=original)
        results[scope] = {'baseline': scored(store, rows, ordinary),
                          'combined': scored(store, rows, ranked), 'eligible': eligible}
    combined = results['validation']['combined']['overall']
    results['recipe'] = {'fit': [50_000, 56_000], 'tune': [56_000, 60_000], 'crosscheck': [70_000, 80_000],
                         'trees': trees, 'interest_union_weight': weight, 'frozen_residual_weight': 1 - weight,
                         'near_duplicate': policy}
    print(json.dumps({key: {k: r[k]['overall'] for k in ('baseline', 'combined')} for key, r in results.items()
                      if key != 'recipe'}), flush=True)
    promoted = all((combined['score'] > args.promote_threshold,
                    results['crosscheck']['combined']['overall']['score'] > results['crosscheck']['baseline']['overall']['score']))
    results['promoted'] = promoted
    (args.checkpoint / 'combined_report.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    if not promoted:
        return
    catalog, playlist_ids, title = test_store(args.root, store, args.threads)
    rows = np.arange(len(playlist_ids))
    with np.load(args.root / 'proc/holdout.npz', allow_pickle=False) as holdout:
        excluded = holdout['pl'][np.r_[VAL, DEV]]
    dll = near.library(folder / 'near_duplicate_retrieval.so')
    graph = near.build_graph(args.root, excluded, dll, extra_titles=title)
    ptr = np.ascontiguousarray(store.masks['seed_ptr'], dtype=np.int64)
    ids = np.ascontiguousarray(store.masks['seed_idx'], dtype=np.int32)
    sparse = near.retrieve_queries(dll, graph, SimpleNamespace(threads=args.threads), ptr, ids,
                                   store.masks['scenario'], graph[-1])
    del graph
    ordinary, _ = rank(store, model, rows, trees, weight, original=True, width=50)
    ranked, _ = near_blend(store, model, rows, ordinary, sparse, policy, near, trees, weight, original=True)
    results['submission_sha256'] = write_submission(args.root, args.submission, store, catalog, playlist_ids, ranked)
    (args.checkpoint / 'combined_report.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.home() / 'dz')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--submission', type=Path, required=True)
    parser.add_argument('--threads', type=int, choices=(1, 2, 3), default=2)
    parser.add_argument('--add-near', action='store_true', help='Replay existing multi-interest rank caches with the fixed sparse blend')
    parser.add_argument('--promote-threshold', type=float, default=.2261562484)
    args = parser.parse_args()
    metrics = json.loads((args.checkpoint / 'metrics.json').read_text(encoding='utf-8'))
    selected = metrics['selected']
    count, strength = selected.split('_')
    count, strength = int(count), float(strength)
    model = xgb.Booster(model_file=str(args.checkpoint / 'model.ubj'), params={'device': 'cpu', 'nthread': args.threads})
    if model.num_features() != 52 or model.num_boosted_rounds() < count:
        raise ValueError('The ranker weights do not match the selected multi-interest recipe.')
    store = InterestStore(args.root)
    if args.add_near:
        combine(args, store, model, count, strength)
        return
    fixed = np.arange(10_000)
    dev = np.arange(70_000, 80_000)
    indices, scores = rank(store, model, fixed, count, strength, original=True)
    validation = scored(store, fixed, indices)
    expected = metrics['validation'][selected]['overall']['score']
    actual = validation['overall']['score']
    if not np.isclose(expected, actual, rtol=0, atol=1e-12):
        raise ValueError(f'Replay changed validation from {expected:.12f} to {actual:.12f}.')
    np.savez_compressed(args.checkpoint / 'validation_ranks.npz', rows=fixed, ids=indices, scores=scores)
    print(f'Replayed validation at {actual:.10f}', flush=True)
    dev_ids, dev_scores = rank(store, model, dev, count, strength, original=False)
    dev_score = scored(store, dev, dev_ids)['overall']
    np.savez_compressed(args.checkpoint / 'crosscheck_ranks.npz', rows=dev, ids=dev_ids, scores=dev_scores)
    print(f'Wrote independent 10,000-query score cache at {dev_score["score"]:.10f}', flush=True)
    catalog, playlist_ids, _ = test_store(args.root, store, args.threads)
    ranked, _ = rank(store, model, np.arange(len(playlist_ids)), count, strength, original=True)
    digest = write_submission(args.root, args.submission, store, catalog, playlist_ids, ranked[:, :50].copy())
    recipe = {'dataset': 'Deezer', 'fit': metrics['fit'], 'development_rows': metrics['development_rows'],
              'crosscheck_rows': [70_000, 80_000], 'validation_rows': [0, 10_000], 'trees': count,
              'dense_union_weight': strength, 'frozen_residual_weight': 1 - strength,
              'validation': validation['overall'], 'crosscheck': dev_score, 'submission_sha256': digest}
    (args.checkpoint / 'recipe.json').write_text(json.dumps(recipe, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
