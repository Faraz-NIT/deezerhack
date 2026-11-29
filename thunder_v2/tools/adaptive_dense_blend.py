"""Tune query-dependent neural fusion above the frozen adaptive sparse gate."""

import argparse
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import xgboost as xgb

import adaptive_near_blend as sparse_policy
from export_interest_union import load_near, scored
from interest_union import InterestStore
from scenario_union import DEV, NEIGHBOR, VAL, dense_blend, predictions, test_store, write_submission
from tail_ceiling import DISCOUNT, IDEAL


FIT = np.arange(60_000, 66_000)
CONFIRM = np.arange(66_000, 70_000)
WEIGHTS = (.40, .55, .70, .85, 1.)
DEFAULT = WEIGHTS.index(.70)
FROZEN = .2266774409714323


def holdout_source(args, store, holdout, near, dll, rows):
    exclude = np.r_[VAL, FIT, CONFIRM, DEV]
    graph = near.build_graph(args.root, holdout['pl'][exclude], dll)
    ptr = np.r_[0, (holdout['seed_ptr'][rows + 1] - holdout['seed_ptr'][rows]).cumsum()].astype(np.int64)
    seeds = np.concatenate([store.seeds(row) for row in rows]).astype(np.int32)
    scenario = holdout['scenario'][rows].astype(np.uint8)
    title = np.where(near.HAS_TITLE[scenario], graph[3][holdout['pl'][rows]], -1).astype(np.int32)
    return near.retrieve_queries(dll, graph, args, ptr, seeds, scenario, title)[:4]


def frame(store, row, base, other, confidence, exact):
    left, left_scores = base
    right, right_scores = other
    seen = store.seeds(row)
    context = []
    for groups in (store.artist, store.album, store.lyrics):
        entities = groups[seen]
        context.append(len(np.unique(entities[entities >= 0])) / max(1, len(seen)))
    similarity = [np.isin(left[:n], right[:n]).mean() for n in (5, 10, 25, 50, 100)]
    coverage = [np.isin(left[:50], right).mean(), np.isin(right[:50], left).mean()]
    slopes = [scores[0] - scores[min(n, len(scores) - 1)] for scores in (left_scores, right_scores) for n in (1, 9, 49, 95)]
    return np.array([store.masks['scenario'][row], len(seen), confidence, np.log1p(exact), *context,
                     *similarity, *coverage, *slopes], dtype=np.float32)


def all_slates(store, ranker, gate, recipe, policy, near, rows, source, trees, *, original):
    generator = predictions(store, ranker, rows, use_checkpoint=original, trees=trees)
    threshold, limit = recipe['threshold'], recipe['max_action_jump']
    for i, (row, base, other) in enumerate(generator):
        ix, scores, confidence, exact = (a[i] for a in source)
        valid = ix >= 0
        profile = frame(store, row, base, other, confidence, exact)
        heads = [dense_blend(base, other, weight) for weight in WEIGHTS]
        result = np.stack([ids[:50] for ids, _ in heads])
        if valid.any() and scores[0] > 0:
            track, relevance = ix[valid], scores[valid]
            fixed = sparse_policy.frozen_action(policy, store.masks['scenario'][row], confidence)
            choices = np.full(len(heads), fixed, dtype=np.int64)
            candidate_frames = np.stack([sparse_policy.features(store, row, ids, score, track, relevance,
                                                                 confidence, exact, fixed) for ids, score in heads])
            predicted = sparse_policy.gains(gate, candidate_frames, choices)
            for j, action in enumerate(sparse_policy.decisions(predicted, choices, threshold, limit)):
                if action:
                    ids, values = heads[j]
                    result[j] = near.rank_candidates(ids, values, track, relevance, [sparse_policy.STRENGTHS[action]])[0]
        yield row, profile, result


def panel(store, ranker, gate, recipe, policy, near, rows, source, trees, *, original):
    slides = all_slates(store, ranker, gate, recipe, policy, near, rows, source, trees, original=original)
    data, gains, rankings = [], [], []
    for row, features, slates in slides:
        hidden = store.truth(row)
        hits = np.isin(slates, hidden)
        quality = np.column_stack((hits @ DISCOUNT / IDEAL[min(len(hidden), 50)], hits.sum(axis=1) / len(hidden)))
        data.append(features)
        gains.append(quality - quality[DEFAULT])
        if original:
            rankings.append(slates)
    scenarios = store.masks['scenario'][rows]
    return SimpleNamespace(frame=np.asarray(data), changes=np.asarray(gains), scenarios=scenarios,
                           counts=np.bincount(scenarios, minlength=6), baseline=np.full(len(rows), DEFAULT),
                           ranks=np.asarray(rankings))


def run(args):
    timer = monotonic()
    root = args.root
    near = load_near(root)
    folder = root / NEIGHBOR
    dll = near.library(folder / 'near_duplicate_retrieval.so')
    store = InterestStore(root)
    with np.load(root / 'proc/holdout.npz', allow_pickle=False) as a:
        holdout = {name: a[name] for name in ('pl', 'seed_idx', 'seed_ptr', 'scenario')}
    policy = json.loads((folder / 'near_duplicate_expanded_results.json').read_text())['policy']
    trees = json.loads((args.checkpoint / 'recipe.json').read_text())['trees']
    recipe = json.loads((args.adaptive / 'metrics.json').read_text())['selected']
    params = {'device': 'cpu', 'nthread': args.threads}
    ranker = xgb.Booster(model_file=str(args.checkpoint / 'model.ubj'), params=params)
    gate = xgb.Booster(model_file=str(args.adaptive / 'gate.ubj'), params=params)
    source = holdout_source(args, store, holdout, near, dll, np.r_[FIT, CONFIRM])
    print(f'Retrieved independent candidates in {monotonic() - timer:.1f}s', flush=True)
    tune = panel(store, ranker, gate, recipe, policy, near, FIT, [a[:len(FIT)] for a in source], trees, original=False)
    model = sparse_policy.fit_policy(tune, args.threads, WEIGHTS)
    confirm = panel(store, ranker, gate, recipe, policy, near, CONFIRM, [a[len(FIT):] for a in source], trees, original=False)
    gains = sparse_policy.gains(model, confirm.frame, confirm.baseline, WEIGHTS)
    attempts = {(cut, dist): sparse_policy.report_gain(confirm, sparse_policy.decisions(gains, confirm.baseline, cut, dist))
                for cut in sparse_policy.THRESHOLDS for dist in (1, 2, len(WEIGHTS))}
    chosen = max(attempts, key=lambda option: attempts[option]['estimated_score_delta'])
    confirmation = attempts[chosen]
    qualified = confirmation['estimated_score_delta'] > .00002 and confirmation['changed_gates'] >= 25
    print(f'Confirmation selected {chosen}: {confirmation} among {len(CONFIRM):,} fresh rows', flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    model.save_model(args.output / 'gate.ubj')
    with np.load(folder / 'near_duplicate_expanded_shortlists.npz', allow_pickle=False) as a:
        if not np.array_equal(a['rows'], np.r_[DEV, VAL]):
            raise ValueError('Frozen validation candidate rows differ.')
        fixed = [a[key][len(DEV):] for key in ('ids', 'scores', 'confidence', 'exact')]
    val = panel(store, ranker, gate, recipe, policy, near, VAL, fixed, trees, original=True)
    baseline = scored(store, VAL, val.ranks[:, DEFAULT])
    if not np.isclose(baseline['overall']['score'], FROZEN, rtol=0, atol=1e-12):
        raise ValueError(f'Frozen adaptive ensemble did not replay: {baseline["overall"]["score"]:.12f}')
    estimates = sparse_policy.gains(model, val.frame, val.baseline, WEIGHTS)
    choices = sparse_policy.decisions(estimates, val.baseline, *chosen)
    contender = scored(store, VAL, val.ranks[np.arange(len(VAL)), choices])
    promote = qualified and contender['overall']['score'] > max(FROZEN, args.promote_threshold)
    report = {'fit_rows': [60_000, 66_000], 'confirmation_rows': [66_000, 70_000], 'validation_rows': [0, 10_000],
              'confirmation': {f'{a:g}_{b}': value for (a, b), value in attempts.items()},
              'selected': {'threshold': chosen[0], 'max_action_jump': chosen[1], 'qualified': qualified},
              'baseline': baseline, 'contender': contender, 'weights': WEIGHTS, 'promoted': promote,
              'validation_weight_counts': np.bincount(choices, minlength=len(WEIGHTS)).tolist()}
    print(json.dumps({'baseline': baseline['overall'], 'contender': contender['overall'], 'promoted': promote}), flush=True)
    if promote:
        catalog, ids, title = test_store(root, store, args.threads)
        graph = near.build_graph(root, holdout['pl'][np.r_[VAL, DEV]], dll, extra_titles=title)
        ptr = np.ascontiguousarray(store.masks['seed_ptr'], dtype=np.int64)
        seeds = np.ascontiguousarray(store.masks['seed_idx'], dtype=np.int32)
        source = near.retrieve_queries(dll, graph, args, ptr, seeds, store.masks['scenario'], graph[-1])[:4]
        del graph
        rows = np.arange(len(ids))
        result = np.empty((len(rows), 50), dtype=np.int32)
        for row, features, slates in all_slates(store, ranker, gate, recipe, policy, near, rows, source, trees, original=True):
            prior = np.array([DEFAULT])
            predicted = sparse_policy.gains(model, features[None, :], prior, WEIGHTS)
            option = sparse_policy.decisions(predicted, prior, *chosen)[0]
            result[row] = slates[option]
        report['submission_sha256'] = write_submission(root, args.output / 'submission.csv', store, catalog, ids, result)
    (args.output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.home() / 'dz')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--adaptive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, choices=(1, 2), default=2)
    parser.add_argument('--promote-threshold', type=float, default=FROZEN)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
