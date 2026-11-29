"""Calibrate playlist-neighbor strength around the frozen multi-interest ranker."""

import argparse
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import xgboost as xgb

from export_interest_union import load_near, scored
from interest_union import InterestStore
from scenario_union import DEV, NEIGHBOR, VAL, dense_blend, predictions, test_store, write_submission
from tail_ceiling import DISCOUNT, IDEAL, SCENARIOS, WEIGHTS


FIT = np.arange(80_000, 100_000)
CONFIRM = np.arange(100_000, 110_000)
STRENGTHS = (0., .075, .15, .225, .30, .45)
THRESHOLDS = (0., .0005, .001, .0025, .005, .01)
METRIC_GRADIENT = np.array([.40, .60])
FROZEN = .22636447478475127


def frozen_action(policy, scenario, confidence):
    gate = policy[SCENARIOS[scenario]]
    weight = gate['blend_weight'] if confidence >= gate['min_confidence'] else 0.
    return STRENGTHS.index(weight)


def features(store, row, dense, dense_scores, near, near_scores, confidence, exact, baseline):
    s = near_scores / near_scores[0]
    peak = np.flatnonzero(np.isin(dense, near[:10]))
    seen = store.seeds(row)
    artist = store.artist[seen]
    album = store.album[seen]
    ratios = []
    for groups, observed in ((store.artist, artist), (store.album, album)):
        observed = observed[observed >= 0]
        ratios.extend((np.isin(groups[near[:50]], observed).mean(),
                       np.isin(groups[dense[:50]], observed).mean()))
    return np.array([store.masks['scenario'][row], confidence, np.log1p(exact), baseline,
                     np.log1p(near_scores[0]), len(near) / 160, s[:5].mean(), s[:15].mean(), s[:50].mean(),
                     np.isin(near[:10], dense[:25]).mean(), np.isin(near[:25], dense[:50]).mean(),
                     np.isin(near[:50], dense[:100]).mean(), (peak.min() if len(peak) else 240) / 240,
                     dense_scores[0] - dense_scores[9], dense_scores[0] - dense_scores[49],
                     *ratios, len(np.unique(artist[artist >= 0])) / max(len(seen), 1)], dtype=np.float32)


def slate_iterator(store, model, rows, source, policy, near, trees, weight, *, original):
    supported = np.flatnonzero((source[0][:, 0] >= 0) & (source[1][:, 0] > 0))
    heads = predictions(store, model, rows[supported], use_checkpoint=original, trees=trees)
    for i, (row, base, learned) in zip(supported, heads, strict=True):
        dense_ids, dense_scores = dense_blend(base, learned, weight)
        valid = source[0][i] >= 0
        ix, sc = source[0][i, valid], source[1][i, valid]
        confidence, exact = source[2][i], source[3][i]
        baseline = frozen_action(policy, store.masks['scenario'][row], confidence)
        frame = features(store, row, dense_ids, dense_scores, ix, sc, confidence, exact, baseline)
        slates = near.rank_candidates(dense_ids, dense_scores, ix, sc, STRENGTHS)
        slates[0] = dense_ids[:50]
        yield i, row, baseline, frame, slates


def evaluation(store, model, rows, sparse, policy, near, trees, weight, *, original):
    eligible, baseline, X, changes, ranks = [], [], [], [], []
    for i, row, fixed, frame, slates in slate_iterator(store, model, rows, sparse, policy, near, trees,
                                                       weight, original=original):
        hidden = store.truth(row)
        hits = np.isin(slates, hidden)
        values = np.column_stack((hits @ DISCOUNT / IDEAL[min(len(hidden), 50)], hits.sum(axis=1) / len(hidden)))
        eligible.append(i)
        baseline.append(fixed)
        X.append(frame)
        changes.append(values - values[fixed])
        if original:
            ranks.append(slates)
    indices = np.asarray(eligible, dtype=np.int64)
    scenarios = store.masks['scenario'][rows]
    return SimpleNamespace(indices=indices, scenarios=scenarios[indices], counts=np.bincount(scenarios, minlength=6),
                           baseline=np.asarray(baseline), frame=np.asarray(X), changes=np.asarray(changes),
                           ranks=np.asarray(ranks))


def fit_policy(panel, threads, actions=STRENGTHS):
    # Include blend strength as a feature so every action can share the same regularized model.
    states = np.repeat(panel.frame, len(actions), axis=0)
    action = np.tile(np.array(actions, dtype=np.float32), len(panel.frame))
    utility = (panel.changes @ METRIC_GRADIENT).ravel()
    train = xgb.DMatrix(np.column_stack((states, action)), label=utility, nthread=threads)
    settings = {'objective': 'reg:squarederror', 'max_depth': 2, 'min_child_weight': 120, 'eta': .07,
                'subsample': .80, 'lambda': 15, 'nthread': threads, 'tree_method': 'hist', 'seed': 2117}
    return xgb.train(settings, train, num_boost_round=48)


def gains(policy, frame, baseline, actions=STRENGTHS):
    states = np.repeat(frame, len(actions), axis=0)
    action = np.tile(np.array(actions, dtype=np.float32), len(frame))
    values = policy.inplace_predict(np.column_stack((states, action))).reshape(-1, len(actions))
    return values - values[np.arange(len(baseline)), baseline, None]


def decisions(predicted, baseline, threshold, max_jump):
    actions = np.arange(predicted.shape[-1])
    allowed = np.abs(actions[None, :] - baseline[:, None]) <= max_jump
    best = np.where(allowed, predicted, -np.inf).argmax(axis=1)
    gain = predicted[np.arange(len(best)), best]
    return np.where(gain > threshold, best, baseline)


def report_gain(panel, selection):
    data = panel.changes[np.arange(len(selection)), selection]
    per_scenario = np.array([data[panel.scenarios == code].sum(axis=0) for code in range(len(SCENARIOS))])
    per_scenario /= panel.counts[:, None].clip(min=1)
    ndcg, recall = WEIGHTS @ per_scenario
    return {'ndcg_delta': float(ndcg), 'recall_delta': float(recall), 'estimated_score_delta': float(np.dot([ndcg, recall], METRIC_GRADIENT)),
            'changed_gates': int(np.count_nonzero(selection != panel.baseline))}


def run(args):
    timer = monotonic()
    root = args.root
    near = load_near(root)
    folder = root / NEIGHBOR
    store = InterestStore(root)
    policy = json.loads((folder / 'near_duplicate_expanded_results.json').read_text())['policy']
    recipe = json.loads((args.checkpoint / 'recipe.json').read_text())
    model = xgb.Booster(model_file=str(args.checkpoint / 'model.ubj'), params={'device': 'cpu', 'nthread': args.threads})
    trees, weight = recipe['trees'], recipe['dense_union_weight']
    with np.load(root / 'proc/holdout.npz', allow_pickle=False) as a:
        holdout = {name: a[name] for name in ('pl', 'seed_idx', 'seed_ptr', 'scenario')}
    rows = np.r_[FIT, CONFIRM]
    dll = near.library(folder / 'near_duplicate_retrieval.so')
    graph = near.build_graph(root, holdout['pl'][np.r_[VAL, DEV, rows]], dll)
    lengths = holdout['seed_ptr'][rows + 1] - holdout['seed_ptr'][rows]
    ptr = np.r_[0, lengths.cumsum()].astype(np.int64)
    visible = np.concatenate([store.seeds(row) for row in rows]).astype(np.int32)
    scenario = holdout['scenario'][rows].astype(np.uint8)
    titles = np.where(near.HAS_TITLE[scenario], graph[3][holdout['pl'][rows]], -1).astype(np.int32)
    source = near.retrieve_queries(dll, graph, args, ptr, visible, scenario, titles)[:4]
    del graph
    print(f'Retrieved calibration neighbors in {monotonic() - timer:.1f}s', flush=True)
    fit = evaluation(store, model, FIT, [a[:len(FIT)] for a in source], policy, near, trees, weight, original=False)
    control = fit_policy(fit, args.threads)
    confirm = evaluation(store, model, CONFIRM, [a[len(FIT):] for a in source], policy, near, trees, weight, original=False)
    del source
    pred = gains(control, confirm.frame, confirm.baseline)
    choices = {(threshold, radius): report_gain(confirm, decisions(pred, confirm.baseline, threshold, radius))
               for threshold in THRESHOLDS for radius in (1, 2, len(STRENGTHS))}
    chosen = max(choices, key=lambda p: choices[p]['estimated_score_delta'])
    qualified = choices[chosen]['estimated_score_delta'] > .00002 and choices[chosen]['changed_gates'] >= 25
    print(f'Fit {len(fit.frame):,} supported queries; confirm {len(confirm.frame):,}. '
          f'Selected {chosen}, measured estimate {choices[chosen]}, qualified {qualified}', flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    control.save_model(args.output / 'gate.ubj')
    with np.load(folder / 'near_duplicate_expanded_shortlists.npz', allow_pickle=False) as a:
        if not np.array_equal(a['rows'], np.r_[DEV, VAL]):
            raise ValueError('Frozen neighbor shortlist rows changed.')
        frozen_near = [a[name][len(DEV):] for name in ('ids', 'scores', 'confidence', 'exact')]
    with np.load(args.checkpoint / 'validation_ranks.npz', allow_pickle=False) as a:
        if not np.array_equal(a['rows'], VAL):
            raise ValueError('Frozen rank cache rows changed.')
        archived = a['ids'][:, :50]
    evaluation_panel = evaluation(store, model, VAL, frozen_near, policy, near, trees, weight, original=True)
    baseline = archived.copy()
    baseline[evaluation_panel.indices] = evaluation_panel.ranks[np.arange(len(evaluation_panel.indices)), evaluation_panel.baseline]
    baseline_metrics = scored(store, VAL, baseline)
    if not np.isclose(baseline_metrics['overall']['score'], FROZEN, atol=1e-12, rtol=0):
        raise ValueError('The prior multi-interest + sparse ensemble did not replay.')
    predicted = gains(control, evaluation_panel.frame, evaluation_panel.baseline)
    selection = decisions(predicted, evaluation_panel.baseline, *chosen)
    challenger = archived.copy()
    challenger[evaluation_panel.indices] = evaluation_panel.ranks[np.arange(len(evaluation_panel.indices)), selection]
    candidate_metrics = scored(store, VAL, challenger)
    score = candidate_metrics['overall']['score']
    result = {'fit_rows': [80_000, 100_000], 'confirmation_rows': [100_000, 110_000], 'validation_rows': [0, 10_000],
              'fit_supported': len(fit.frame), 'confirm_supported': len(confirm.frame), 'validation_supported': len(evaluation_panel.frame),
              'selected': {'threshold': chosen[0], 'max_action_jump': chosen[1], 'confirm_qualified': qualified},
              'confirmation': {f'{a:g}_{b}': value for (a, b), value in choices.items()}, 'baseline': baseline_metrics,
              'challenger': candidate_metrics, 'changed_gates': int(np.count_nonzero(selection != evaluation_panel.baseline)),
              'promoted': bool(qualified and score > args.promote_threshold and score > FROZEN)}
    print(json.dumps({key: result[key]['overall'] for key in ('baseline', 'challenger')}), flush=True)
    if result['promoted']:
        catalog, playlist_ids, title = test_store(root, store, args.threads)
        test = np.arange(len(playlist_ids))
        masks = store.masks
        graph = near.build_graph(root, holdout['pl'][np.r_[VAL, DEV]], dll, extra_titles=title)
        ptr = np.ascontiguousarray(masks['seed_ptr'], dtype=np.int64)
        seeds = np.ascontiguousarray(masks['seed_idx'], dtype=np.int32)
        sparse = near.retrieve_queries(dll, graph, args, ptr, seeds, masks['scenario'], graph[-1])[:4]
        del graph
        ids = np.empty((len(test), 50), dtype=np.int32)
        for row, base, learned in predictions(store, model, test, use_checkpoint=True, trees=trees):
            ids[row] = dense_blend(base, learned, weight)[0][:50]
        for i, _, fixed, frame, slates in slate_iterator(store, model, test, sparse, policy, near, trees, weight, original=True):
            baseline = np.array([fixed])
            picked = decisions(gains(control, frame[None, :], baseline), baseline, *chosen)[0]
            ids[i] = slates[picked]
        result['submission_sha256'] = write_submission(root, args.output / 'submission.csv', store, catalog, playlist_ids, ids)
    (args.output / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.home() / 'dz')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, choices=(1, 2), default=2)
    parser.add_argument('--promote-threshold', type=float, default=FROZEN)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
