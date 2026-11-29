"""Learn candidate-specific ranking corrections from playlist alignment diagnostics."""

import argparse
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import xgboost as xgb

import adaptive_dense_blend as dense
import adaptive_near_blend as sparse
from export_interest_union import load_near, scored
from interest_union import InterestStore
from scenario_union import DEV, NEIGHBOR, VAL, dense_blend, predictions, test_store, write_submission
from tail_ceiling import DISCOUNT, IDEAL


FIT = np.arange(10_000, 38_000)
TUNE = np.arange(38_000, 50_000)
FROZEN = .22671325583415788
OPTIONS = ((24, .25), (24, .50), (48, .25), (48, .50))


def read_json(path):
    return json.loads(path.read_text())


def old_choices(store, row, base, learned, source, gate, route, policies):
    ix, scores, conf, exact, _ = source
    frame = dense.frame(store, row, base, learned, conf, exact)
    default = np.array([dense.DEFAULT])
    estimates = sparse.gains(route, frame[None, :], default, dense.WEIGHTS)
    rule = policies['dense']
    weight = sparse.decisions(estimates, default, rule['threshold'], rule['max_action_jump'])[0]
    ids, values = dense_blend(base, learned, dense.WEIGHTS[weight])
    if ix[0] < 0 or scores[0] <= 0:
        return ids, values, 0.
    valid = ix >= 0
    fixed = sparse.frozen_action(policies['original'], store.masks['scenario'][row], conf)
    profile = sparse.features(store, row, ids, values, ix[valid], scores[valid], conf, exact, fixed)
    prior = np.array([fixed])
    gains = sparse.gains(gate, profile[None, :], prior)
    rule = policies['sparse']
    choice = sparse.decisions(gains, prior, rule['threshold'], rule['max_action_jump'])[0]
    return ids, values, sparse.STRENGTHS[choice]


def normalize(values):
    span = values[0] - values[-1]
    return (values - values[-1]) / span if span > 1e-6 else 1 - np.arange(len(values)) / len(values)


def group_support(groups, observed, candidates):
    observed = observed[observed >= 0]
    entities, frequency = np.unique(observed, return_counts=True)
    target = groups[candidates]
    loc = np.searchsorted(entities, target)
    matching = loc < len(entities)
    matching[matching] = entities[loc[matching]] == target[matching]
    answer = np.zeros(len(candidates), dtype=np.float32)
    answer[matching] = frequency[loc[matching]]
    return answer


def alignment_frame(store, row, ids, scores, source, strength, width):
    ix, votes, confidence, exact, diagnostic = source
    valid = ix >= 0
    ix, votes, diagnostic = ix[valid], votes[valid], diagnostic[valid]
    if strength:
        order = np.argsort(-scores)[:width]
    else:
        order = np.arange(min(width, len(ids)))
    head, scores = ids[order], scores[order]
    options = np.union1d(head, ix).astype(np.int32)
    left, right = np.searchsorted(options, head), np.searchsorted(options, ix)
    base = np.zeros(len(options), dtype=np.float64)
    variant = np.zeros_like(base)
    base[left] = normalize(scores)
    variant[right] = (votes / votes[0]) ** .65
    position = np.full(len(options), 2 * width, dtype=np.int32)
    position[right] = width + np.arange(len(right))
    position[left] = np.arange(len(left))
    anchor = (1 - strength) * base + strength * variant
    if strength:
        ranked = np.lexsort((options, position, -(1 - strength) * base - strength * variant))
    else:
        ranked = np.r_[left, right[~np.isin(right, left)]]
        anchor[right[~np.isin(right, left)]] = -.16
    fields = np.full((len(options), 25), 0., dtype=np.float32)
    fields[:, :5] = np.column_stack((anchor, base, variant, np.log1p(store.count[options]), np.log1p(store.pop[options])))
    fields[left, 5] = np.reciprocal(np.arange(len(left)) + 1.)
    fields[right, 6] = np.reciprocal(np.arange(len(right)) + 1.)
    fields[right, 7] = np.log1p(votes)
    fields[right, 8] = diagnostic[:, 0] / votes.clip(min=1e-6)
    fields[right, 9:11] = diagnostic[:, 1:3]
    fields[right, 11] = np.log1p(diagnostic[:, 3])
    seeds = store.seeds(row)
    for c, groups in enumerate((store.artist, store.album, store.lyrics, store.song), 12):
        fields[:, c] = group_support(groups, groups[seeds], options)
    fields[:, 16] = group_support(store.artist, store.artist[ix[:20]], options)
    fields[:, 17] = group_support(store.album, store.album[ix[:20]], options)
    fields[:, 18] = group_support(store.song, store.song[ix[:20]], options)
    fields[:, 19:25] = [store.masks['scenario'][row], confidence, np.log1p(exact), strength,
                        votes[:10].mean() / votes[0], np.isin(ix[:20], head[:50]).mean()]
    return options[ranked], fields[ranked], (6. * anchor[ranked]).astype(np.float32)


def data(store, model, gate, route, policies, near, rows, source, *, original, full):
    if rows[-1] >= len(store.masks['scenario']):
        raise ValueError('Rows exceed the store masks.')
    supported = np.flatnonzero((source[0][:, 0] >= 0) & (source[1][:, 0] > 0))
    selected = np.arange(len(rows)) if full else supported
    frame, prior, ids, targets, ptr, counts = [], [], [], [], [0], []
    baseline = np.empty((len(rows), 50), dtype=np.int32) if full else None
    heads = predictions(store, model, rows[selected], use_checkpoint=original, trees=policies['trees'])
    for i, (row, base, learned) in zip(selected, heads, strict=True):
        evidence = tuple(a[i] for a in source)
        dense_ids, values, strength = old_choices(store, row, base, learned, evidence, gate, route, policies)
        if evidence[0][0] < 0 or evidence[1][0] <= 0:
            if full:
                baseline[i] = dense_ids[:50]
            continue
        candidates, fields, margin = alignment_frame(store, row, dense_ids, values, evidence, strength, near.WIDTH)
        if full:
            baseline[i] = candidates[:50]
        frame.append(fields)
        prior.append(margin)
        ids.append(candidates)
        ptr.append(ptr[-1] + len(candidates))
        if 'hid_ptr' in store.masks:
            truth = store.truth(row)
            targets.append(np.isin(candidates, truth))
            counts.append(len(truth))
    return SimpleNamespace(frame=np.concatenate(frame), anchor=np.concatenate(prior), ids=ids, baseline=baseline,
                           ptr=np.asarray(ptr), targets=np.concatenate(targets) if targets else None,
                           counts=np.asarray(counts), supported=supported)


def model_input(panel, threads, *, training=False):
    groups = np.diff(panel.ptr)
    qid = np.repeat(np.arange(len(groups)), groups)
    kwargs = {}
    if training:
        kwargs.update(label=panel.targets, weight=np.clip((35 / panel.counts) ** .30, .35, 2.7))
    return xgb.DMatrix(panel.frame, base_margin=panel.anchor, qid=qid, nthread=threads, **kwargs)


def final_lists(panel, model, matrix, rounds, strength):
    learned = model.predict(matrix, iteration_range=(0, rounds))
    after = panel.anchor + strength * (learned - panel.anchor)
    return np.stack([ids[np.argsort(-after[a:b], kind='stable')[:50]]
                     for ids, a, b in zip(panel.ids, panel.ptr[:-1], panel.ptr[1:], strict=True)])


def choose(store, panel, model, rows, threads):
    dmatrix = model_input(panel, threads)
    base = np.stack([row[:50] for row in panel.ids])
    delta = np.empty((len(base), len(OPTIONS), 2), dtype=np.float64)
    changed = {}
    for option, settings in enumerate(OPTIONS):
        candidate = final_lists(panel, model, dmatrix, *settings)
        changed[settings] = int(np.count_nonzero(np.any(candidate != base, axis=1)))
        for i, row in enumerate(rows[panel.supported]):
            hidden = store.truth(row)
            used = np.isin(np.stack([candidate[i], base[i]]), hidden).astype(np.float64)
            benefit = used[0] - used[1]
            delta[i, option] = benefit @ DISCOUNT / IDEAL[min(len(hidden), 50)], benefit.sum() / len(hidden)
    scenario = store.masks['scenario'][rows]
    stats = SimpleNamespace(changes=delta, counts=np.bincount(scenario, minlength=6), scenarios=scenario[panel.supported],
                            baseline=np.full(len(base), -1))
    results = {}
    for j, option in enumerate(OPTIONS):
        metrics = sparse.report_gain(stats, np.full(len(base), j))
        del metrics['changed_gates']
        results[option] = {**metrics, 'changed_playlists': changed[option]}
    return results


def retrieve(root, store, near, dll, holdout, rows, excluded, threads):
    graph = near.build_graph(root, holdout['pl'][excluded], dll)
    lengths = holdout['seed_ptr'][rows + 1] - holdout['seed_ptr'][rows]
    ptr = np.r_[0, lengths.cumsum()].astype(np.int64)
    seeds = np.concatenate([store.seeds(row) for row in rows]).astype(np.int32)
    scenario = holdout['scenario'][rows].astype(np.uint8)
    title = np.where(near.HAS_TITLE[scenario], graph[3][holdout['pl'][rows]], -1).astype(np.int32)
    return near.retrieve_queries(dll, graph, SimpleNamespace(threads=threads), ptr, seeds, scenario, title)


def run(args):
    timer = monotonic()
    root = args.root
    folder = root / NEIGHBOR
    near = load_near(root)
    dll = near.library(folder / 'near_duplicate_retrieval.so')
    original = read_json(folder / 'near_duplicate_expanded_results.json')['policy']
    policies = {'original': original, 'dense': read_json(args.dense / 'metrics.json')['selected'],
                'sparse': read_json(args.sparse / 'metrics.json')['selected'], 'trees': read_json(args.checkpoint / 'recipe.json')['trees']}
    params = {'device': 'cpu', 'nthread': args.threads}
    model, gate, route = (xgb.Booster(model_file=str(path), params=params) for path in
                          (args.checkpoint / 'model.ubj', args.sparse / 'gate.ubj', args.dense / 'gate.ubj'))
    store = InterestStore(root)
    store.song = np.load(root / 'feat/track_song2.npy', mmap_mode='r', allow_pickle=False)
    with np.load(root / 'proc/holdout.npz', allow_pickle=False) as a:
        holdout = {k: a[k] for k in ('pl', 'seed_ptr', 'scenario')}
    development = np.r_[FIT, TUNE]
    source = retrieve(root, store, near, dll, holdout, development, np.r_[VAL, DEV, development], args.threads)
    print(f'Regenerated disjoint alignment proposals in {monotonic() - timer:.1f}s', flush=True)
    context = (store, model, gate, route, policies, near)
    fit = data(*context, FIT, [a[:len(FIT)] for a in source], original=False, full=False)
    train = model_input(fit, args.threads, training=True)
    settings = dict(objective='rank:ndcg', tree_method='hist', max_depth=3, min_child_weight=55, eta=.08, max_bin=64,
                    subsample=.82, reg_lambda=14., colsample_bytree=.90, lambdarank_pair_method='topk',
                    lambdarank_num_pair_per_sample=24, nthread=args.threads, seed=2117)
    correction = xgb.train(settings, train, num_boost_round=48)
    print(f'Fitted {len(fit.supported):,} queries and {len(fit.frame):,} candidates in {monotonic() - timer:.1f}s', flush=True)
    del fit, train
    tune = data(*context, TUNE, [a[len(FIT):] for a in source], original=False, full=False)
    del source
    candidates = choose(store, tune, correction, TUNE, args.threads)
    selected = max(candidates, key=lambda option: candidates[option]['estimated_score_delta'])
    print(f'Disjoint tune selected {selected}: {candidates[selected]}', flush=True)
    fixed = retrieve(root, store, near, dll, holdout, VAL, np.r_[VAL, DEV], args.threads)
    with np.load(folder / 'near_duplicate_expanded_shortlists.npz', allow_pickle=False) as a:
        for arr, key in zip(fixed[:4], ('ids', 'scores', 'confidence', 'exact'), strict=True):
            if not np.array_equal(arr, a[key][len(DEV):]):
                raise ValueError(f'Regenerated validation neighbors differ on {key}.')
    val = data(*context, VAL, fixed, original=True, full=True)
    baseline = scored(store, VAL, val.baseline)
    if not np.isclose(baseline['overall']['score'], FROZEN, rtol=0, atol=1e-12):
        raise ValueError(f'Cannot match frozen adaptive 10k score: {baseline["overall"]["score"]:.12f}')
    choice = val.baseline.copy()
    choice[val.supported] = final_lists(val, correction, model_input(val, args.threads), *selected)
    trial = scored(store, VAL, choice)
    promote = candidates[selected]['estimated_score_delta'] > 0 and trial['overall']['score'] > max(FROZEN, args.promote_threshold)
    report = {'fit': [10_000, 38_000], 'tune': [38_000, 50_000], 'validation_rows': [0, 10_000],
              'selected': {'trees': selected[0], 'residual_strength': selected[1]}, 'promoted': promote,
              'tune_results': {str(option): result for option, result in candidates.items()},
              'baseline': baseline, 'contender': trial,
              'changed_validation_playlists': int(np.count_nonzero(np.any(choice != val.baseline, axis=1)))}
    args.output.mkdir(parents=True, exist_ok=False)
    correction.save_model(args.output / 'residual.ubj')
    print(json.dumps({key: report[key]['overall'] for key in ('baseline', 'contender')}), flush=True)
    if promote:
        catalog, playlist_ids, title = test_store(root, store, args.threads)
        graph = near.build_graph(root, holdout['pl'][np.r_[VAL, DEV]], dll, extra_titles=title)
        ptr = np.ascontiguousarray(store.masks['seed_ptr'], dtype=np.int64)
        seeds = np.ascontiguousarray(store.masks['seed_idx'], dtype=np.int32)
        test = near.retrieve_queries(dll, graph, args, ptr, seeds, store.masks['scenario'], graph[-1])
        del graph
        official = data(*context, np.arange(len(playlist_ids)), test, original=True, full=True)
        official.baseline[official.supported] = final_lists(official, correction, model_input(official, args.threads), *selected)
        report['submission_sha256'] = write_submission(root, args.output / 'submission.csv', store,
                                                         catalog, playlist_ids, official.baseline)
    (args.output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.home() / 'dz')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--sparse', type=Path, required=True)
    parser.add_argument('--dense', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, choices=(1, 2), default=2)
    parser.add_argument('--promote-threshold', type=float, default=FROZEN)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
