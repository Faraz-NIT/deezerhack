"""Select a recording conditional on its canonical song occupying a top-50 slot."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import xgboost as xgb

from export_interest_union import load_near, scored
from interest_union import InterestStore
from learn_alignment_residual import FROZEN, alignment_frame, group_support, old_choices, read_json, retrieve
from scenario_union import DEV, NEIGHBOR, VAL, predictions, test_store, write_submission


FIT = np.arange(18_000, 34_000)
TUNE = np.arange(34_000, 42_000)
CONFIRM = np.arange(42_000, 50_000)
THRESHOLDS = (.20, .40, .65, .95, 1.35)


class VersionCatalog:
    def __init__(self, store):
        self.song = store.song
        self.order = np.argsort(self.song, kind='stable').astype(np.int32)
        self.starts = np.r_[0, np.bincount(self.song).cumsum()]

    def variants(self, song):
        return self.order[self.starts[song]:self.starts[song + 1]]


def matched_scores(options, ids, scores):
    mapping = dict(zip(ids.tolist(), zip(np.arange(len(ids)), scores.tolist(), strict=True), strict=True))
    rank, value = zip(*(mapping.get(candidate, (1000, np.nan)) for candidate in options), strict=True)
    return np.log1p(rank), value


def features(store, row, variants, frozen_ids, frozen_scores, dense_extra, in_slate):
    seed = store.seeds(row)
    m = np.zeros((len(variants), 16), dtype=np.float32)
    ranks, values = matched_scores(variants, frozen_ids, frozen_scores)
    m[:, :4] = np.column_stack((ranks, values, in_slate, np.log1p(store.count[variants])))
    m[:, 4] = np.log1p(store.pop[variants])
    for c, groups in enumerate((store.artist, store.album, store.lyrics), 5):
        m[:, c] = group_support(groups, groups[seed], variants)
        m[:, c + 3] = group_support(groups, groups[frozen_ids[:30]], variants)
    for c, (query, embedded, bias) in enumerate(store.towers, 11):
        m[:, c] = embedded[variants].astype(np.float32) @ query[row] + bias[variants]
    m[:, 13] = store.masks['scenario'][row]
    m[:, 14] = len(seed)
    m[:, 15] = np.isin(variants, dense_extra)
    return m


def process(store, versions, near, model, gate, route, policy, rows, source, *, original, training):
    selected = []
    head = np.empty((len(rows), 50), dtype=np.int32)
    targets = 'hid_ptr' in store.masks
    for i, (row, base, learned) in enumerate(predictions(store, model, rows, use_checkpoint=original, trees=policy['trees'])):
        evidence = tuple(a[i] for a in source)
        ids, scores, strength = old_choices(store, row, base, learned, evidence, gate, route, policy)
        dense_extra = store.sources[0][0][row]
        if evidence[0][0] >= 0 and evidence[1][0] > 0:
            ids, _, scores = alignment_frame(store, row, ids, scores, evidence, strength, near.WIDTH)
        head[i] = ids[:50]
        songs = versions.song[head[i]]
        visible = store.seeds(row)
        hidden = store.truth(row) if targets else ()
        raw = np.unique(np.r_[ids, dense_extra[dense_extra >= 0]])
        raw_keys = versions.song[raw]
        group_options, group_slots, groups, spans = [], [], [], [0]
        for song in np.unique(songs):
            catalog = versions.variants(song)
            if len(catalog) < 2:
                continue
            if training and not np.isin(catalog, hidden).any():
                continue
            slots = np.flatnonzero(songs == song)
            slate = raw[raw_keys == song]
            remainder = catalog[~np.isin(catalog, slate)]
            if len(remainder) > 16:
                observed = store.album[visible]
                matched = np.isin(store.album[remainder], observed[observed >= 0])
                order = np.lexsort((remainder, -store.count[remainder], ~matched))
                remainder = remainder[order[:16]]
            candidates = np.r_[slate, remainder]
            candidates = candidates[~np.isin(candidates, visible)]
            if len(candidates) <= len(slots):
                continue
            if training and not np.isin(candidates, hidden).any():
                continue
            group_options.append(candidates)
            group_slots.append(slots)
            groups.append(np.isin(candidates, slate))
            spans.append(spans[-1] + len(candidates))
        if group_options:
            options = np.concatenate(group_options)
            in_slate = np.concatenate(groups)
            matrix = features(store, row, options, ids, scores, dense_extra, in_slate)
            labels = np.isin(options, hidden) if targets else None
            for slots, a, b in zip(group_slots, spans[:-1], spans[1:], strict=True):
                group = options[a:b]
                context = matrix[a:b]
                if labels is not None and training and labels[a:b].all():
                    continue
                # Add within-song score contrasts so version preference is inferred conditionally.
                contrast = context[:, [0, 3, 4, 5, 6, 7, 11, 12]]
                features_row = np.column_stack((context, contrast - np.mean(contrast, axis=0)))
                selected.append((i, slots, group, in_slate[a:b], features_row, None if labels is None else labels[a:b]))
    return head, selected


def fit(groups, threads):
    matrix = np.concatenate([g[4] for g in groups])
    labels = np.concatenate([g[5] for g in groups])
    qid = np.repeat(np.arange(len(groups)), [len(g[2]) for g in groups])
    dmatrix = xgb.DMatrix(matrix, label=labels, qid=qid, nthread=threads)
    settings = dict(objective='rank:ndcg', tree_method='hist', max_depth=4, min_child_weight=32, eta=.07, max_bin=64,
                    subsample=.85, reg_lambda=7., colsample_bytree=.90, lambdarank_pair_method='topk',
                    lambdarank_num_pair_per_sample=5, nthread=threads, seed=2117)
    print(f'Fitting {len(groups):,} queried song groups, {len(labels):,} candidate recordings and {labels.sum():,} positives', flush=True)
    return xgb.train(settings, dmatrix, num_boost_round=72)


def score_groups(model, groups):
    values = model.inplace_predict(np.concatenate([g[4] for g in groups]))
    return np.split(values, np.cumsum([len(g[2]) for g in groups])[:-1])


def apply(head, groups, predictions, margin, source):
    result = head.copy()
    for (row, slots, names, slate, _, _), scores in zip(groups, predictions, strict=True):
        scores = scores if source == 'catalog' else np.where(slate, scores, -np.inf)
        originals = head[row, slots]
        selected = np.isin(names, originals)
        baseline = {track: score for track, score in zip(names, scores, strict=True) if track in originals}
        for slot, original in zip(slots, originals, strict=True):
            values = np.where(selected, -np.inf, scores)
            choice = values.argmax()
            if values[choice] > baseline[original] + margin:
                selected[choice] = True
                result[row, slot] = names[choice]
    return result


def oracle(head, groups, source):
    estimates = [g[5].astype(np.float32) for g in groups]
    return apply(head, groups, estimates, .50, source)


def evaluate(store, rows, head, groups, predictions):
    result = {('baseline', 0.): scored(store, rows, head)}
    for source in ('slate', 'catalog'):
        for margin in THRESHOLDS:
            trial = apply(head, groups, predictions, margin, source)
            result[source, margin] = scored(store, rows, trial)
            result[source, margin]['changed'] = int(np.count_nonzero(np.any(head != trial, axis=1)))
    return result


def run(args):
    timer = monotonic()
    root = args.root
    folder = root / NEIGHBOR
    near = load_near(root)
    dll = near.library(folder / 'near_duplicate_retrieval.so')
    original = read_json(folder / 'near_duplicate_expanded_results.json')['policy']
    policy = {'original': original, 'dense': read_json(args.dense / 'metrics.json')['selected'],
              'sparse': read_json(args.sparse / 'metrics.json')['selected'], 'trees': read_json(args.checkpoint / 'recipe.json')['trees']}
    params = {'device': 'cpu', 'nthread': args.threads}
    model, gate, route = (xgb.Booster(model_file=str(path), params=params) for path in
                          (args.checkpoint / 'model.ubj', args.sparse / 'gate.ubj', args.dense / 'gate.ubj'))
    store = InterestStore(root)
    store.song = np.load(root / 'feat/track_song2.npy', mmap_mode='r', allow_pickle=False)
    versions = VersionCatalog(store)
    with np.load(root / 'proc/holdout.npz', allow_pickle=False) as a:
        holdout = {k: a[k] for k in ('pl', 'seed_ptr', 'scenario')}
    rows = np.r_[FIT, TUNE, CONFIRM]
    source = retrieve(root, store, near, dll, holdout, rows, np.r_[VAL, DEV, rows], args.threads)
    context = (store, versions, near, model, gate, route, policy)
    print(f'Loaded the canonical catalog and disjoint alignment proposals in {monotonic()-timer:.1f}s', flush=True)
    _, train = process(*context, FIT, [a[:len(FIT)] for a in source], original=False, training=True)
    booster = fit(train, args.threads)
    del train
    start = len(FIT)
    stop = start + len(TUNE)
    base, tune = process(*context, TUNE, [a[start:stop] for a in source], original=False, training=False)
    estimates = score_groups(booster, tune)
    trials = evaluate(store, TUNE, base, tune, estimates)
    winner = max(trials, key=lambda setting: trials[setting]['overall']['score'])
    print(f'Tuning choice {winner}: {trials[winner]["overall"]}', flush=True)
    del tune, estimates
    base, confirm = process(*context, CONFIRM, [a[stop:] for a in source], original=False, training=False)
    estimates = score_groups(booster, confirm)
    confirm_base = scored(store, CONFIRM, base)
    confirm_result = confirm_base if winner[0] == 'baseline' else scored(store, CONFIRM, apply(base, confirm, estimates, winner[1], winner[0]))
    confirm_ok = confirm_result['overall']['score'] > confirm_base['overall']['score']
    print(f'Confirmation baseline {confirm_base["overall"]["score"]:.10f} to {confirm_result["overall"]["score"]:.10f}', flush=True)
    del source, confirm, estimates
    fixed = retrieve(root, store, near, dll, holdout, VAL, np.r_[VAL, DEV], args.threads)
    with np.load(folder / 'near_duplicate_expanded_shortlists.npz', allow_pickle=False) as a:
        for value, name in zip(fixed[:4], ('ids', 'scores', 'confidence', 'exact'), strict=True):
            if not np.array_equal(value, a[name][len(DEV):]):
                raise ValueError(f'The archived playlist-match candidate array {name} did not replay.')
    base, val = process(*context, VAL, fixed, original=True, training=False)
    base_score = scored(store, VAL, base)
    if not np.isclose(base_score['overall']['score'], FROZEN, rtol=0, atol=1e-12):
        raise ValueError(f'Frozen adaptive control did not replay: {base_score["overall"]["score"]:.12f}')
    estimates = score_groups(booster, val)
    altered = base if winner[0] == 'baseline' else apply(base, val, estimates, winner[1], winner[0])
    score = scored(store, VAL, altered)
    promoted = confirm_ok and score['overall']['score'] > max(FROZEN, args.promote_threshold)
    report = {'fit_rows': [18_000, 34_000], 'tune_rows': [34_000, 42_000], 'confirmation_rows': [42_000, 50_000],
              'validation_rows': [0, 10_000], 'selected': {'scope': winner[0], 'margin': winner[1]},
              'tune_trials': {str(k): v['overall'] for k, v in trials.items()}, 'confirmation': confirm_result,
              'confirmation_baseline': confirm_base, 'baseline': base_score, 'challenger': score, 'promoted': promoted,
              'changed_playlists': int(np.count_nonzero(np.any(altered != base, axis=1))),
              'oracle': {k: scored(store, VAL, oracle(base, val, k)) for k in ('slate', 'catalog')}}
    args.output.mkdir(parents=True, exist_ok=False)
    booster.save_model(args.output / 'version_ranker.ubj')
    (args.output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: report[key]['overall'] for key in ('baseline', 'challenger')}), flush=True)
    if promoted:
        catalog, playlist_ids, title = test_store(root, store, args.threads)
        graph = near.build_graph(root, holdout['pl'][np.r_[VAL, DEV]], dll, extra_titles=title)
        ptr, seeds, scenario = (store.masks[k] for k in ('seed_ptr', 'seed_idx', 'scenario'))
        test = near.retrieve_queries(dll, graph, args, np.ascontiguousarray(ptr, dtype=np.int64),
                                     np.ascontiguousarray(seeds, dtype=np.int32), scenario, graph[-1])
        del graph
        baseline, versions = process(*context, np.arange(len(playlist_ids)), test, original=True, training=False)
        ranked = apply(baseline, versions, score_groups(booster, versions), winner[1], winner[0])
        report['submission_sha256'] = write_submission(root, args.output / 'submission.csv', store, catalog, playlist_ids, ranked)
        (args.output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.home() / 'dz')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--sparse', type=Path, required=True)
    parser.add_argument('--dense', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, choices=(1, 2), default=2)
    parser.add_argument('--promote-threshold', type=float, default=.2268252842)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
