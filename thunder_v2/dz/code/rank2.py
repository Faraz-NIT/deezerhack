"""Train the stacked XGBoost ranker on holdout queries 10000.. and validate on 0..9999; optionally write a submission.
usage: rank.py <tag> [ntrain=40000] [objective=rank:ndcg] [rounds=600] [--submit name]"""
import numpy as np, xgboost as xgb, sys, os, json, time, pyarrow.parquet as pq
from common import *
OUT = os.path.expanduser('~/dz/feat/')
tag = sys.argv[1]
ntr = int(sys.argv[2]) if len(sys.argv) > 2 else 40000
obj = sys.argv[3] if len(sys.argv) > 3 else 'rank:ndcg'
rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 600
submit = sys.argv[sys.argv.index('--submit') + 1] if '--submit' in sys.argv else None
dev = 'cpu' if '--cpu' in sys.argv else 'cuda'
extras = sys.argv[sys.argv.index('--extra') + 1].split(',') if '--extra' in sys.argv else []
name = tag + ''.join('+' + e for e in extras) + (sys.argv[sys.argv.index('--name') + 1] if '--name' in sys.argv else '')
fn = json.load(open(OUT + tag + '_features.json'))
for e in extras:
    fn = fn + json.load(open(OUT + tag + '_' + e + '_features.json'))
X = np.load(OUT + tag + '_holdout_X.npy', mmap_mode='r')
XE = [np.load(OUT + tag + '_holdout_' + e + '.npy', mmap_mode='r') for e in extras]
Y = np.load(OUT + tag + '_holdout_y.npy')
CA = np.load(OUT + tag + '_holdout_cand.npy')
d = load()
h = d['h']
Q, C, F0 = X.shape
F = len(fn)
hid = lists(h['hid_ptr'], h['hid_idx'], range(NVAL))
scen = h['scenario']
t0 = time.time()


def mat(a, b):
    x = np.empty(((b - a) * C, F), np.float32)
    x[:, :F0] = np.asarray(X[a:b]).reshape(-1, F0)
    o = F0
    for e in XE:
        x[:, o:o + e.shape[2]] = np.asarray(e[a:b]).reshape(-1, e.shape[2])
        o += e.shape[2]
    return x


def dm(a, b, label=True):
    x = mat(a, b)
    m = xgb.DMatrix(x, label=Y[a:b].reshape(-1).astype(np.float32) if label else None, feature_names=fn, nthread=4)
    if obj.startswith('rank'):
        m.set_group(np.full(b - a, C))
    return m


dtr = dm(NVAL, NVAL + ntr)
dva = dm(0, NVAL)
print('matrices', time.time() - t0, flush=True)
params = dict(objective=obj, tree_method='hist', device=dev, eta=0.08, max_depth=8, min_child_weight=20, subsample=0.8,
              colsample_bytree=0.7, max_bin=128, nthread=4)
if obj.startswith('rank'):
    params.update(lambdarank_pair_method='topk', lambdarank_num_pair_per_sample=16, eval_metric='ndcg@50')
else:
    params.update(eval_metric='logloss')
bst = xgb.train(params, dtr, rounds, evals=[(dva, 'val')], verbose_eval=100, early_stopping_rounds=60)
print('trained', time.time() - t0, 'best_it', bst.best_iteration, flush=True)
bst.save_model(OUT + name + '_' + obj.replace(':', '') + '.json')


def top50(pred, cand):
    pred = pred.reshape(-1, C).copy()
    pred[cand < 0] = -1e9
    o = np.argsort(-pred, 1)[:, :50]
    return np.take_along_axis(cand, o, 1), pred


pv = bst.predict(dva, iteration_range=(0, bst.best_iteration + 1))
rec, pv = top50(pv, CA[:NVAL])
np.save(OUT + name + '_val_pred.npy', pv)
sc, out, _, _ = evaluate(rec, hid, scen[:NVAL], name='RANKER ' + name + ' ' + obj + ' ntr=' + str(ntr) + ' |')
evaluate(CA[:NVAL, :50], hid, scen[:NVAL], name='rrf baseline |')
imp = bst.get_score(importance_type='total_gain')
tot = sum(imp.values())
print('top features:', ', '.join(k + ':' + str(round(100 * v / tot, 1)) for k, v in sorted(imp.items(), key=lambda kv: -kv[1])[:25]))
json.dump({'score': sc, 'detail': {k: list(v) for k, v in out.items()}, 'best_it': bst.best_iteration}, open(OUT + name + '_' + obj.replace(':', '') + '_metrics.json', 'w'))
if submit:
    CT = np.load(OUT + tag + '_test_cand.npy')
    X = np.load(OUT + tag + '_test_X.npy', mmap_mode='r')
    XE = [np.load(OUT + tag + '_test_' + e + '.npy', mmap_mode='r') for e in extras]
    dt = xgb.DMatrix(mat(0, len(CT)), feature_names=fn, nthread=4)
    pt = bst.predict(dt, iteration_range=(0, bst.best_iteration + 1))
    rt, pt = top50(pt, CT)
    np.save(OUT + name + '_test_pred.npy', pt)
    ids = pq.read_table(O + 'track_ids.parquet')['song_id'].to_numpy(zero_copy_only=False)
    pid = pq.read_table(O + 'test_meta.parquet')['playlist_id'].to_pylist()
    seeds = lists(np.load(O + 'test_indptr.npy'), np.load(O + 'test_indices.npy'))
    pop = np.argsort(-np.load(OUT + 'item_stats.npz')['cnt'])[:400]
    nfill = 0
    for i in np.flatnonzero((rt < 0).any(1)):      # fewer than 50 candidates: pad with globally popular tracks
        have = rt[i][rt[i] >= 0]
        extra = pop[~np.isin(pop, have) & ~np.isin(pop, seeds[i])][:50 - len(have)]
        rt[i] = np.concatenate([have, extra])
        nfill += 1
    print('popularity-filled playlists', nfill)
    os.makedirs(os.path.expanduser('~/dz/sub'), exist_ok=True)
    with open(os.path.expanduser('~/dz/sub/' + submit + '.csv'), 'w') as f:
        f.write('playlist_id,rank,track_id\n')
        for i, p in enumerate(pid):
            assert len(set(rt[i])) == 50 and not np.isin(rt[i], seeds[i]).any()
            for r, t in enumerate(rt[i]):
                f.write(p + ',' + str(r + 1) + ',' + ids[t] + '\n')
    print('wrote submission', submit, flush=True)
