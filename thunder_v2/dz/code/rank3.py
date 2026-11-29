"""Memory-light stacked ranker (QuantileDMatrix from chunks). Trains on holdout rows [a,b), validates on rows [0,10000).
usage: rank3.py <tag> <extras,comma> [a=10000] [b=50000] [rounds=1000] [--eta 0.08] [--submit name] [--name suffix] [--drop prefix1,prefix2]"""
import numpy as np, xgboost as xgb, sys, os, json, time, pyarrow.parquet as pq
from common import *
OUT = os.path.expanduser('~/dz/feat/')
argv = sys.argv


def opt(k, dflt=None):
    return argv[argv.index(k) + 1] if k in argv else dflt


tag = argv[1]
extras = [e for e in argv[2].split(',') if e]
a = int(argv[3]) if len(argv) > 3 and not argv[3].startswith('--') else 10000
b = int(argv[4]) if len(argv) > 4 and not argv[4].startswith('--') else 50000
rounds = int(argv[5]) if len(argv) > 5 and not argv[5].startswith('--') else 1000
eta = float(opt('--eta', 0.08))
submit = opt('--submit')
drop = [p for p in opt('--drop', '').split(',') if p]
topk = opt('--topk')            # e.g. xenc_z:300  -> keep, per query, the 300 candidates with the highest value of that feature
topk_f, topk_n = (topk.split(':')[0], int(topk.split(':')[1])) if topk else (None, None)
name = tag + ''.join('+' + e for e in extras) + opt('--name', '')
fn_all = json.load(open(OUT + tag + '_features.json'))
for e in extras:
    fn_all = fn_all + json.load(open(OUT + tag + '_' + e + '_features.json'))
keep = np.array([not any(f.startswith(p) for p in drop) for f in fn_all])
fn = [f for f, k in zip(fn_all, keep) if k]
F = len(fn)
FA = len(fn_all)


def blocks(which):
    return [np.load(OUT + tag + '_' + which + '_X.npy', mmap_mode='r')] + [np.load(OUT + tag + '_' + which + '_' + e + '.npy', mmap_mode='r') for e in extras]


def mat(bl, i, j):
    C = bl[0].shape[1]
    x = np.empty(((j - i) * C, FA), np.float32)
    o = 0
    for e in bl:
        x[:, o:o + e.shape[2]] = np.asarray(e[i:j]).reshape(-1, e.shape[2])
        o += e.shape[2]
    x[np.isinf(x)] = np.nan
    sel = None
    if topk_f:
        v = np.nan_to_num(x[:, fn_all.index(topk_f)].reshape(-1, C), nan=-1e9)
        sel = (np.argsort(-v, 1)[:, :topk_n] + np.arange(v.shape[0])[:, None] * C).reshape(-1)
        x = x[sel]
    return (x if keep.all() else x[:, keep]), sel


def take(arr2d, i, j, sel):
    a = arr2d[i:j].reshape(-1)
    return a if sel is None else a[sel]


H = blocks('holdout')
Y = np.load(OUT + tag + '_holdout_y.npy')
CA = np.load(OUT + tag + '_holdout_cand.npy')
C = H[0].shape[1]
CK = topk_n if topk_f else C


class It(xgb.DataIter):
    def __init__(s, i, j, step=4000):
        s.i, s.j, s.step, s.k = i, j, step, i
        super().__init__()

    def reset(s):
        s.k = s.i

    def next(s, inp):
        if s.k >= s.j:
            return False
        e = min(s.j, s.k + s.step)
        x, sel = mat(H, s.k, e)
        inp(data=x, label=take(Y, s.k, e, sel).astype(np.float32), qid=np.repeat(np.arange(s.k, e), CK), feature_names=fn)
        s.k = e
        return True


t0 = time.time()
params = dict(objective='rank:ndcg', tree_method='hist', device=opt('--device', 'cuda'), eta=eta, max_depth=8, min_child_weight=20, subsample=0.8,
              colsample_bytree=0.7, max_bin=128, nthread=4, lambdarank_pair_method='topk', lambdarank_num_pair_per_sample=16, eval_metric='ndcg@50')
dtr = xgb.QuantileDMatrix(It(a, b), max_bin=128, nthread=4)
dva = xgb.QuantileDMatrix(It(0, NVAL), max_bin=128, nthread=4, ref=dtr)
print('dmatrix', round(time.time() - t0), 'features', F, flush=True)
bst = xgb.train(params, dtr, rounds, evals=[(dva, 'val')], verbose_eval=100, early_stopping_rounds=60)
print('trained', round(time.time() - t0), 'best_it', bst.best_iteration, flush=True)
bst.save_model(OUT + name + '_r3.json')
d = load()
h = d['h']
hid = lists(h['hid_ptr'], h['hid_idx'], range(NVAL))


def top50(pred, cand):
    pred = pred.reshape(-1, CK).copy()
    pred[cand < 0] = -1e9
    o = np.argsort(-pred, 1)[:, :50]
    return np.take_along_axis(cand, o, 1), pred


itr = (0, bst.best_iteration + 1)
def predict(bl, cand, n):
    P, CC = [], []
    for i in range(0, n, 2500):
        x, sel = mat(bl, i, min(n, i + 2500))
        P.append(bst.predict(xgb.DMatrix(x, feature_names=fn, nthread=4), iteration_range=itr))
        CC.append(take(cand, i, min(n, i + 2500), sel))
    return np.concatenate(P), np.concatenate(CC).reshape(-1, CK)


pv, cv = predict(H, CA, NVAL)
rec, pv = top50(pv, cv)
np.save(OUT + name + '_val_cand.npy', cv)
np.save(OUT + name + '_val_pred.npy', pv)
sc, out, _, _ = evaluate(rec, hid, h['scenario'][:NVAL], name='RANKER3 %s rows %d..%d |' % (name, a, b))
imp = bst.get_score(importance_type='total_gain')
tot = sum(imp.values())
print('top features:', ', '.join(k + ':' + str(round(100 * v / tot, 1)) for k, v in sorted(imp.items(), key=lambda kv: -kv[1])[:30]))
json.dump({'score': sc, 'detail': {k: list(v) for k, v in out.items()}, 'best_it': bst.best_iteration, 'rows': [a, b]}, open(OUT + name + '_r3_metrics.json', 'w'))
if submit:
    T = blocks('test')
    CT = np.load(OUT + tag + '_test_cand.npy')
    pt, ct = predict(T, CT, len(CT))
    rt, pt = top50(pt, ct)
    np.save(OUT + name + '_test_cand.npy', ct)
    np.save(OUT + name + '_test_pred.npy', pt)
    ids = pq.read_table(O + 'track_ids.parquet')['song_id'].to_numpy(zero_copy_only=False)
    pid = pq.read_table(O + 'test_meta.parquet')['playlist_id'].to_pylist()
    seeds = lists(np.load(O + 'test_indptr.npy'), np.load(O + 'test_indices.npy'))
    pop = np.argsort(-np.load(OUT + 'item_stats.npz')['cnt'])[:400]
    nfill = 0
    for i in np.flatnonzero((rt < 0).any(1)):
        have = rt[i][rt[i] >= 0]
        extra = pop[~np.isin(pop, have) & ~np.isin(pop, seeds[i])][:50 - len(have)]
        rt[i] = np.concatenate([have, extra])
        nfill += 1
    os.makedirs(os.path.expanduser('~/dz/sub'), exist_ok=True)
    with open(os.path.expanduser('~/dz/sub/' + submit + '.csv'), 'w') as f:
        f.write('playlist_id,rank,track_id\n')
        for i, p in enumerate(pid):
            assert len(set(rt[i])) == 50 and not np.isin(rt[i], seeds[i]).any()
            for r, t in enumerate(rt[i]):
                f.write(p + ',' + str(r + 1) + ',' + ids[t] + '\n')
    print('wrote submission', submit, 'popularity-filled', nfill, flush=True)
