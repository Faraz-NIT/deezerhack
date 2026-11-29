"""First-stage ranker trained on holdout rows [a,b) only; writes out-of-sample predictions for rows [0,a) and test.
usage: stage1.py <tag> <extras> [a=60000] [b=110000] [rounds=450]   -> ~/dz/feat/<tag>_s1_{holdout,test}.npy  ([a] rows x C)"""
import numpy as np, xgboost as xgb, sys, os, json, time
from common import *
OUT = os.path.expanduser('~/dz/feat/')
tag = sys.argv[1]
extras = [e for e in sys.argv[2].split(',') if e]
a = int(sys.argv[3]) if len(sys.argv) > 3 else 60000
b = int(sys.argv[4]) if len(sys.argv) > 4 else 110000
rounds = int(sys.argv[5]) if len(sys.argv) > 5 else 450
fn = json.load(open(OUT + tag + '_features.json'))
for e in extras:
    fn = fn + json.load(open(OUT + tag + '_' + e + '_features.json'))
F = len(fn)


def blocks(which):
    return [np.load(OUT + tag + '_' + which + '_X.npy', mmap_mode='r')] + [np.load(OUT + tag + '_' + which + '_' + e + '.npy', mmap_mode='r') for e in extras]


def mat(bl, i, j):
    C = bl[0].shape[1]
    x = np.empty(((j - i) * C, F), np.float32)
    o = 0
    for e in bl:
        x[:, o:o + e.shape[2]] = np.asarray(e[i:j]).reshape(-1, e.shape[2])
        o += e.shape[2]
    return x


H = blocks('holdout')
Y = np.load(OUT + tag + '_holdout_y.npy')
C = H[0].shape[1]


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
        inp(data=mat(H, s.k, e), label=Y[s.k:e].reshape(-1).astype(np.float32), qid=np.repeat(np.arange(s.k, e), C), feature_names=fn)
        s.k = e
        return True


t0 = time.time()
params = dict(objective='rank:ndcg', tree_method='hist', device='cuda', eta=0.1, max_depth=8, min_child_weight=20, subsample=0.8,
              colsample_bytree=0.7, max_bin=128, nthread=4, lambdarank_pair_method='topk', lambdarank_num_pair_per_sample=16, eval_metric='ndcg@50')
dtr = xgb.QuantileDMatrix(It(a, b), max_bin=128, nthread=4)
print('dmatrix', time.time() - t0, flush=True)
bst = xgb.train(params, dtr, rounds, evals=[(dtr, 'train')], verbose_eval=150)
bst.save_model(OUT + tag + '_s1.json')
del dtr
print('trained', time.time() - t0, flush=True)
P = np.zeros((a, C), np.float32)
for i in range(0, a, 4000):
    j = min(a, i + 4000)
    P[i:j] = bst.predict(xgb.DMatrix(mat(H, i, j), feature_names=fn, nthread=4)).reshape(-1, C)
CA = np.load(OUT + tag + '_holdout_cand.npy')[:a]
P[CA < 0] = -1e9
np.save(OUT + tag + '_s1_holdout.npy', P)
d = load()
h = d['h']
hid = lists(h['hid_ptr'], h['hid_idx'], range(NVAL))
o = np.argsort(-P[:NVAL], 1)[:, :50]
evaluate(np.take_along_axis(CA[:NVAL], o, 1), hid, h['scenario'][:NVAL], name='stage1 (trained on %d..%d) |' % (a, b))
T = blocks('test')
PT = bst.predict(xgb.DMatrix(mat(T, 0, T[0].shape[0]), feature_names=fn, nthread=4)).reshape(-1, C)
PT[np.load(OUT + tag + '_test_cand.npy') < 0] = -1e9
np.save(OUT + tag + '_s1_test.npy', PT)
print('done', time.time() - t0, flush=True)
