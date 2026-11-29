"""Copy of ~/dz/code/rank2.py (identical XGBoost params / protocol: train on holdout rows 10000..10000+ntr, validate on 0..9999)
with two changes: (1) low RAM: QuantileDMatrix built directly on the GPU from a chunk iterator of CUDA tensors (the host
never holds the 24M x F float32 matrix; host-side QuantileDMatrix needed >33 GB RAM),
(2) reads extra blocks from ~/dz/feat or ~/dz/xenc and writes ONLY into ~/dz/xenc.
usage: xrank.py <tag> [ntrain=40000] [objective=rank:ndcg] [rounds=1000] --extra cooc,nn[,xenc] [--name suffix] [--cols xenc:0]"""
import numpy as np, xgboost as xgb, sys, os, json, time, types, torch
if 'cupy' not in sys.modules:         # xgboost only needs `cupy.bool_` to accept objects with __cuda_array_interface__ (torch tensors)
    try:
        import cupy
    except ImportError:
        _m = types.ModuleType('cupy')
        _m.bool_ = np.bool_
        sys.modules['cupy'] = _m
sys.path.insert(0, os.path.expanduser('~/dz/code'))
from common import *
OUT = os.path.expanduser('~/dz/feat/')
WOUT = os.path.expanduser('~/dz/xenc/')
tag = sys.argv[1]
ntr = int(sys.argv[2]) if len(sys.argv) > 2 else 40000
obj = sys.argv[3] if len(sys.argv) > 3 else 'rank:ndcg'
rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
extras = sys.argv[sys.argv.index('--extra') + 1].split(',') if '--extra' in sys.argv else []
name = tag + ''.join('+' + e for e in extras) + (sys.argv[sys.argv.index('--name') + 1] if '--name' in sys.argv else '')
find = lambda f: OUT + f if os.path.exists(OUT + f) else WOUT + f
fn = json.load(open(OUT + tag + '_features.json'))
for e in extras:
    fn = fn + json.load(open(find(tag + '_' + e + '_features.json')))
X = np.load(OUT + tag + '_holdout_X.npy', mmap_mode='r')
XE = [np.load(find(tag + '_holdout_' + e + '.npy'), mmap_mode='r') for e in extras]
Y = np.load(OUT + tag + '_holdout_y.npy', mmap_mode='r')
CA = np.load(OUT + tag + '_holdout_cand.npy', mmap_mode='r')
h = np.load(O + 'holdout.npz')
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


class It(xgb.DataIter):
    def __init__(s, a, b, step=1000):
        s.a, s.b, s.step, s.i, s.cur = a, b, step, a, None
        super().__init__()

    def reset(s):
        s.i = s.a

    def next(s, input_data):
        if s.i >= s.b:
            return False
        a, b = s.i, min(s.i + s.step, s.b)
        s.cur = torch.from_numpy(mat(a, b)).cuda()
        kw = dict(data=s.cur, label=np.asarray(Y[a:b]).reshape(-1).astype(np.float32), feature_names=fn)
        if obj.startswith('rank'):
            kw['qid'] = np.repeat(np.arange(a, b), C)
        input_data(**kw)
        s.i = b
        return True


dtr = xgb.QuantileDMatrix(It(NVAL, NVAL + ntr), max_bin=128, nthread=4)
dva = xgb.QuantileDMatrix(It(0, NVAL), ref=dtr, max_bin=128, nthread=4)
torch.cuda.empty_cache()
print('matrices', time.time() - t0, flush=True)
params = dict(objective=obj, tree_method='hist', device='cuda', eta=0.08, max_depth=8, min_child_weight=20, subsample=0.8,
              colsample_bytree=0.7, max_bin=128, nthread=4)
if obj.startswith('rank'):
    params.update(lambdarank_pair_method='topk', lambdarank_num_pair_per_sample=16, eval_metric='ndcg@50')
else:
    params.update(eval_metric='logloss')
bst = xgb.train(params, dtr, rounds, evals=[(dva, 'val')], verbose_eval=100, early_stopping_rounds=60)
print('trained', time.time() - t0, 'best_it', bst.best_iteration, flush=True)
bst.save_model(WOUT + 'xgb_' + name + '.json')


def top50(pred, cand):
    pred = pred.reshape(-1, C).copy()
    pred[cand < 0] = -1e9
    o = np.argsort(-pred, 1)[:, :50]
    return np.take_along_axis(cand, o, 1), pred


pv = bst.predict(dva, iteration_range=(0, bst.best_iteration + 1))
rec, pv = top50(pv, np.asarray(CA[:NVAL]))
np.save(WOUT + 'xgb_' + name + '_val_pred.npy', pv)
sc, out, _, _ = evaluate(rec, hid, scen[:NVAL], name='RANKER ' + name + ' ' + obj + ' ntr=' + str(ntr) + ' |')
imp = bst.get_score(importance_type='total_gain')
tot = sum(imp.values())
print('top features:', ', '.join(k + ':' + str(round(100 * v / tot, 1)) for k, v in sorted(imp.items(), key=lambda kv: -kv[1])[:20]))
json.dump({'score': sc, 'detail': {k: list(v) for k, v in out.items()}, 'best_it': bst.best_iteration}, open(WOUT + 'xgb_' + name + '_metrics.json', 'w'))
