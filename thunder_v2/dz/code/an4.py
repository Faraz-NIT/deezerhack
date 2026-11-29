"""Where does the v2 ranker stand, per query type? Also: oracle headroom inside the candidate set."""
import numpy as np, os, sys
from common import *
F = os.path.expanduser('~/dz/feat/')
name = sys.argv[1] if len(sys.argv) > 1 else 'v2+cooc+nn'
tag = name.split('+')[0]
d = load(); h = d['h']
P = np.load(F + name + '_val_pred.npy'); CA = np.load(F + tag + '_holdout_cand.npy')[:NVAL]; Y = np.load(F + tag + '_holdout_y.npy')[:NVAL]
qf = np.load(os.path.expanduser('~/dz/src/qf_holdout.npy'))[:NVAL]
hid = lists(h['hid_ptr'], h['hid_idx'], range(NVAL)); scen = h['scenario'][:NVAL]
o = np.argsort(-P, 1)[:, :50]; rec = np.take_along_axis(CA, o, 1)
sc, out, nd, rc = evaluate(rec, hid, scen, name='ranker')
nh = np.array([len(x) for x in hid]); hits = Y.sum(1)
# oracle: all candidate hits ranked first
disc = 1 / np.log2(np.arange(2, 52)); cd = np.concatenate([[0], np.cumsum(disc)])
ond = cd[np.minimum(hits, 50)] / cd[np.minimum(nh, 50)]; orc = np.minimum(hits, 50) / nh
N = sum(W[s] * ond[scen == s].mean() for s in range(6)); R = sum(W[s] * orc[scen == s].mean() for s in range(6))
print('ORACLE within candidates: ndcg %.4f recall %.4f score %.4f' % (N, R, 2 * N * R / (N + R)))
print('per-query recall@50 distribution: zero=%.3f  <0.1=%.3f  >0.5=%.3f' % ((rc == 0).mean(), (rc < 0.1).mean(), (rc > 0.5).mean()))
for s in [2, 3, 4, 5]:
    m = scen == s
    print(SC[s])
    for lo, hi in [(0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)]:
        k = m & (qf[:, 0] >= lo) & (qf[:, 0] < hi)
        if k.sum() > 5: print('   top-overlap [%.1f,%.1f) share %.3f  ndcg %.3f recall %.3f | oracle recall %.3f | mean hidden %.0f' % (lo, hi, k.sum() / m.sum(), nd[k].mean(), rc[k].mean(), orc[k].mean(), nh[k].mean()))
print('by hidden size (all scenarios):')
for lo, hi in [(1, 5), (5, 15), (15, 40), (40, 80), (80, 150), (150, 999)]:
    k = (nh >= lo) & (nh < hi)
    print('   |T| in [%d,%d) share %.3f ndcg %.3f recall %.3f oracle recall %.3f cand-recall %.3f' % (lo, hi, k.mean(), nd[k].mean(), rc[k].mean(), orc[k].mean(), (hits / nh)[k].mean()))
