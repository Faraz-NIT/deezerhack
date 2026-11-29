"""Where is the remaining gap? Hidden tracks by training-frequency band: share of hidden mass, in-candidate rate, in-top-50 rate."""
import numpy as np, os, sys
from common import *
F = os.path.expanduser('~/dz/feat/')
name = sys.argv[1]
d = load(); h = d['h']
cnt = np.load(F + 'item_stats.npz')['cnt']
P = np.load(F + name + '_val_pred.npy'); CV = np.load(F + name + '_val_cand.npy')
CA = np.load(F + 'v3_holdout_cand.npy')[:NVAL]
hid = lists(h['hid_ptr'], h['hid_idx'], range(NVAL)); seeds = lists(h['seed_ptr'], h['seed_idx'], range(NVAL)); scen = h['scenario'][:NVAL]
top = np.take_along_axis(CV, np.argsort(-P, 1)[:, :50], 1)
bands = [(0, 1), (1, 3), (3, 10), (10, 30), (30, 100), (100, 1000), (1000, 1e9)]
tot = np.zeros(len(bands)); inc = np.zeros(len(bands)); int50 = np.zeros(len(bands)); rec_pred = np.zeros(len(bands))
for i in range(NVAL):
    w = W[scen[i]] / (scen == scen[i]).sum() / len(hid[i])          # contribution of one hidden track to the test-weighted macro recall
    c = cnt[hid[i]]; a = np.isin(hid[i], CA[i]); b = np.isin(hid[i], top[i]); pc = cnt[top[i]]
    for k, (lo, hi) in enumerate(bands):
        m = (c >= lo) & (c < hi)
        tot[k] += w * m.sum(); inc[k] += w * (m & a).sum(); int50[k] += w * (m & b).sum()
        rec_pred[k] += ((pc >= lo) & (pc < hi)).sum()
print('band(train count)   share-of-recall-mass  in-candidates  in-top50   conversion(top50|cand)   share of our 50 slots')
for k, (lo, hi) in enumerate(bands):
    print('  [%4d,%5s)          %.3f                 %.3f          %.3f      %.3f                     %.3f' % (lo, 'inf' if hi > 1e8 else int(hi), tot[k], inc[k] / tot[k], int50[k] / tot[k], int50[k] / max(inc[k], 1e-9), rec_pred[k] / rec_pred.sum()))
print('total recall mass %.3f, in candidates %.4f, in top50 %.4f' % (tot.sum(), inc.sum(), int50.sum()))
