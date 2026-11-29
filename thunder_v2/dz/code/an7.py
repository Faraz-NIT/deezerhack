"""Would a candidate rebuild (v4) with the new sources pay off? Recall of unions vs the v3 candidate set."""
import numpy as np, os
from common import *
F = os.path.expanduser('~/dz/feat/'); S = os.path.expanduser('~/dz/src/')
d = load(); h = d['h']; nv = NVAL
hid = lists(h['hid_ptr'], h['hid_idx'], range(nv)); scen = h['scenario'][:nv]
CA = np.load(F + 'v3_holdout_cand.npy')[:nv]
src = {n: np.load(S + n + '_holdout_ix.npy', mmap_mode='r')[:nv] for n in ['nn2', 'dnn', 'dhy', 'prf', 'knnA']}
def rec(sets):
    r = np.zeros(nv)
    for i in range(nv):
        u = np.unique(np.concatenate([s[i] for s in sets]))
        r[i] = np.isin(hid[i], u).mean()
    return sum(W[s] * r[scen == s].mean() for s in range(6))
print('v3 cands (600): %.4f' % rec([CA]))
for n in src:
    print('  %s top500 alone %.4f | top50 hits missing from v3 cands (share of its top-50 hits): %.4f' % (n, rec([src[n]]), np.mean([(np.isin(src[n][i][:50], hid[i]) & ~np.isin(src[n][i][:50], CA[i])).sum() / max(1, np.isin(src[n][i][:50], hid[i]).sum()) for i in range(nv)])))
for k in [100, 200, 300, 500]:
    print('v3 + nn2[:%d] + dnn[:%d] + dhy[:%d]: %.4f (mean size %.0f)' % (k, k, k, rec([CA, src['nn2'][:, :k], src['dnn'][:, :k], src['dhy'][:, :k]]), np.mean([len(np.unique(np.concatenate([CA[i], src['nn2'][i, :k], src['dnn'][i, :k], src['dhy'][i, :k]]))) for i in range(0, nv, 50)])))
print('v3 + nn2[:300]: %.4f' % rec([CA, src['nn2'][:, :300]]))
