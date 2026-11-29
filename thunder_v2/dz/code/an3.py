"""How often does a training playlist contain most of a query's seeds, and how good is 'copy the best match'?"""
import numpy as np, torch, os
from common import *
from knn import KNN, expand, dev
d = load(); h = d['h']
m = KNN(d['ptr'], d['idx'], d['titles'], d['N'], exclude=h['pl'])
nv = 6000
seeds = lists(h['seed_ptr'], h['seed_idx'], range(nv)); hid = lists(h['hid_ptr'], h['hid_idx'], range(nv)); scen = h['scenario'][:nv]
res = {s: [] for s in range(6)}
bs = 200
for b0 in range(0, nv, bs):
    sd = seeds[b0:b0 + bs]; B = len(sd)
    S = m.sims(sd, [None] * B, a=0.0, tw=0.0)          # raw overlap counts (cnt+1)^0 = 1
    top, p = torch.topk(S, 20, dim=1)
    top = top.cpu().numpy(); p = p.cpu().numpy()
    rp = m.rptr.cpu().numpy() if b0 == 0 else rp
    ri = m.ridx.cpu().numpy() if b0 == 0 else ri
    for i in range(B):
        q = b0 + i; ns = len(sd[i])
        if ns < 5: continue
        hd = hid[q]; best = top[i, 0] / ns
        # precision of the non-seed tracks of the best matching playlist, and of top-5 union
        t = ri[rp[p[i, 0]]:rp[p[i, 0] + 1]]; t = t[~np.isin(t, sd[i])]
        prec = np.isin(t, hd).mean() if len(t) else 0.0
        rec = np.isin(hd, t).mean()
        nstrong = int((top[i] >= 0.8 * ns).sum())
        res[scen[q]].append((best, prec, rec, len(t), nstrong, len(hd)))
for s in [2, 3, 4, 5]:
    r = np.array(res[s]); print(SC[s], len(r))
    for lo, hi in [(0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)]:
        k = (r[:, 0] >= lo) & (r[:, 0] < hi)
        if k.sum(): print('   best-overlap frac in [%.1f,%.1f): share=%.3f  prec(best pl tracks)=%.3f  recall(best pl)=%.3f  mean#tracks=%.0f mean#strong=%.1f' % (lo, hi, k.mean(), r[k, 1].mean(), r[k, 2].mean(), r[k, 3].mean(), r[k, 4].mean()))
