"""(a) Price of 110k playlists: KNN on validation with the normal 890k graph vs. with a further random 110k removed.
(c) Does file row order carry information? overlap of adjacent training rows vs random pairs."""
import numpy as np, torch
from common import *
from knn import KNN, dev
from knn3 import KNN3, run
d = load(); h = d['h']
ptr, idx = d['ptr'], d['idx']
rng = np.random.default_rng(1)
# (c)
def jac(a, b):
    A = idx[ptr[a]:ptr[a + 1]]; B = idx[ptr[b]:ptr[b + 1]]
    return len(np.intersect1d(A, B)) / max(1, min(len(A), len(B)))
rows = rng.choice(len(ptr) - 2, 20000, replace=False)
adj = np.mean([jac(r, r + 1) > 0 for r in rows]); rnd = np.mean([jac(r, s) > 0 for r, s in zip(rows, rng.permutation(rows))])
adjm = np.mean([jac(r, r + 1) for r in rows]); rndm = np.mean([jac(r, s) for r, s in zip(rows, rng.permutation(rows))])
print('adjacent rows sharing a track: %.4f (random pairs %.4f); mean overlap %.5f vs %.5f' % (adj, rnd, adjm, rndm), flush=True)
t = d['titles']; print('adjacent rows same title: %.4f; random %.4f' % (np.mean([t[r] == t[r + 1] for r in rows]), np.mean([t[r] == t[s] for r, s in zip(rows, rng.permutation(rows))])), flush=True)
# (a)
nv = 5000
seeds = lists(h['seed_ptr'], h['seed_idx'], range(nv)); hid = lists(h['hid_ptr'], h['hid_idx'], range(nv)); scen = h['scenario'][:nv]
titles = [d['titles'][p] if HAS_TITLE[s] else None for p, s in zip(h['pl'][:nv], scen)]
BASE = dict(K=1000, a=.41, c=.49, g=1.43, b=.085, tw=.91, ta=.58, tau=1e9, beta=1.0, floor=1.0)
keep = np.setdiff1d(np.arange(len(ptr) - 1), h['pl'])
for name, extra in [('890k graph', None), ('780k graph (random 110k more removed)', rng.choice(keep, 110000, replace=False)), ('670k graph (220k removed)', rng.choice(keep, 220000, replace=False))]:
    ex = h['pl'] if extra is None else np.concatenate([h['pl'], extra])
    m = KNN3(ptr, idx, d['titles'], d['N'], exclude=ex)
    ix, _ = run(m, seeds, titles, topn=50, **BASE)
    evaluate(ix, hid, scen, name=name + ' |')
    del m; torch.cuda.empty_cache()
