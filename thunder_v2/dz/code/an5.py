"""Quick tests on the neighbour model: playlist popularity (nb_favorites) weighting, hub down-weighting."""
import numpy as np, torch, os, pyarrow.parquet as pq
from common import *
from knn import KNN, expand, dev
d = load(); h = d['h']
m = KNN(d['ptr'], d['idx'], d['titles'], d['N'], exclude=h['pl'])
fav = torch.tensor(pq.read_table(O + 'train_meta.parquet', columns=['nb_favorites'])['nb_favorites'].to_numpy(zero_copy_only=False).astype(np.float32), device=dev)
lf = torch.log1p(fav.clamp_min(0))
nv = 4000
seeds = lists(h['seed_ptr'], h['seed_idx'], range(nv)); hid = lists(h['hid_ptr'], h['hid_idx'], range(nv)); scen = h['scenario'][:nv]
titles = [d['titles'][p] if HAS_TITLE[s] else None for p, s in zip(h['pl'][:nv], scen)]
BASE = dict(K=1000, a=.41, c=.49, g=1.43, b=.085, tw=.91, ta=.58)


@torch.no_grad()
def rec(sd, tt, phi=0.0, K=1000, a=.41, c=.49, g=1.43, b=.085, tw=.91, ta=.58, nb=10):
    B = len(sd)
    S = m.sims(sd, tt, a, tw, ta) / (m.len + nb).pow(c)
    if phi != 0:
        S = S * (1 + lf).pow(phi)
    w, p = torch.topk(S, K, dim=1); w = w.pow(g)
    out = torch.zeros(B, m.N, device=dev)
    fp = p.reshape(-1); fw = w.reshape(-1); nz = fw > 0
    fb = torch.arange(B, device=dev).repeat_interleave(K)[nz]; fp = fp[nz]; fw = fw[nz]
    r, it = expand(m.rptr, m.ridx, fp)
    out.view(-1).index_add_(0, fb[r] * m.N + it, fw[r])
    out = out / (m.cnt + 5).pow(b)
    qb = torch.tensor(np.repeat(np.arange(B), [len(x) for x in sd]), device=dev); qt = torch.tensor(np.concatenate(sd).astype(np.int64), device=dev)
    out[qb, qt] = -1
    return torch.topk(out, 50, dim=1).indices.cpu().numpy()


print('fav pct', np.percentile(fav.cpu().numpy(), [50, 90, 99]))
for phi in [0.0, 0.15, 0.3, 0.6, -0.15]:
    ix = np.concatenate([rec(seeds[i:i + 100], titles[i:i + 100], phi=phi) for i in range(0, nv, 100)])
    evaluate(ix, hid, scen, name='phi=%.2f' % phi)
