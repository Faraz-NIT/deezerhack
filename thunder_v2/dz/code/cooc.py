"""Pairwise seed x candidate co-occurrence features for an existing candidate set.
usage: cooc.py <tag> [cap=1000]   -> ~/dz/feat/<tag>_{holdout,test}_cooc.npy  [Q, C, 17] float16"""
import numpy as np, torch, time, sys, os, json
from common import *
from knn import KNN, dev
from knn_src import queries
from knn3 import expand2
OUT = os.path.expanduser('~/dz/feat/')
tag = sys.argv[1]
cap = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
FN = ['co_pcs_mean', 'co_pcs_max', 'co_pcs_min', 'co_psc_mean', 'co_psc_max', 'co_psc_min', 'co_cos_mean', 'co_cos_max', 'co_cos_min',
      'co_nz_frac', 'co_pcs_last', 'co_cos_last', 'co_cos_last3', 'co_lsum', 'co_lmax', 'co_cos_med', 'co_cos_posw']
json.dump(FN, open(OUT + tag + '_cooc_features.json', 'w'))
d = load()
h = d['h']
m = KNN(d['ptr'], d['idx'], d['titles'], d['N'], exclude=h['pl'])
N = m.N


@torch.no_grad()
def feats(seeds, cand):
    B, C = cand.shape
    nl = [len(x) for x in seeds]
    S = max(max(nl), 1)
    out = torch.full((B, C, len(FN)), float('nan'), device=dev)
    if sum(nl) == 0:
        return out
    cand = torch.tensor(cand.astype(np.int64), device=dev)
    ck = (torch.arange(B, device=dev)[:, None] * N + cand.clamp_min(0)).reshape(-1)
    ck[cand.reshape(-1) < 0] = -1
    cks, order = torch.sort(ck)
    qb = torch.tensor(np.repeat(np.arange(B), nl), device=dev)
    qj = torch.tensor(np.concatenate([np.arange(n) for n in nl]), device=dev)
    qt = torch.tensor(np.concatenate(seeds).astype(np.int64), device=dev)
    c = (m.cptr[qt + 1] - m.cptr[qt])
    take = c.clamp_max(cap)
    rep1 = torch.repeat_interleave(torch.arange(len(qt), device=dev), take)
    cs = torch.cumsum(take, 0) - take
    off = torch.arange(int(take.sum()), device=dev) - cs[rep1]
    pl = m.cidx[m.cptr[qt][rep1] + (off * c[rep1]) // take[rep1].clamp_min(1)]
    scale = (c.float() / take.clamp_min(1).float())
    M = torch.zeros(B * C * S, device=dev)
    # chunk the second expansion to bound memory
    step = 40000
    for a in range(0, len(pl), step):
        p = pl[a:a + step]
        rep2, fl, _ = expand2(m.rptr, p)
        e = rep1[a:a + step][rep2]
        key = qb[e] * N + m.ridx[fl]
        pos = torch.searchsorted(cks, key).clamp_max(len(cks) - 1)
        ok = cks[pos] == key
        M.index_add_(0, order[pos[ok]] * S + qj[e[ok]], scale[e[ok]])
    M = M.view(B, C, S)
    sd = torch.full((B, S), -1, device=dev, dtype=torch.int64)
    sd[qb, qj] = qt
    sv = sd >= 0
    cs_ = m.cnt[sd.clamp_min(0)] * sv
    cc_ = m.cnt[cand.clamp_min(0)]
    ok_s = (cs_ > 0)
    nv = ok_s.sum(1).float().clamp_min(1)[:, None]
    pcs = M / cs_.clamp_min(1)[:, None, :]
    psc = M / cc_.clamp_min(1)[:, :, None]
    co = M / (cs_.clamp_min(1)[:, None, :] * cc_.clamp_min(1)[:, :, None]).sqrt()
    mk = ok_s[:, None, :]
    k = 0
    for v in (pcs, psc, co):
        out[:, :, k] = (v * mk).sum(-1) / nv
        out[:, :, k + 1] = v.masked_fill(~mk, -1).max(-1).values
        out[:, :, k + 2] = v.masked_fill(~mk, 1e9).min(-1).values
        k += 3
    out[:, :, 9] = ((M > 0) & mk).sum(-1).float() / nv
    nsd = sv.sum(1)
    li = (nsd - 1).clamp_min(0)
    bi = torch.arange(B, device=dev)
    out[:, :, 10] = pcs[bi, :, li]
    out[:, :, 11] = co[bi, :, li]
    ar = torch.arange(S, device=dev)[None, :]
    l3 = ((ar >= (nsd[:, None] - 3)) & sv & ok_s)
    out[:, :, 12] = (co * l3[:, None, :]).sum(-1) / l3.sum(1).float().clamp_min(1)[:, None]
    out[:, :, 13] = torch.log1p(M.sum(-1))
    out[:, :, 14] = torch.log1p(M.max(-1).values)
    out[:, :, 15] = co.masked_fill(~mk, float('nan')).nanmedian(-1).values
    pwt = (0.85 ** (nsd[:, None] - 1 - ar).clamp_min(0).float()) * ok_s
    out[:, :, 16] = (co * pwt[:, None, :]).sum(-1) / pwt.sum(1).clamp_min(1e-9)[:, None]
    bad = (ok_s.sum(1) == 0)
    out[bad] = float('nan')
    out[cand < 0] = float('nan')
    return out


for which in ['holdout', 'test']:
    seeds, _ = queries(d, which)
    CA = np.load(OUT + tag + '_' + which + '_cand.npy')
    Q, C = CA.shape
    X = np.lib.format.open_memmap(OUT + tag + '_' + which + '_cooc.npy', 'w+', np.float16, (Q, C, len(FN)))
    t0 = time.time()
    bs = 40
    for b0 in range(0, Q, bs):
        X[b0:b0 + bs] = feats(seeds[b0:b0 + bs], CA[b0:b0 + bs]).half().cpu().numpy()
        if b0 % 4000 == 0:
            print(which, b0, round(time.time() - t0), flush=True)
    X.flush()
print('done')
