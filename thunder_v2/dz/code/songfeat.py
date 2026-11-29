"""Song-level (version-collapsed) collaborative features.
Songs = connected components of tracks linked by (artist, normalised title) key or by Deezer lyrics_id (covers / remasters / live versions).
Blocks for an existing candidate set:  sco (17 pairwise co-occurrence stats at song level)  and  sknn (song-level neighbour vote: score, score/max, rank).
usage: songfeat.py <tag>"""
import numpy as np, torch, sys, os, json, time
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from common import *
from knn import KNN, dev
from knn_src import queries
from knn3 import expand2, KNN3
OUT = os.path.expanduser('~/dz/feat/')
tag = sys.argv[1]
t0 = time.time()
sf = OUT + 'track_song2.npy'
if not os.path.exists(sf):
    key = np.load(OUT + 'track_songkey.npy')
    ly = np.load(O + 'track_lyrics.npy')
    N = len(key)
    nk = int(key.max()) + 1
    nl = int(ly.max()) + 1
    r, c = [], []
    m = key >= 0
    r.append(np.flatnonzero(m)); c.append(N + key[m])
    m = ly >= 0
    r.append(np.flatnonzero(m)); c.append(N + nk + ly[m])
    r = np.concatenate(r); c = np.concatenate(c)
    g = coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(N + nk + nl, N + nk + nl))
    _, lab = connected_components(g, directed=False)
    song = np.unique(lab[:N], return_inverse=True)[1].astype(np.int32)
    np.save(sf, song)
    print('songs', song.max() + 1, 'from', N, 'tracks; (artist,title) keys alone gave', len(np.unique(np.where(key >= 0, key, nk + np.arange(N)))), flush=True)
song = np.load(sf)
NS = int(song.max()) + 1
d = load()
h = d['h']
# song-level training graph (duplicates inside a playlist removed, first occurrence kept)
ptr, idx = d['ptr'], d['idx']
ln = np.diff(ptr)
rows = np.repeat(np.arange(len(ln)), ln)
sidx = song[idx]
o = np.lexsort((np.arange(len(sidx)), sidx, rows))
dup = np.zeros(len(sidx), bool)
dup[o[1:]] = (rows[o[1:]] == rows[o[:-1]]) & (sidx[o[1:]] == sidx[o[:-1]])
keepm = ~dup
ptr2 = np.zeros(len(ptr), np.int64)
ptr2[1:] = np.cumsum(np.bincount(rows[keepm], minlength=len(ln)))
idx2 = sidx[keepm]
print('song graph: interactions', len(idx2), 'of', len(idx), round(time.time() - t0), flush=True)
m = KNN3(ptr2, idx2, d['titles'], NS, exclude=h['pl'])
songt = torch.tensor(song.astype(np.int64), device=dev)
FN = ['sco_pcs_mean', 'sco_pcs_max', 'sco_pcs_min', 'sco_psc_mean', 'sco_psc_max', 'sco_psc_min', 'sco_cos_mean', 'sco_cos_max', 'sco_cos_min',
      'sco_nz_frac', 'sco_pcs_last', 'sco_cos_last', 'sco_cos_last3', 'sco_lsum', 'sco_lmax', 'sco_lcnt', 'sco_cos_posw']
json.dump(FN, open(OUT + tag + '_sco_features.json', 'w'))
json.dump(['sknn_sc', 'sknn_nsc', 'sknn_rank'], open(OUT + tag + '_sknn_features.json', 'w'))
cap = 1000
N = NS


@torch.no_grad()
def feats(seeds, cand):
    """seeds: list of arrays of SONG ids (deduped); cand: [B, C] song ids (-1 padding; duplicates allowed)"""
    B, C = cand.shape
    nl = [len(x) for x in seeds]
    S = max(max(nl), 1)
    out = torch.full((B, C, len(FN)), float('nan'), device=dev)
    if sum(nl) == 0:
        return out
    # unique (row, song) keys for candidates; several candidate tracks may map to one song
    ck = torch.arange(B, device=dev)[:, None] * N + cand.clamp_min(0)
    ck[cand < 0] = -1
    uq, inv = torch.unique(ck.reshape(-1), return_inverse=True)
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
    M = torch.zeros(len(uq) * S, device=dev)
    for a in range(0, len(pl), 40000):
        p = pl[a:a + 40000]
        rep2, fl, _ = expand2(m.rptr, p)
        e = rep1[a:a + 40000][rep2]
        key = qb[e] * N + m.ridx[fl]
        pos = torch.searchsorted(uq, key).clamp_max(len(uq) - 1)
        ok = uq[pos] == key
        M.index_add_(0, pos[ok] * S + qj[e[ok]], scale[e[ok]])
    M = M.view(len(uq), S)[inv].view(B, C, S)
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
    out[:, :, 15] = torch.log1p(cc_)
    pwt = (0.85 ** (nsd[:, None] - 1 - ar).clamp_min(0).float()) * ok_s
    out[:, :, 16] = (co * pwt[:, None, :]).sum(-1) / pwt.sum(1).clamp_min(1e-9)[:, None]
    out[(ok_s.sum(1) == 0)] = float('nan')
    out[cand < 0] = float('nan')
    return out


KW = dict(K=1000, a=.41, c=.49, g=1.43, b=.085, tw=.91, ta=.58, tau=1e9, beta=1.0, floor=1.0)
for which in ['holdout', 'test']:
    seeds_t, titles = queries(d, which)
    seeds = [np.array(list(dict.fromkeys(song[s].tolist())), np.int64) for s in seeds_t]      # ordered unique songs
    CA = np.load(OUT + tag + '_' + which + '_cand.npy')
    Q, C = CA.shape
    X = np.lib.format.open_memmap(OUT + tag + '_' + which + '_sco.npy', 'w+', np.float16, (Q, C, len(FN)))
    X2 = np.lib.format.open_memmap(OUT + tag + '_' + which + '_sknn.npy', 'w+', np.float16, (Q, C, 3))
    bs = 40
    M_ = 800
    hits = 0
    for b0 in range(0, Q, bs):
        c = torch.tensor(CA[b0:b0 + bs].astype(np.int64), device=dev)
        cs = torch.where(c >= 0, songt[c.clamp_min(0)], torch.full_like(c, -1))
        X[b0:b0 + bs] = feats(seeds[b0:b0 + bs], cs).half().cpu().numpy()
        ix, sc = m.recommend(seeds[b0:b0 + bs], titles[b0:b0 + bs], topn=M_, **KW)
        ix = torch.tensor(ix.astype(np.int64), device=dev)
        sc = torch.tensor(sc, device=dev)
        B = c.shape[0]
        row = torch.arange(B, device=dev)[:, None]
        sk = (row * N + ix.clamp_min(0)).reshape(-1)
        sk[ix.reshape(-1) < 0] = -1
        sks, order = torch.sort(sk)
        ck = (row * N + cs.clamp_min(0)).reshape(-1)
        pos = torch.searchsorted(sks, ck).clamp_max(len(sks) - 1)
        ok = (sks[pos] == ck) & (cs.reshape(-1) >= 0)
        x = torch.full((B * C, 3), float('nan'), device=dev)
        src = order[pos[ok]]
        mx = sc.max(1, keepdim=True).values.clamp_min(1e-12)
        x[ok, 0] = sc.reshape(-1)[src]
        x[ok, 1] = (sc / mx).reshape(-1)[src]
        x[ok, 2] = (src % M_).float()
        hits += int(ok.sum())
        X2[b0:b0 + bs] = x.view(B, C, 3).half().cpu().numpy()
        if b0 % 8000 == 0:
            print(which, b0, round(time.time() - t0), flush=True)
    X.flush()
    X2.flush()
    print(which, 'done; candidates with a song-knn score: %.3f' % (hits / (Q * C)), flush=True)
print('done')
