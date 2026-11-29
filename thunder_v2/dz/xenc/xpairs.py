"""Exact per-pair co-occurrence counts between every seed and every candidate (holdout playlists excluded).
usage: xpairs.py <tag> [cap=1000]
 -> ~/dz/xenc/<tag>_{holdout,test}_pair.npy  float16 [Q, C, SMAX] = log1p(count(seed_j, cand_c))   (0 where no seed)
 -> ~/dz/xenc/cnt.npy float32 [N] training-playlist count of every track (holdout excluded)
Same algorithm as ~/dz/code/cooc.py (matrix M)."""
import numpy as np, torch, time, sys, os
sys.path.insert(0, os.path.expanduser('~/dz/code'))
torch.set_num_threads(2)
from common import *
from knn import KNN, dev
from knn_src import queries
from knn3 import expand2

FEAT = os.path.expanduser('~/dz/feat/')
XD = os.path.expanduser('~/dz/xenc/')


def main(tag, cap=1000):
    d = load()
    h = d['h']
    m = KNN(d['ptr'], d['idx'], d['titles'], d['N'], exclude=h['pl'])
    N = m.N
    np.save(XD + 'cnt.npy', m.cnt.cpu().numpy())
    sets = {w: queries(d, w)[0] for w in ['holdout', 'test']}
    SMAX = max(max(len(x) for x in s) for s in sets.values())

    @torch.no_grad()
    def pairM(seeds, cand):
        B, C = cand.shape
        nl = [len(x) for x in seeds]
        S = SMAX
        if sum(nl) == 0:
            return torch.zeros(B, C, S, device=dev)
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
        step = 40000
        for a in range(0, len(pl), step):
            p = pl[a:a + step]
            rep2, fl, _ = expand2(m.rptr, p)
            e = rep1[a:a + step][rep2]
            key = qb[e] * N + m.ridx[fl]
            pos = torch.searchsorted(cks, key).clamp_max(len(cks) - 1)
            ok = cks[pos] == key
            M.index_add_(0, order[pos[ok]] * S + qj[e[ok]], scale[e[ok]])
        return M.view(B, C, S)

    for which in ['holdout', 'test']:
        seeds = sets[which]
        CA = np.load(FEAT + tag + '_' + which + '_cand.npy', mmap_mode='r')
        Q, C = CA.shape
        tmp = XD + tag + '_' + which + '_pair.tmp.npy'
        X = np.lib.format.open_memmap(tmp, 'w+', np.float16, (Q, C, SMAX))
        t0 = time.time()
        bs = 40
        for b0 in range(0, Q, bs):
            X[b0:b0 + bs] = torch.log1p(pairM(seeds[b0:b0 + bs], np.asarray(CA[b0:b0 + bs]))).half().cpu().numpy()
            if b0 % 8000 == 0:
                print(which, b0, round(time.time() - t0), flush=True)
        X.flush()
        del X
        os.replace(tmp, XD + tag + '_' + which + '_pair.npy')
    print('pairs done', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1000)
