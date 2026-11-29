"""Pseudo-relevance feedback neighbour pass: first-stage top predictions become soft extra seeds.
modes: tune <n> | src <name> <json-params>"""
import numpy as np, torch, time, sys, os, json
from common import *
from knn import KNN, dev
from knn_src import queries
from knn3 import expand2
OUT = os.path.expanduser('~/dz/src/')
FE = os.path.expanduser('~/dz/feat/')
tag = 'v3'


class KNN4(KNN):
    @torch.no_grad()
    def recommend(s, seeds, titles, pseudo, pwt, K=1000, a=.41, c=.49, g=1.43, b=.085, tw=.91, ta=.58, topn=500, nb=10, excl_pseudo=False):
        B = len(seeds)
        S = torch.zeros(B, s.P, device=dev)
        nl = [len(x) for x in seeds]
        qb = torch.tensor(np.repeat(np.arange(B), nl), device=dev)
        qt = torch.tensor(np.concatenate(seeds).astype(np.int64), device=dev)
        if len(qt):
            rep, fl, _ = expand2(s.cptr, qt)
            S.view(-1).index_add_(0, qb[rep] * s.P + s.cidx[fl], (s.cnt[qt] + 1).pow(-a)[rep])
        k = pseudo.shape[1]
        pb = torch.arange(B, device=dev).repeat_interleave(k)
        pt = torch.tensor(pseudo.astype(np.int64), device=dev).reshape(-1)
        pw = torch.tensor(pwt, device=dev, dtype=torch.float32).reshape(-1)
        ok = (pt >= 0) & (pw > 0)
        pb, pt, pw = pb[ok], pt[ok], pw[ok]
        if len(pt):
            rep, fl, _ = expand2(s.cptr, pt)
            S.view(-1).index_add_(0, pb[rep] * s.P + s.cidx[fl], ((s.cnt[pt] + 1).pow(-a) * pw)[rep])
        tb = [(i, s.t2id[t]) for i, t in enumerate(titles) if t and t in s.t2id]
        if tb and tw > 0:
            tb = torch.tensor(tb, device=dev)
            rep, fl, _ = expand2(s.tptr, tb[:, 1])
            tcnt = (s.tptr[tb[:, 1] + 1] - s.tptr[tb[:, 1]]).float()
            S.view(-1).index_add_(0, tb[rep, 0] * s.P + s.tidx[fl], tw * tcnt.pow(-ta)[rep])
        S = S / (s.len + nb).pow(c)
        K = min(K, s.P)
        w, p = torch.topk(S, K, dim=1)
        del S
        w = w.pow(g)
        fpl = p.reshape(-1)
        fw = w.reshape(-1)
        nz = fw > 0
        fb = torch.arange(B, device=dev).repeat_interleave(K)[nz]
        fpl = fpl[nz]
        fw = fw[nz]
        rep, fl, _ = expand2(s.rptr, fpl)
        uniq, inv = torch.unique(fb[rep] * s.N + s.ridx[fl], return_inverse=True)
        sums = torch.zeros(len(uniq), device=dev).index_add_(0, inv, fw[rep])
        del inv, rep, fl
        ub = uniq // s.N
        ut = uniq % s.N
        sums = sums / (s.cnt[ut] + 5).pow(b)
        if len(qt):
            sums[torch.isin(uniq, qb * s.N + qt)] = 0
        if excl_pseudo and len(pt):
            sums[torch.isin(uniq, pb * s.N + pt)] = 0
        counts = torch.bincount(ub, minlength=B)
        start = torch.cumsum(counts, 0) - counts
        pos = torch.arange(len(uniq), device=dev) - start[ub]
        mu = max(int(counts.max()) if len(uniq) else 0, topn)
        pad = torch.zeros(B, mu, device=dev)
        ipad = torch.full((B, mu), -1, device=dev, dtype=torch.int64)
        pad[ub, pos] = sums
        ipad[ub, pos] = ut
        sc, sel = pad.topk(topn, dim=1)
        ix = ipad.gather(1, sel)
        ix[sc <= 0] = -1
        return ix.int().cpu().numpy(), sc.cpu().numpy()


def pseudo_of(P, CA, k, lam, rho):
    o = np.argsort(-P, 1)[:, :k]
    ps = np.take_along_axis(CA, o, 1)
    w = np.tile(lam * rho ** np.arange(k), (len(P), 1)).astype(np.float32)
    w[np.take_along_axis(P, o, 1) < -1e8] = 0
    return ps, w


def run(m, seeds, titles, ps, w, bs=50, **kw):
    I, Sc = [], []
    for i in range(0, len(seeds), bs):
        ix, sc = m.recommend(seeds[i:i + bs], titles[i:i + bs], ps[i:i + bs], w[i:i + bs], **kw)
        I.append(ix)
        Sc.append(sc)
    return np.concatenate(I), np.concatenate(Sc)


if __name__ == '__main__':
    d = load()
    h = d['h']
    m = KNN4(d['ptr'], d['idx'], d['titles'], d['N'], exclude=h['pl'])
    P1 = os.environ.get('P1')           # e.g. xenc2 -> use that block's first column (out-of-fold for all rows) as the pass-1 score
    P = np.nan_to_num(np.asarray(np.load(FE + tag + '_holdout_' + P1 + '.npy', mmap_mode='r')[:, :, 0]).astype(np.float32), nan=-1e9) if P1 else np.load(FE + tag + '_s1_holdout.npy')
    A = len(P)
    CA = np.load(FE + tag + '_holdout_cand.npy')[:A]
    seeds, titles = queries(d, 'holdout')
    if sys.argv[1] == 'tune':
        nv = int(sys.argv[2])
        hid = lists(h['hid_ptr'], h['hid_idx'], range(nv))
        scen = h['scenario'][:nv]
        for k, lam, rho, kw in [(1, 0.0, 1.0, {}), (10, 0.3, 0.9, {}), (10, 0.6, 0.9, {}), (20, 0.3, 0.95, {}), (20, 0.6, 0.95, {}), (30, 0.5, 0.97, {}), (50, 0.3, 1.0, {}), (20, 1.0, 0.95, {}),
                                (20, 0.6, 0.95, dict(K=300, g=2.0)), (20, 0.6, 0.95, dict(K=3000, g=1.2))]:
            ps, w = pseudo_of(P[:nv], CA[:nv], k, lam, rho)
            ix, _ = run(m, seeds[:nv], titles[:nv], ps, w, topn=50, **kw)
            evaluate(ix, hid, scen, name='k=%d lam=%.1f rho=%.2f %s |' % (k, lam, rho, kw))
    else:
        nm = sys.argv[2]
        cfg = json.loads(sys.argv[3])
        k, lam, rho = cfg.pop('k'), cfg.pop('lam'), cfg.pop('rho')
        M = 500
        IX = np.full((len(seeds), M), -1, np.int32)
        SCO = np.zeros((len(seeds), M), np.float32)
        ps, w = pseudo_of(P, CA, k, lam, rho)
        IX[:A], SCO[:A] = run(m, seeds[:A], titles[:A], ps, w, topn=M, **cfg)
        np.save(OUT + nm + '_holdout_ix.npy', IX)
        np.save(OUT + nm + '_holdout_sc.npy', SCO)
        hid = lists(h['hid_ptr'], h['hid_idx'], range(NVAL))
        evaluate(IX[:NVAL, :50], hid, h['scenario'][:NVAL], name=nm + ' |')
        seeds, titles = queries(d, 'test')
        PT = np.nan_to_num(np.asarray(np.load(FE + tag + '_test_' + P1 + '.npy', mmap_mode='r')[:, :, 0]).astype(np.float32), nan=-1e9) if P1 else np.load(FE + tag + '_s1_test.npy')
        ps, w = pseudo_of(PT, np.load(FE + tag + '_test_cand.npy'), k, lam, rho)
        IX, SCO = run(m, seeds, titles, ps, w, topn=M, **cfg)
        np.save(OUT + nm + '_test_ix.npy', IX)
        np.save(OUT + nm + '_test_sc.npy', SCO)
        print('done')
