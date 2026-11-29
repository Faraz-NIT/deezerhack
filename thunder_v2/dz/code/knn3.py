"""Order-aware playlist-neighbour CF: neighbour tracks are weighted by their position relative to the last matched seed.
modes:  tune <n>   |   src name1,name2 [M]   |   qf"""
import numpy as np, torch, time, sys, os, json
from common import *
from knn import KNN, dev
from knn_src import queries
OUT = os.path.expanduser('~/dz/src/')


def expand2(ptr, keys):
    st = ptr[keys]
    cnt = ptr[keys + 1] - st
    rep = torch.repeat_interleave(torch.arange(len(keys), device=keys.device), cnt)
    cs = torch.cumsum(cnt, 0) - cnt
    off = torch.arange(int(cnt.sum()), device=keys.device) - cs[rep]
    return rep, st[rep] + off, off


class KNN3(KNN):
    @torch.no_grad()
    def sims2(s, seeds, titles, a, tw, ta, pw=1.0):
        B = len(seeds)
        S = torch.zeros(B, s.P, device=dev)
        LP = torch.full((B, s.P), -1.0, device=dev)
        FP = torch.full((B, s.P), 1e6, device=dev)
        nl = [len(x) for x in seeds]
        qb = torch.tensor(np.repeat(np.arange(B), nl), device=dev)
        qt = torch.tensor(np.concatenate(seeds).astype(np.int64), device=dev)
        if len(qt):
            w = (s.cnt[qt] + 1).pow(-a)
            if pw != 1.0:
                rpos = torch.tensor(np.concatenate([np.arange(n)[::-1] for n in nl]).copy(), device=dev, dtype=torch.float32)
                w = w * (pw ** rpos)
            rep, fl, _ = expand2(s.cptr, qt)
            key = qb[rep] * s.P + s.cidx[fl]
            S.view(-1).index_add_(0, key, w[rep])
            ps = s.cpos[fl].float()
            LP.view(-1).scatter_reduce_(0, key, ps, 'amax', include_self=True)
            FP.view(-1).scatter_reduce_(0, key, ps, 'amin', include_self=True)
        tb = [(i, s.t2id[t]) for i, t in enumerate(titles) if t and t in s.t2id]
        if tb and tw > 0:
            tb = torch.tensor(tb, device=dev)
            rep, fl, _ = expand2(s.tptr, tb[:, 1])
            tcnt = (s.tptr[tb[:, 1] + 1] - s.tptr[tb[:, 1]]).float()
            S.view(-1).index_add_(0, tb[rep, 0] * s.P + s.tidx[fl], tw * tcnt.pow(-ta)[rep])
        return S, LP, FP, qb, qt

    @torch.no_grad()
    def recommend(s, seeds, titles, K=1000, a=0.4, c=0.5, g=1.4, b=0.08, tw=0.9, ta=0.58, topn=500, nb=10, pw=1.0,
                  tau=20.0, beta=0.3, floor=0.2, inside=1.0, ov=0.0):
        """ov>0: multiply neighbour weight by (overlap share of query seeds)^ov  (rewards near-duplicates)."""
        B = len(seeds)
        S, LP, FP, qb, qt = s.sims2(seeds, titles, a, tw, ta, pw)
        S = S / (s.len + nb).pow(c)
        K = min(K, s.P)
        w, p = torch.topk(S, K, dim=1)
        w = w.pow(g)
        if ov > 0:
            w = w * (w / w[:, :1].clamp_min(1e-12)).pow(ov)
        lp = LP.gather(1, p)
        fp_ = FP.gather(1, p)
        del S, LP, FP
        fpl = p.reshape(-1)
        fw = w.reshape(-1)
        nz = fw > 0
        fb = torch.arange(B, device=dev).repeat_interleave(K)[nz]
        fpl = fpl[nz]
        fw = fw[nz]
        flp = lp.reshape(-1)[nz]
        ffp = fp_.reshape(-1)[nz]
        rep, fl, off = expand2(s.rptr, fpl)
        dl = off.float() - flp[rep]
        after = floor + (1 - floor) * torch.exp(-(dl - 1).clamp_min(0) / tau)
        pwt = torch.where(dl > 0, after, torch.where(off.float() >= ffp[rep], torch.full_like(dl, inside), torch.full_like(dl, beta)))
        pwt = torch.where(flp[rep] < 0, torch.ones_like(pwt), pwt)       # title-only neighbour: no positional info
        # sparse accumulation (no dense [B, N] matrix)
        uniq, inv = torch.unique(fb[rep] * s.N + s.ridx[fl], return_inverse=True)
        sums = torch.zeros(len(uniq), device=dev).index_add_(0, inv, fw[rep] * pwt)
        del inv, rep, fl, off, dl, after, pwt
        ub = uniq // s.N
        ut = uniq % s.N
        sums = sums / (s.cnt[ut] + 5).pow(b)
        if len(qt):
            sums[torch.isin(uniq, qb * s.N + qt)] = 0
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

    @torch.no_grad()
    def qfeat(s, seeds):
        B = len(seeds)
        S, LP, FP, qb, qt = s.sims2(seeds, [None] * B, 0.0, 0.0, 0.0)
        ns = torch.tensor([max(len(x), 1) for x in seeds], device=dev, dtype=torch.float32)[:, None]
        top = torch.topk(S, 50, dim=1).values / ns
        f = torch.stack([top[:, 0], top[:, :5].mean(1), top[:, :20].mean(1), top[:, 49], (S >= 0.8 * ns).sum(1).float(), (S >= 0.5 * ns).sum(1).float(), (S > 0).sum(1).float().log1p()], 1)
        return f.cpu().numpy()


def run(m, seeds, titles, bs=50, **kw):
    I = []
    Sc = []
    for i in range(0, len(seeds), bs):
        ix, sc = m.recommend(seeds[i:i + bs], titles[i:i + bs], **kw)
        I.append(ix)
        Sc.append(sc)
    return np.concatenate(I), np.concatenate(Sc)


BASE = dict(K=1000, a=.41, c=.49, g=1.43, b=.085, tw=.91, ta=.58)
CFG = json.load(open(os.path.expanduser('~/dz/code/knn3_cfg.json'))) if os.path.exists(os.path.expanduser('~/dz/code/knn3_cfg.json')) else {}
if __name__ == '__main__':
    d = load()
    h = d['h']
    m = KNN3(d['ptr'], d['idx'], d['titles'], d['N'], exclude=h['pl'])
    mode = sys.argv[1]
    if mode == 'tune':
        nv = int(sys.argv[2])
        seeds = lists(h['seed_ptr'], h['seed_idx'], range(nv))
        hid = lists(h['hid_ptr'], h['hid_idx'], range(nv))
        scen = h['scenario'][:nv]
        titles = [d['titles'][p] if HAS_TITLE[s] else None for p, s in zip(h['pl'][:nv], scen)]
        ix, _ = run(m, seeds, titles, topn=50, tau=1e9, beta=1.0, floor=1.0, **BASE)
        evaluate(ix, hid, scen, name='plain(no order)')
        rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 0)
        res = []
        for it in range(int(sys.argv[4]) if len(sys.argv) > 4 else 60):
            kw = dict(K=int(rng.choice([100, 300, 1000, 3000])), a=rng.uniform(0, 0.5), c=rng.uniform(0.2, 0.6), g=rng.uniform(1.0, 3.0), b=rng.uniform(0, 0.15),
                      tw=float(np.exp(rng.uniform(np.log(0.02), np.log(1)))), ta=rng.uniform(0, 0.6), tau=float(np.exp(rng.uniform(np.log(3), np.log(300)))),
                      beta=rng.uniform(0, 1), floor=rng.uniform(0, 1), inside=rng.uniform(0.3, 1.5), ov=float(rng.choice([0, 0, 1, 2, 4])), pw=float(rng.choice([1.0, 1.0, 0.9, 0.8])))
            ix, _ = run(m, seeds, titles, topn=50, **kw)
            sc, out, _, _ = evaluate(ix, hid, scen, verbose=False)
            res.append((kw, {k: v[2] for k, v in out.items()}))
            print(it, round(sc, 4), ' '.join(k[:14] + ':' + str(round(v[2], 3)) for k, v in out.items()), {k: round(v, 2) for k, v in kw.items()}, flush=True)
            json.dump(res, open(os.path.expanduser('~/dz/knn3_tune_%s.json' % (sys.argv[3] if len(sys.argv) > 3 else '0')), 'w'))
    elif mode == 'qf':
        for which in ['holdout', 'test']:
            seeds, titles = queries(d, which)
            f = np.concatenate([m.qfeat(seeds[i:i + 200]) for i in range(0, len(seeds), 200)])
            np.save(OUT + 'qf_' + which + '.npy', f)
            print(which, f.mean(0))
    else:
        names = sys.argv[2].split(',')
        M = int(sys.argv[3]) if len(sys.argv) > 3 else 500
        for which in ['holdout', 'test']:
            seeds, titles = queries(d, which)
            Q = len(seeds)
            for nm in names:
                t0 = time.time()
                IX, SCO = run(m, seeds, titles, topn=M, **CFG[nm])
                np.save(OUT + nm + '_' + which + '_ix.npy', IX)
                np.save(OUT + nm + '_' + which + '_sc.npy', SCO)
                if which == 'holdout':
                    hid = lists(h['hid_ptr'], h['hid_idx'], range(NVAL))
                    evaluate(IX[:NVAL, :50], hid, h['scenario'][:NVAL], name='%s %.0fs recall@%d %.4f |' % (nm, time.time() - t0, M, np.mean([np.isin(hid[i], IX[i]).mean() for i in range(NVAL)])))
