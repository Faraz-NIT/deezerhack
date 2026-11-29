"""Dense 'neural playlist-neighbour' retriever: neighbours = training playlists closest to the query in the two-tower space.
modes: tune <n> [nn_dir]   |   src <name> <json-params> [nn_dir]"""
import numpy as np, torch, time, sys, os, json
from common import *
from knn import KNN, dev
from knn_src import queries
from knn3 import expand2
OUT = os.path.expanduser('~/dz/src/')


class Dense(KNN):
    def set_emb(s, nd, variant, cos, excl):
        P = torch.tensor(np.load(nd + 'p_train_' + variant + '.npy'), device=dev).float()
        if cos:
            P = P / P.norm(dim=1, keepdim=True).clamp_min(1e-9)
        s.PE = P.half()
        s.cos = cos
        s.mask = torch.zeros(s.P, dtype=torch.bool, device=dev)
        s.mask[torch.tensor(excl, device=dev)] = True

    @torch.no_grad()
    def recommend(s, q, seeds, K=500, g=8.0, b=0.08, c=0.0, topn=500, mix=None, a=.41, nb=10, lam=1.0):
        """mix: None = pure dense; otherwise dict(tw, ta, titles) -> multiply sparse-overlap sims into the weights"""
        B = len(seeds)
        q = torch.tensor(q, device=dev).float()
        if s.cos:
            q = q / q.norm(dim=1, keepdim=True).clamp_min(1e-9)
        S = (q.half() @ s.PE.T).float()
        S[:, s.mask] = -1e4
        if mix is not None:
            Sp = s.sims(seeds, mix['titles'], a, mix['tw'], mix['ta']) / (s.len + nb).pow(0.49)
            Sp = Sp / Sp.max(1, keepdim=True).values.clamp_min(1e-9)
            S = torch.where(S > -1e3, (S.clamp_min(0) + 1e-6).pow(g) * (lam + Sp).pow(mix['gp']), S)
            g_eff = 1.0
        else:
            g_eff = g
        w, p = torch.topk(S, K, dim=1)
        del S
        if mix is None:
            w = (w / w[:, :1].clamp_min(1e-9)).clamp_min(0).pow(g_eff)
        w = w / (s.len[p] + nb).pow(c)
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
        nl = [len(x) for x in seeds]
        if sum(nl):
            qb = torch.tensor(np.repeat(np.arange(B), nl), device=dev)
            qt = torch.tensor(np.concatenate(seeds).astype(np.int64), device=dev)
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


def run(m, Q, seeds, titles=None, bs=50, **kw):
    I, Sc = [], []
    mix = kw.pop('mix', None)
    for i in range(0, len(seeds), bs):
        mx = dict(mix, titles=titles[i:i + bs]) if mix else None
        ix, sc = m.recommend(Q[i:i + bs], seeds[i:i + bs], mix=mx, **kw)
        I.append(ix)
        Sc.append(sc)
    return np.concatenate(I), np.concatenate(Sc)


if __name__ == '__main__':
    mode = sys.argv[1]
    d = load()
    h = d['h']
    m = Dense(d['ptr'], d['idx'], d['titles'], d['N'], exclude=h['pl'])
    if mode == 'tune':
        nv = int(sys.argv[2])
        nd = os.path.expanduser(sys.argv[3] if len(sys.argv) > 3 else '~/dz/nn/out') + '/'
        Q = np.load(nd + 'q_holdout.npy')[:nv]
        seeds, titles = queries(d, 'holdout')
        seeds, titles = seeds[:nv], titles[:nv]
        hid = lists(h['hid_ptr'], h['hid_idx'], range(nv))
        scen = h['scenario'][:nv]
        for variant, cos in [('full', True), ('pref10', True), ('full', False)]:
            m.set_emb(nd, variant, cos, h['pl'])
            for kw in [dict(K=500, g=8.0), dict(K=200, g=8.0), dict(K=500, g=20.0), dict(K=2000, g=20.0), dict(K=500, g=40.0), dict(K=1000, g=20.0, c=0.3), dict(K=1000, g=20.0, b=0.0)]:
                ix, _ = run(m, Q, seeds, topn=50, **kw)
                evaluate(ix, hid, scen, name='%s cos=%s %s |' % (variant, cos, kw))
        m.set_emb(nd, 'full', True, h['pl'])
        for kw in [dict(K=1000, g=4.0, mix=dict(tw=.91, ta=.58, gp=1.43)), dict(K=1000, g=10.0, mix=dict(tw=.91, ta=.58, gp=1.43)), dict(K=1000, g=10.0, lam=0.2, mix=dict(tw=.91, ta=.58, gp=1.43)), dict(K=1000, g=20.0, lam=0.2, mix=dict(tw=.91, ta=.58, gp=1.0))]:
            ix, _ = run(m, Q, seeds, titles, topn=50, **kw)
            evaluate(ix, hid, scen, name='HYBRID full %s |' % kw)
    else:
        nm = sys.argv[2]
        cfg = json.loads(sys.argv[3])
        nd = os.path.expanduser(sys.argv[4] if len(sys.argv) > 4 else '~/dz/nn/out') + '/'
        m.set_emb(nd, cfg.pop('variant'), cfg.pop('cos'), h['pl'])
        for which in ['holdout', 'test']:
            seeds, titles = queries(d, which)
            Q = np.load(nd + 'q_' + which + '.npy')
            IX, SCO = run(m, Q, seeds, titles, topn=500, **dict(cfg))
            np.save(OUT + nm + '_' + which + '_ix.npy', IX)
            np.save(OUT + nm + '_' + which + '_sc.npy', SCO)
            if which == 'holdout':
                hid = lists(h['hid_ptr'], h['hid_idx'], range(NVAL))
                evaluate(IX[:NVAL, :50], hid, h['scenario'][:NVAL], name=nm + ' recall@500 %.4f |' % np.mean([np.isin(hid[i], IX[i]).mean() for i in range(NVAL)]))
        print('done')
