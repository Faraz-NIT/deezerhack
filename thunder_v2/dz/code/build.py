"""Fuse candidate sources -> fixed-size candidate lists + feature tensor for the stacked ranker.
usage: build.py <tag> <C> name=prefix[:M] ...   (prefix_{holdout,test}_{ix,sc}.npy)"""
import numpy as np, torch, time, sys, os, json, pyarrow.parquet as pq
from common import *
dev = 'cuda'
OUT = os.path.expanduser('~/dz/feat/')
os.makedirs(OUT, exist_ok=True)
NAN = float('nan')


def item_stats(d):
    f = OUT + 'item_stats.npz'
    if os.path.exists(f):
        return dict(np.load(f))
    ptr, idx, N = d['ptr'], d['idx'], d['N']
    P = len(ptr) - 1
    keep = np.ones(P, bool)
    keep[d['h']['pl']] = False
    ln = np.diff(ptr)
    rows = np.repeat(np.arange(P), ln)
    m = keep[rows]
    cols = idx[m]
    cnt = np.bincount(cols, minlength=N).astype(np.float32)
    pos = (np.arange(len(idx)) - np.repeat(ptr[:-1], ln)) / np.maximum(np.repeat(ln, ln) - 1, 1)
    mpos = np.bincount(cols, weights=pos[m], minlength=N) / np.maximum(cnt, 1)
    mpos[cnt == 0] = np.nan
    first = np.bincount(cols, weights=(pos[m] == 0), minlength=N) / np.maximum(cnt, 1)
    mlen = np.bincount(cols, weights=np.repeat(ln, ln)[m], minlength=N) / np.maximum(cnt, 1)
    art = np.load(O + 'track_artist.npy')
    alb = np.load(O + 'track_album.npy')
    acnt = np.bincount(art[art >= 0], weights=cnt[art >= 0], minlength=art.max() + 1)
    asz = np.bincount(alb[alb >= 0], minlength=alb.max() + 1)
    bcnt = np.bincount(alb[alb >= 0], weights=cnt[alb >= 0], minlength=alb.max() + 1)
    r = dict(cnt=cnt, mpos=mpos.astype(np.float32), first=first.astype(np.float32), mlen=mlen.astype(np.float32),
             art_cnt=np.where(art >= 0, acnt[art], 0).astype(np.float32),
             alb_size=np.where(alb >= 0, asz[alb], 0).astype(np.float32),
             alb_cnt=np.where(alb >= 0, bcnt[alb], 0).astype(np.float32))
    tc = {}
    for i, t in enumerate(d['titles']):
        if keep[i]:
            tc[t] = tc.get(t, 0) + 1
    json.dump(tc, open(OUT + 'title_cnt.json', 'w'))
    np.savez(f, **r)
    return r


def main():
    tag = sys.argv[1]
    C = int(sys.argv[2])
    srcs = []
    qfp = None
    for a in sys.argv[3:]:
        nm, p = a.split('=')
        if nm == 'qf':
            qfp = os.path.expanduser(p)
            continue
        M = None
        if ':' in p:
            p, M = p.split(':')
            M = int(M)
        srcs.append((nm, os.path.expanduser(p), M))
    d = load()
    h = d['h']
    N = d['N']
    st = item_stats(d)
    tc = json.load(open(OUT + 'title_cnt.json'))

    def T(a, dt=None):
        return torch.tensor(a, device=dev, dtype=dt)
    cnt = T(st['cnt'])
    lcnt = torch.log1p(cnt)
    mpos = T(st['mpos'])
    first = T(st['first'])
    mlen = T(st['mlen'])
    lart = torch.log1p(T(st['art_cnt']))
    albs = T(st['alb_size'])
    lalb = torch.log1p(T(st['alb_cnt']))
    art = T(np.load(O + 'track_artist.npy'), torch.int64)
    alb = T(np.load(O + 'track_album.npy'), torch.int64)
    pr = T(np.load(O + 'track_poprank.npy').astype(np.float32))
    pr[pr == 0] = NAN
    pr = torch.log1p(pr)
    E = T(np.load(O + 'collab_i8.npy'))
    ES = T(np.load(O + 'collab_scale.npy'))
    fn = []
    for nm, _, _ in srcs:
        fn += [nm + '_sc', nm + '_nsc', nm + '_rank']
    fn += ['rrf', 'nsrc', 'lcnt', 'lpoprank', 'mpos', 'firstfrac', 'mlen', 'lartcnt', 'albsize', 'lalbcnt', 'scen', 'nseed',
           'hastitle', 'ltitlecnt', 'seed_lcnt_mean', 'seed_nart_frac', 'seed_nalb_frac',
           'art_n', 'art_frac', 'art_last', 'art_rec', 'alb_n', 'alb_frac', 'alb_last', 'alb_rec', 'alb_cov',
           'cos_mean', 'cos_max', 'cos_last', 'cos_cent', 'cos_top3', 'emb_norm', 'seed_emb_frac', 'lcnt_minus_seed']
    nqf = np.load(qfp + '_test.npy', mmap_mode='r').shape[1] if qfp else 0
    fn += ['qf%d' % j for j in range(nqf)]
    F = len(fn)
    json.dump(fn, open(OUT + tag + '_features.json', 'w'))
    nS = len(srcs)
    for which in ['holdout', 'test']:
        if which == 'holdout':
            seeds = lists(h['seed_ptr'], h['seed_idx'])
            titles = [d['titles'][p] if HAS_TITLE[s] else None for p, s in zip(h['pl'], h['scenario'])]
            scen = h['scenario']
            hid = lists(h['hid_ptr'], h['hid_idx'])
        else:
            seeds = lists(np.load(O + 'test_indptr.npy'), np.load(O + 'test_indices.npy'))
            titles = pq.read_table(O + 'test_meta.parquet')['title'].to_pylist()
            sm = {(0, True): 0, (1, True): 1, (5, False): 2, (10, False): 3, (10, True): 4, (25, True): 5}
            scen = np.array([sm[(len(s), t is not None)] for s, t in zip(seeds, titles)])
            hid = None
        Q = len(seeds)
        QF = np.load(qfp + '_' + which + '.npy') if qfp else None
        S = [(np.load(p + '_' + which + '_ix.npy', mmap_mode='r'), np.load(p + '_' + which + '_sc.npy', mmap_mode='r'), M) for _, p, M in srcs]
        X = np.lib.format.open_memmap(OUT + tag + '_' + which + '_X.npy', 'w+', np.float16, (Q, C, F))
        CA = np.full((Q, C), -1, np.int32)
        Y = np.zeros((Q, C), bool)
        t0 = time.time()
        bs = 1000
        for b0 in range(0, Q, bs):
            b1 = min(Q, b0 + bs)
            B = b1 - b0
            ks, ws, scs, rks, bbs, nsc, sizes = [], [], [], [], [], [], []
            for ix, sc, M in S:
                ix = T(np.asarray(ix[b0:b1, :M]), torch.int64)
                sc = T(np.asarray(sc[b0:b1, :M]), torch.float32)
                v = ix >= 0
                rk = torch.arange(ix.shape[1], device=dev).expand_as(ix)
                bb = torch.arange(B, device=dev)[:, None].expand_as(ix)
                mx = sc.max(1, keepdim=True).values.clamp_min(1e-12)
                ks.append((bb * N + ix)[v])
                ws.append(1 / (60.0 + rk[v]))
                scs.append(sc[v])
                rks.append(rk[v].float())
                bbs.append(bb[v])
                nsc.append((sc / mx)[v])
                sizes.append(int(v.sum()))
            uniq, inv = torch.unique(torch.cat(ks), return_inverse=True)
            U = len(uniq)
            fused = torch.zeros(U, device=dev).index_add_(0, inv, torch.cat(ws))
            ns = torch.zeros(U, device=dev).index_add_(0, inv, torch.ones(len(inv), device=dev))
            ub = uniq // N
            ut = uniq % N
            counts = torch.bincount(ub, minlength=B)
            start = torch.cumsum(counts, 0) - counts
            pos = torch.arange(U, device=dev) - start[ub]
            mu = max(int(counts.max()), C)
            pad = torch.full((B, mu), -1.0, device=dev)
            pad[ub, pos] = fused
            top, sel = pad.topk(C, dim=1)
            ok = top > 0
            uidx = (start[:, None] + sel)[ok]
            slot = torch.full((U,), -1, device=dev, dtype=torch.int64)
            slot[uidx] = torch.arange(C, device=dev).expand(B, C)[ok]
            cand = torch.full((B, C), -1, device=dev, dtype=torch.int64)
            cand[ok] = ut[uidx]
            x = torch.full((B, C, F), NAN, device=dev)
            o = 0
            for m in range(nS):
                iv = inv[o:o + sizes[m]]
                o += sizes[m]
                s = slot[iv]
                k = s >= 0
                bb = bbs[m][k]
                s = s[k]
                x[bb, s, 3 * m] = scs[m][k]
                x[bb, s, 3 * m + 1] = nsc[m][k]
                x[bb, s, 3 * m + 2] = rks[m][k]
            f = 3 * nS
            cc = cand.clamp_min(0)
            col = {n: f + i for i, n in enumerate(fn[f:])}
            tmp = torch.full((B, C), NAN, device=dev)
            tmp[ok] = fused[uidx]
            x[:, :, col['rrf']] = tmp
            tmp = torch.full((B, C), NAN, device=dev)
            tmp[ok] = ns[uidx]
            x[:, :, col['nsrc']] = tmp
            x[:, :, col['lcnt']] = lcnt[cc]
            x[:, :, col['lpoprank']] = pr[cc]
            x[:, :, col['mpos']] = mpos[cc]
            x[:, :, col['firstfrac']] = first[cc]
            x[:, :, col['mlen']] = mlen[cc]
            x[:, :, col['lartcnt']] = lart[cc]
            x[:, :, col['albsize']] = albs[cc]
            x[:, :, col['lalbcnt']] = lalb[cc]
            sl = [len(s) for s in seeds[b0:b1]]
            Sm = max(max(sl), 1)
            sdn = np.full((B, Sm), -1, np.int64)
            for i, s in enumerate(seeds[b0:b1]):
                if len(s):
                    sdn[i, :len(s)] = s
            sd = T(sdn)
            sv = sd >= 0
            nsd = sv.sum(1).float()
            sdc = sd.clamp_min(0)
            x[:, :, col['scen']] = T(scen[b0:b1].astype(np.float32))[:, None]
            x[:, :, col['nseed']] = nsd[:, None]
            x[:, :, col['hastitle']] = T(np.array([t is not None for t in titles[b0:b1]], np.float32))[:, None]
            x[:, :, col['ltitlecnt']] = T(np.log1p(np.array([tc.get(t, 0) if t else 0 for t in titles[b0:b1]], np.float32)))[:, None]
            slc = (lcnt[sdc] * sv).sum(1) / nsd.clamp_min(1)
            x[:, :, col['seed_lcnt_mean']] = slc[:, None]
            x[:, :, col['lcnt_minus_seed']] = lcnt[cc] - slc[:, None]
            ar = torch.arange(Sm, device=dev)[None, :]
            rpos = (nsd[:, None] - 1 - ar).clamp_min(0)
            rec = (0.8 ** rpos) * sv
            last = (ar == (nsd[:, None] - 1).long()) & sv
            for j, (tab, pre) in enumerate([(art, 'art'), (alb, 'alb')]):
                ca = tab[cc]
                ca = torch.where(ca < 0, torch.full_like(ca, -3), ca)
                sa = torch.where(sv, tab[sdc], torch.full_like(sdc, -2))
                # distinct seed artists/albums fraction
                ss = sa.sort(1).values
                nun = ((ss[:, 1:] != ss[:, :-1]) & (ss[:, 1:] >= 0)).sum(1).float() + (ss[:, 0] >= 0).float()
                x[:, :, col['seed_nart_frac' if pre == 'art' else 'seed_nalb_frac']] = (nun / nsd.clamp_min(1))[:, None]
                eq = (ca[:, :, None] == sa[:, None, :])
                n = eq.sum(-1).float()
                x[:, :, col[pre + '_n']] = n
                x[:, :, col[pre + '_frac']] = n / nsd.clamp_min(1)[:, None]
                x[:, :, col[pre + '_last']] = (eq & last[:, None, :]).any(-1).float()
                x[:, :, col[pre + '_rec']] = (eq * rec[:, None, :]).sum(-1)
                if pre == 'alb':
                    x[:, :, col['alb_cov']] = n / albs[cc].clamp_min(1)
            ce = E[cc].float() * ES[cc][:, :, None]
            cn = ce.norm(dim=-1, keepdim=True)
            hc = (cn.squeeze(-1) > 0)
            ce = ce / cn.clamp_min(1e-9)
            se = E[sdc].float() * ES[sdc][:, :, None]
            sn = se.norm(dim=-1, keepdim=True)
            hs = (sn.squeeze(-1) > 0) & sv
            se = se / sn.clamp_min(1e-9) * hs[:, :, None]
            sim = torch.bmm(ce, se.transpose(1, 2))
            nh = hs.sum(1).float()
            simm = sim.masked_fill(~hs[:, None, :], -2.0)
            cm = sim.sum(-1) / nh.clamp_min(1)[:, None]
            cx = simm.max(-1).values
            cl = (sim * last[:, None, :]).sum(-1)
            cent = se.sum(1)
            cent = cent / cent.norm(dim=-1, keepdim=True).clamp_min(1e-9)
            cc2 = (ce * cent[:, None, :]).sum(-1)
            k3 = min(3, Sm)
            t3 = simm.topk(k3, dim=-1).values.clamp_min(-1).mean(-1)
            bad = (~hc) | (nh == 0)[:, None]
            for nme, v in [('cos_mean', cm), ('cos_max', cx), ('cos_last', cl), ('cos_cent', cc2), ('cos_top3', t3)]:
                x[:, :, col[nme]] = v.masked_fill(bad, NAN)
            x[:, :, col['emb_norm']] = cn.squeeze(-1).masked_fill(~hc, NAN)
            x[:, :, col['seed_emb_frac']] = (nh / nsd.clamp_min(1))[:, None]
            if nqf:
                x[:, :, col['qf0']:col['qf0'] + nqf] = T(np.asarray(QF[b0:b1]).astype(np.float32))[:, None, :]
            x[~ok] = NAN
            X[b0:b1] = x.half().cpu().numpy()
            CA[b0:b1] = cand.cpu().numpy()
            if hid is not None:
                hk = np.sort(np.concatenate([(i * N + hid[b0 + i].astype(np.int64)) for i in range(B)]))
                ck = (np.arange(B)[:, None] * N + CA[b0:b1].astype(np.int64))
                p = np.searchsorted(hk, ck).clip(0, len(hk) - 1)
                Y[b0:b1] = (hk[p] == ck) & (CA[b0:b1] >= 0)
        X.flush()
        np.save(OUT + tag + '_' + which + '_cand.npy', CA)
        if hid is not None:
            np.save(OUT + tag + '_' + which + '_y.npy', Y)
            nh = np.array([len(x) for x in hid])
            print(which, 'time', time.time() - t0, 'cand recall', (Y.sum(1) / nh)[:NVAL].mean(), 'valid cands', (CA >= 0).mean(), flush=True)
            evaluate(CA[:NVAL, :50], hid[:NVAL], scen[:NVAL], name='rrf top50')
        else:
            print(which, 'done', time.time() - t0, flush=True)


main()
