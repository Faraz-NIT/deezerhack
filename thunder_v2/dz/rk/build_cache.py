"""Build float16 feature caches (base + extra blocks + cheap derived within-query features) for the ranker.
usage: build_cache.py <tag> <extra1,extra2> <split> [a b K1 frac]
  split = train* -> down-sampled rows of holdout queries [a,b): first K1 slots (top rrf) + Bernoulli(frac) of the rest (label-independent)
  split = tune | val | test | <name> (full 600 slots) for holdout rows [a,b) (or the whole test set)
Generic over the feature list / tag. Derived features are computed over ALL 600 candidates before down-sampling."""
import numpy as np, torch, os, sys, json, time

FEAT = os.path.expanduser('~/dz/feat/')
CACHE = os.path.expanduser('~/dz/rk/cache/')
os.makedirs(CACHE, exist_ok=True)
dev = 'cuda'
NINF = float('-inf')
ZEXTRA = ['co_cos_mean', 'co_pcs_mean', 'co_psc_mean', 'co_cos_max', 'co_cos_last', 'co_cos_posw', 'co_lsum', 'cos_mean',
          'cos_cent', 'cos_max', 'lcnt', 'rrf', 'nn_dot']
REXTRA = ['co_cos_mean', 'co_pcs_mean', 'co_cos_max', 'co_lsum', 'cos_mean', 'cos_cent', 'lcnt']
GEXTRA = ['co_cos_mean', 'cos_mean', 'nn_dot', 'lcnt', 'co_pcs_mean']


def key_of(tag, extras):
    return tag + ''.join('+' + e for e in extras)


def feat_names(tag, extras):
    fn = json.load(open(FEAT + tag + '_features.json'))
    for e in extras:
        fn = fn + json.load(open(FEAT + tag + '_' + e + '_features.json'))
    return fn


def sources(fn):
    return [n[:-3] for n in fn if n.endswith('_sc') and n[:-3] + '_rank' in fn and n[:-3] + '_nsc' in fn]


def derived_names(fn):
    src = sources(fn)
    zl = [s + '_sc' for s in src] + [n for n in ZEXTRA if n in fn]
    if 'nn_dot_z' in fn and 'nn_dot' in zl:
        zl.remove('nn_dot')
    rl = [n for n in REXTRA if n in fn]
    gl = [n for n in GEXTRA if n in fn]
    dn = ['z_' + n for n in zl] + ['r_' + n for n in rl] + ['g_' + n for n in gl]
    dn += ['n_top10', 'n_top50', 'n_top200', 'min_rank', 'rank2', 'mean_nsc0', 'max_nsc', 'rrf10', 'rrf100', 'zmean0', 'zmax',
           'slot', 'rrf_n', 'nvalid']
    return zl, rl, gl, dn


def derive(x, fn):
    """x: [B,C,F] float32 cuda (NaN = missing). returns [B,C,D] float32"""
    B, C, F = x.shape
    col = {n: i for i, n in enumerate(fn)}
    src = sources(fn)
    zl, rl, gl, dn = derived_names(fn)
    out = []
    zsrc = []
    for n in zl:
        v = x[:, :, col[n]]
        ok = ~torch.isnan(v)
        cnt = ok.sum(1, keepdim=True).clamp_min(1)
        m = torch.where(ok, v, torch.zeros_like(v)).sum(1, keepdim=True) / cnt
        sd = (torch.where(ok, (v - m) ** 2, torch.zeros_like(v)).sum(1, keepdim=True) / cnt).sqrt()
        z = ((v - m) / (sd + 1e-6)).clamp(-30, 30)
        out.append(z)
        if n.endswith('_sc') and n[:-3] in src:
            zsrc.append(z)
    for n in rl:
        v = x[:, :, col[n]]
        ok = ~torch.isnan(v)
        o = torch.where(ok, v, torch.full_like(v, NINF)).argsort(1, descending=True)
        r = torch.empty_like(v)
        r.scatter_(1, o, torch.arange(C, device=x.device, dtype=v.dtype).expand(B, C))
        out.append(torch.where(ok, r, torch.full_like(v, float('nan'))))
    for n in gl:
        v = x[:, :, col[n]]
        ok = ~torch.isnan(v)
        mx = torch.where(ok, v, torch.full_like(v, NINF)).max(1, keepdim=True).values
        out.append(v - mx)
    R = torch.stack([x[:, :, col[s + '_rank']] for s in src], -1)
    NS = torch.stack([x[:, :, col[s + '_nsc']] for s in src], -1)
    Rf = torch.nan_to_num(R, nan=1e4)
    out.append((R <= 10).sum(-1).float())
    out.append((R <= 50).sum(-1).float())
    out.append((R <= 200).sum(-1).float())
    two = Rf.topk(2, dim=-1, largest=False).values
    out.append(two[..., 0])
    out.append(two[..., 1])
    ns0 = torch.nan_to_num(NS, nan=0.0)
    out.append(ns0.mean(-1))
    out.append(ns0.max(-1).values)
    out.append(torch.where(torch.isnan(R), torch.zeros_like(R), 1 / (10 + R)).sum(-1))
    out.append(torch.where(torch.isnan(R), torch.zeros_like(R), 1 / (100 + R)).sum(-1))
    Z = torch.stack(zsrc, -1)
    out.append(torch.nan_to_num(Z, nan=-1.0).mean(-1))
    out.append(torch.nan_to_num(Z, nan=-30.0).max(-1).values)
    out.append(torch.arange(C, device=x.device, dtype=x.dtype).expand(B, C).clone())
    rr = x[:, :, col['rrf']]
    out.append(rr / rr[:, :1].clamp_min(1e-9))
    out.append((~torch.isnan(rr)).sum(1, keepdim=True).float().expand(B, C).clone())
    d = torch.stack(out, -1)
    assert d.shape[2] == len(dn)
    return d


def main():
    tag = sys.argv[1]
    extras = [e for e in sys.argv[2].split(',') if e]
    split = sys.argv[3]
    key = key_of(tag, extras)
    fn = feat_names(tag, extras)
    dn = derived_names(fn)[3]
    allfn = fn + dn
    which = 'test' if split == 'test' else 'holdout'
    X = np.load(FEAT + tag + '_' + which + '_X.npy', mmap_mode='r')
    XE = [np.load(FEAT + tag + '_' + which + '_' + e + '.npy', mmap_mode='r') for e in extras]
    CA = np.load(FEAT + tag + '_' + which + '_cand.npy', mmap_mode='r')
    Y = np.load(FEAT + tag + '_holdout_y.npy', mmap_mode='r') if which == 'holdout' else None
    Q, C, F0 = X.shape
    a = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    b = int(sys.argv[5]) if len(sys.argv) > 5 else Q
    K1 = int(sys.argv[6]) if len(sys.argv) > 6 else C
    frac = float(sys.argv[7]) if len(sys.argv) > 7 else 1.0
    F = len(allfn)
    json.dump(allfn, open(CACHE + key + '_features.json', 'w'))
    t0 = time.time()
    g = torch.Generator(device=dev)
    g.manual_seed(1234 + a)
    down = split.startswith('train')
    pre = CACHE + key + '_' + split
    if down:
        fo = open(pre + '_X.bin', 'wb')
        qs, ss, ys, us = [], [], [], []
        n = 0
    else:
        out = np.lib.format.open_memmap(pre + '_X.npy', mode='w+', dtype=np.float16, shape=(b - a, C, F))
    step = 1000
    for c0 in range(a, b, step):
        c1 = min(b, c0 + step)
        x = torch.from_numpy(np.asarray(X[c0:c1])).to(dev).float()
        xs = [x] + [torch.from_numpy(np.asarray(e[c0:c1])).to(dev).float() for e in XE]
        x = torch.cat(xs, -1)
        d = derive(x, fn)
        x = torch.cat([x, d], -1)
        valid = torch.from_numpy(np.asarray(CA[c0:c1]) >= 0).to(dev)
        x[~valid] = float('nan')
        if down:
            y = torch.from_numpy(np.asarray(Y[c0:c1])).to(dev)
            u = torch.rand((c1 - c0, C), device=dev, generator=g)
            slot = torch.arange(C, device=dev).expand(c1 - c0, C)
            keep = valid & ((slot < K1) | (u < frac))      # label-independent sampling (forcing positives biases the ranker)
            bi, si = keep.nonzero(as_tuple=True)
            xk = x[bi, si].half().cpu().numpy()
            fo.write(xk.tobytes())
            qs.append((bi + c0).int().cpu().numpy())
            ss.append(si.short().cpu().numpy())
            ys.append(y[bi, si].cpu().numpy())
            us.append(u[bi, si].half().cpu().numpy())
            n += len(xk)
        else:
            out[c0 - a:c1 - a] = x.half().cpu().numpy()
        if (c0 - a) % 10000 == 0:
            print(split, c0, time.time() - t0, flush=True)
    if down:
        fo.close()
        np.save(pre + '_q.npy', np.concatenate(qs))
        np.save(pre + '_slot.npy', np.concatenate(ss))
        np.save(pre + '_y.npy', np.concatenate(ys))
        np.save(pre + '_u.npy', np.concatenate(us))
        json.dump({'n': n, 'F': F, 'a': a, 'b': b, 'K1': K1, 'frac': frac}, open(pre + '_meta.json', 'w'))
        print('rows', n, 'per query', n / (b - a))
    else:
        out.flush()
        json.dump({'a': a, 'b': b}, open(pre + '_meta.json', 'w'))
    print('done', split, time.time() - t0, 'F', F, flush=True)


if __name__ == '__main__':
    main()
