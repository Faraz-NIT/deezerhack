"""WRMF / implicit ALS on GPU (own implementation, batched normal equations).
usage: python wrmf_train.py <name> <factors> <min item count> <alpha> <reg> <iters> [--nv N]
Trains on the 890k non-holdout playlists; items = tracks with >= min count. Saves ~/dz/seq/<name>_{Y,vocab}.npy + params_<name>.json"""
import sys
from seqlib import *
name = sys.argv[1]; F = int(sys.argv[2]); minc = int(sys.argv[3]); alpha = float(sys.argv[4]); reg = float(sys.argv[5]); iters = int(sys.argv[6])
nv = int(sys.argv[sys.argv.index('--nv') + 1]) if '--nv' in sys.argv else 3000
SD = os.path.expanduser('~/dz/seq/'); ENT = 3_000_000 * 128 // F; MAXS = 16000 * 128 * 128 // (F * F)
d = load(); h = d['h']; N = d['N']; ptr, idx = d['ptr'], d['idx']; P = len(ptr) - 1; t0 = time.time()
keep = np.ones(P, bool); keep[h['pl']] = False
ln = np.diff(ptr); rows = np.repeat(np.arange(P, dtype=np.int32), ln); mk = keep[rows]; rows = rows[mk]; cols = idx[mk]
cnt = np.bincount(cols, minlength=N); vocab = np.flatnonzero(cnt >= minc).astype(np.int32); V = len(vocab)
inv = np.full(N, -1, np.int64); inv[vocab] = np.arange(V)
c2 = inv[cols]; m2 = c2 >= 0; r = rows[m2]; c = c2[m2].astype(np.int32); del rows, cols, c2, m2
ur, r = np.unique(r, return_inverse=True); U = len(ur); r = r.astype(np.int32)
print(name, 'items', V, 'users', U, 'nnz', len(c), flush=True)


def csr(rw, cl, n):
    o = np.argsort(rw, kind='stable'); k = np.bincount(rw, minlength=n); p = np.zeros(n + 1, np.int64); p[1:] = np.cumsum(k)
    return torch.tensor(p, device=dev), torch.tensor(cl[o], device=dev), torch.tensor(np.argsort(-k, kind='stable'), device=dev)


uptr, uidx, uord = csr(r, c, U); iptr, iidx, iord = csr(c, r, V); del r, c


@torch.no_grad()
def half_step(ptr_, idx_, order, Fo, n):
    f = Fo.shape[1]; out = torch.zeros(n, f, device=dev); base = Fo.T @ Fo + reg * torch.eye(f, device=dev)
    lens = ptr_[1:] - ptr_[:-1]; i = 0; nidx = len(idx_)
    while i < n:
        Lmax = int(lens[order[i]])
        if Lmax == 0: break
        nb = max(1, min(MAXS, ENT // Lmax, n - i)); rr = order[i:i + nb]; l = lens[rr]
        ar_ = torch.arange(Lmax, device=dev)[None, :]
        it = idx_[(ptr_[rr][:, None] + ar_).clamp(max=nidx - 1)].long()
        Fm = Fo[it] * (ar_ < l[:, None])[:, :, None]
        A = torch.baddbmm(base.expand(nb, f, f), Fm.transpose(1, 2), Fm, alpha=alpha)
        rhs = (1 + alpha) * Fm.sum(1)
        out[rr] = torch.cholesky_solve(rhs[:, :, None], torch.linalg.cholesky(A)).squeeze(-1)
        del Fm, A, rhs, it; i += nb; torch.cuda.empty_cache()   # varying batch shapes otherwise bloat the allocator cache
    return out


seeds, scen, hid = load_queries(d, 'holdout', nv); ns = np.array([len(x) for x in seeds]); cntt = torch.tensor(cnt, device=dev, dtype=torch.float32)


def evalW(Y, **par):
    E = WRMF(None, N, vocab=vocab, Y=Y, cnt=cntt); IX = np.full((nv, 50), -1, np.int32); q = np.flatnonzero(ns > 0)
    for i in range(0, len(q), 200):
        qq = q[i:i + 200]; qb, qt, qpos, qk = flat_queries([seeds[j] for j in qq])
        S = E.vscore(qb, qt, qpos, qk, len(qq), **par)
        if S is None: continue
        v = E.inv[qt]; m = v >= 0; S[qb[m], v[m]] = -1
        sc, ix = torch.topk(S, 50, dim=1); ix = E.vocab[ix].int(); ix[sc <= 0] = -1; IX[qq] = ix.cpu().numpy()
    sc, out, _, _ = evaluate(IX, hid, scen, verbose=False)
    return sc, ' '.join(f'{k}:{v[2]:.4f}' for k, v in out.items() if k not in ('overall', 'title_only'))


g = torch.Generator(device=dev); g.manual_seed(0)
Y = torch.randn(V, F, device=dev, generator=g) * 0.01
for it in range(iters):
    t = time.time()
    X = half_step(uptr, uidx, uord, Y, U)
    Y = half_step(iptr, iidx, iord, X, V)
    msg = f'iter {it} {time.time()-t:.0f}s |Y| {float(Y.norm(dim=1).mean()):.3f} peak {torch.cuda.max_memory_allocated()/2**30:.1f}GB'
    if True:
        sc, s_ = evalW(Y, alpha=alpha, reg=reg); msg += f' | val{nv} overall {sc:.4f} | {s_}'
    msg += f' reserved {torch.cuda.memory_reserved()/2**30:.1f}GB'
    print(msg, flush=True); del X
SAVE = '--save' in sys.argv
if SAVE: np.save(SD + f'{name}_Y.npy', Y.cpu().numpy()); np.save(SD + f'{name}_vocab.npy', vocab)
for tag, par in [('b=.1', dict(b=0.1)), ('b=.2', dict(b=0.2)), ('a/2', dict(alpha=alpha / 2)), ('a*2', dict(alpha=alpha * 2)), ('lam=.5', dict(lam=0.5))]:
    sc, s_ = evalW(Y, **{**dict(alpha=alpha, reg=reg), **par}); print('fold-in variant', tag, f'overall {sc:.4f} | {s_}', flush=True)
pj = {g_: dict(alpha=alpha, reg=reg, lam=0.0, b=0.0, sh=20.0) for g_ in ['first1', 'first5', 'first10', 'rand25']}
pj.update(kind='wrmf', file=name, factors=F, min_count=minc, train_alpha=alpha, train_reg=reg, iters=iters, V=V)
if SAVE: json.dump(pj, open(SD + f'params_{name}.json', 'w'), indent=1)
print('done', name, 'saved' if SAVE else 'not saved', time.time() - t0)
