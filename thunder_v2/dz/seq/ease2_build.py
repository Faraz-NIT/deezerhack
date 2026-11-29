"""EASE at larger vocabulary: in-place blocked Cholesky + blocked inverse on GPU (peak ~ V^2*4 bytes + 3 GB).
usage: python ease2_build.py <name> <V> <p list> <lamrel list> [--save] [--nv N]
 p: playlist-length normalisation (rows of X scaled by len^-p);  lambda = lamrel * mean(diag(G)).
Evaluates every (p, lamrel) on validation queries; --save keeps the best as ~/dz/seq/<name>_{B,vocab}.npy + params_<name>.json"""
import sys
from seqlib import *
name = sys.argv[1]; V = int(sys.argv[2]); ps = [float(x) for x in sys.argv[3].split(',')]; lrs = [float(x) for x in sys.argv[4].split(',')]
nv = int(sys.argv[sys.argv.index('--nv') + 1]) if '--nv' in sys.argv else 6000
SD = os.path.expanduser('~/dz/seq/')
d = load(); h = d['h']; N = d['N']; ptr, idx = d['ptr'], d['idx']; P = len(ptr) - 1; t0 = time.time()
keep = np.ones(P, bool); keep[h['pl']] = False
ln = np.diff(ptr); rows = np.repeat(np.arange(P, dtype=np.int32), ln); mk = keep[rows]; rows = rows[mk]; cols = idx[mk]
cnt = np.bincount(cols, minlength=N); vocab = np.argsort(-cnt, kind='stable')[:V].astype(np.int32)
inv = np.full(N, -1, np.int64); inv[vocab] = np.arange(V)
c2 = inv[cols]; m2 = c2 >= 0; r = rows[m2]; c = c2[m2]; del rows, cols, c2, m2
print(name, 'V', V, 'min cnt', cnt[vocab[-1]], 'nnz', len(c), flush=True)
rl = np.bincount(r, minlength=P); rp = np.zeros(P + 1, np.int64); rp[1:] = np.cumsum(rl)
ct = torch.tensor(c, device=dev); rpt = torch.tensor(rp, device=dev); lenf = torch.tensor(np.maximum(ln, 1), device=dev, dtype=torch.float32)
pairs = rl.astype(np.int64) ** 2; cum = np.cumsum(pairs); CH = 30_000_000
bnd = [0] + np.searchsorted(cum, np.arange(CH, cum[-1], CH)).tolist() + [P]
cntt = torch.tensor(cnt, device=dev, dtype=torch.float32)


def gram(p):
    G = torch.zeros(V, V, device=dev); flat = G.view(-1)
    for lo, hi in zip(bnd[:-1], bnd[1:]):
        if hi <= lo: continue
        e = torch.arange(int(rp[lo]), int(rp[hi]), device=dev)
        pr_ = torch.repeat_interleave(torch.arange(lo, hi, device=dev), rpt[lo + 1:hi + 1] - rpt[lo:hi])
        L = (rpt[pr_ + 1] - rpt[pr_])
        r2 = torch.repeat_interleave(torch.arange(len(e), device=dev), L)
        o2 = torch.arange(int(L.sum()), device=dev) - (torch.cumsum(L, 0) - L)[r2]
        w = lenf[pr_].pow(-2 * p)[r2] if p else torch.ones(len(r2), device=dev)
        flat.index_add_(0, ct[e[r2]] * V + ct[rpt[pr_[r2]] + o2], w)
        del e, pr_, L, r2, o2, w
    return G


def chol_inplace(A, bs=4096, rb=8192):
    n = A.shape[0]
    for k in range(0, n, bs):
        e = min(k + bs, n)
        Lkk = torch.linalg.cholesky(A[k:e, k:e]); A[k:e, k:e] = Lkk
        if e < n:
            L21 = torch.linalg.solve_triangular(Lkk.T, A[e:, k:e], upper=True, left=False); A[e:, k:e] = L21
            for r0 in range(e, n, rb):
                r1 = min(r0 + rb, n); A[r0:r1, e:r1] -= L21[r0 - e:r1 - e] @ L21[:r1 - e].T
            del L21
        del Lkk


def ease_from_chol(A, BS=3000):
    """A holds L in its lower triangle. Returns B (float16, CPU) with B[:, j] = -P[:, j] / P[j, j], zero diagonal."""
    Bh = torch.empty(V, V, dtype=torch.float16)
    for j0 in range(0, V, BS):
        k = min(BS, V - j0); ar_ = torch.arange(k, device=dev)
        E = torch.zeros(V, k, device=dev); E[j0 + ar_, ar_] = 1
        Y = torch.linalg.solve_triangular(A, E, upper=False); del E
        Pb = torch.linalg.solve_triangular(A.T, Y, upper=True); del Y
        dg = Pb[j0 + ar_, ar_].clone(); Pb.div_(-dg[None, :]); Pb[j0 + ar_, ar_] = 0
        Bh[:, j0:j0 + k] = Pb.half().cpu(); del Pb
    return Bh


seeds, scen, hid = load_queries(d, 'holdout', nv); ns = np.array([len(x) for x in seeds])
hid_v = [x[inv[x] >= 0] for x in hid]; okq = np.array([len(x) > 0 for x in hid_v]) & (ns > 0)
gk = ['first1', 'first5', 'first10', 'rand25']; gmask = {g: np.isin(scen, [s for s, k in GROUPS.items() if k == g]) for g in gk}


def evalE(E, **par):
    IX = np.full((nv, 50), -1, np.int32); q = np.flatnonzero(ns > 0)
    for i in range(0, len(q), 500):
        qq = q[i:i + 500]; qb, qt, qpos, qk = flat_queries([seeds[j] for j in qq])
        S = E.vscore(qb, qt, qpos, qk, len(qq), **par)
        if S is None: continue
        v = E.inv[qt]; m = v >= 0; S[qb[m], v[m]] = -1
        sc, ix = torch.topk(S, 50, dim=1); ix = E.vocab[ix].int(); ix[sc <= 0] = -1; IX[qq] = ix.cpu().numpy()
    sc, out, nd, rc = evaluate(IX, hid, scen, verbose=False)
    gs = {g: 2 * nd[k].mean() * rc[k].mean() / (nd[k].mean() + rc[k].mean() + 1e-12) for g, k in gmask.items()}
    qi = np.flatnonzero(okq); sv, _, _, _ = evaluate(IX[qi], [hid_v[i] for i in qi], scen[qi], verbose=False)  # in-vocab hidden only
    return sc, gs, sv


best = (-1,)
for p in ps:
    for lr in lrs:
        t = time.time(); torch.cuda.reset_peak_memory_stats()
        A = gram(p); md = float(A.diagonal().mean()); lam = lr * md; A.diagonal().add_(lam)
        chol_inplace(A); Bh = ease_from_chol(A); del A; torch.cuda.empty_cache()
        pk = torch.cuda.max_memory_allocated() / 2**30
        E = Ease(None, N, vocab=vocab, Bm=Bh.to(dev), cnt=cntt)
        for tag, par in [('plain', {}), ('sa=.25', dict(sa=0.25)), ('b=.2', dict(b=0.2))]:
            sc, gs, sv = evalE(E, **par)
            print(f'{name} V={V} p={p} lamrel={lr} (lam={lam:.3g}) {tag:7s} overall {sc:.4f} | ' + ' '.join(f'{g}:{v:.4f}' for g, v in gs.items()) +
                  f' | in-vocab-hidden overall {sv:.4f} | {time.time()-t:.0f}s peak {pk:.1f}GB', flush=True)
            if tag == 'plain' and sc > best[0]:
                best = (sc, p, lr, lam)
                if '--save' in sys.argv:
                    np.save(SD + f'{name}_B.npy', Bh.numpy()); np.save(SD + f'{name}_vocab.npy', vocab)
                    pj = {g: dict(lam=0.0, sa=0.0, b=0.0, sh=20.0) for g in gk}; pj.update(kind='ease', file=name, V=V, p=p, lamrel=lr, ease_lambda=lam)
                    json.dump(pj, open(SD + f'params_{name}.json', 'w'), indent=1)
        if '--deliver' in sys.argv:   # lists + candidate scores straight from the in-memory B (B itself is not written to disk)
            dpar = {g: dict(lam=0.0, sa=0.25, b=0.0, sh=20.0) for g in gk}
            pj = dict(dpar); pj.update(kind='ease', file=name, V=V, p=p, lamrel=lr, ease_lambda=lam, B_saved=('--save' in sys.argv))
            json.dump(pj, open(SD + f'params_{name}.json', 'w'), indent=1)
            tag = sys.argv[sys.argv.index('--deliver') + 1]; os.makedirs(SD + 'cs', exist_ok=True); bs_ = int(os.environ.get('SEQ_BS', 64))
            for st in ['holdout', 'test']:
                sd_, sc_, hd_ = load_queries(d, st)
                ix, sco = run_scorer(E.score, sd_, sc_, dpar, M=300, bs=bs_)
                np.save(OUT + f'{name}_{st}_ix.npy', ix); np.save(OUT + f'{name}_{st}_sc.npy', sco)
                if hd_ is not None:
                    metrics(ix[:NVAL], hd_[:NVAL], sc_[:NVAL], name=f'{name} VAL10k'); print(name, 'cand recall@300', cand_recall(ix[:NVAL], hd_[:NVAL]), flush=True)
                cand = np.load(os.path.expanduser(f'~/dz/feat/{tag}_{st}_cand.npy'))
                raw, mx = score_cands(E.score, sd_, sc_, dpar, cand, bs=bs_, return_max=True)
                np.save(SD + f'cs/{tag}_{st}_{name}_raw.npy', raw); np.save(SD + f'cs/{tag}_{st}_{name}_max.npy', mx)
                print(name, st, 'delivered lists + cand scores', f'{time.time()-t:.0f}s', flush=True)
        del E, Bh; torch.cuda.empty_cache()
print('best', best)
