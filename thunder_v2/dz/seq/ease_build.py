"""EASE on the V most frequent tracks (closed form on GPU). usage: python ease_build.py V lam1,lam2,... [nval]
Trains on the 890k non-holdout playlists; picks lambda on validation queries; saves ~/dz/seq/ease_{vocab,B}.npy"""
import sys
from seqlib import *
V = int(sys.argv[1]); lams = [float(x) for x in sys.argv[2].split(',')]; nv = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
d = load(); h = d['h']; N = d['N']; ptr, idx = d['ptr'], d['idx']; P = len(ptr) - 1; t0 = time.time()
keep = np.ones(P, bool); keep[h['pl']] = False
ln = np.diff(ptr); rows = np.repeat(np.arange(P, dtype=np.int32), ln); mk = keep[rows]; rows = rows[mk]; cols = idx[mk]
cnt = np.bincount(cols, minlength=N); vocab = np.argsort(-cnt, kind='stable')[:V].astype(np.int32)
inv = np.full(N, -1, np.int64); inv[vocab] = np.arange(V)
c2 = inv[cols]; m2 = c2 >= 0; r = rows[m2]; c = c2[m2]
print('V', V, 'min cnt', cnt[vocab[-1]], 'nnz', len(c), 'coverage', len(c) / len(cols), flush=True)
# CSR over playlists restricted to vocab
rl = np.bincount(r, minlength=P); rp = np.zeros(P + 1, np.int64); rp[1:] = np.cumsum(rl)
ct = torch.tensor(c, device=dev); rpt = torch.tensor(rp, device=dev)
G = torch.zeros(V, V, device=dev)
pairs = rl.astype(np.int64) ** 2; cum = np.cumsum(pairs); CH = 40_000_000
b = [0] + np.searchsorted(cum, np.arange(CH, cum[-1], CH)).tolist() + [P]
for lo, hi in zip(b[:-1], b[1:]):
    if hi <= lo: continue
    e = torch.arange(int(rp[lo]), int(rp[hi]), device=dev)            # interactions in the chunk
    pr_ = torch.repeat_interleave(torch.arange(lo, hi, device=dev), rpt[lo + 1:hi + 1] - rpt[lo:hi])  # their playlist
    L = (rpt[pr_ + 1] - rpt[pr_])
    r2 = torch.repeat_interleave(torch.arange(len(e), device=dev), L)
    o2 = torch.arange(int(L.sum()), device=dev) - (torch.cumsum(L, 0) - L)[r2]
    G.view(-1).index_add_(0, ct[e[r2]] * V + ct[rpt[pr_[r2]] + o2], torch.ones(len(r2), device=dev))
    del e, pr_, L, r2, o2
print('gram', time.time() - t0, 'diag check', float((G.diagonal() - torch.tensor(cnt[vocab], device=dev).float()).abs().max()), flush=True)
Gc = G.cpu().numpy(); del G, ct; torch.cuda.empty_cache()
seeds, scen, hid = load_queries(d, 'holdout', nv)
vt = torch.tensor(vocab.astype(np.int64), device=dev); invt = torch.tensor(inv, device=dev)
ns = np.array([len(x) for x in seeds])

def evalB(Bm, lam_s=0.0):
    IX = np.full((nv, 50), -1, np.int32); q = np.flatnonzero(ns > 0)
    for i in range(0, len(q), 500):
        qq = q[i:i + 500]; qb, qt, qpos, qk = flat_queries([seeds[j] for j in qq])
        v = invt[qt]; m = v >= 0
        sw = ((qpos + 1).float() / qk.float()).pow(lam_s)
        X = torch.zeros(len(qq), V, device=dev, dtype=Bm.dtype); X.index_put_((qb[m], v[m]), sw[m].to(Bm.dtype), accumulate=True)
        S = (X @ Bm).float(); S[qb[m], v[m]] = -1e9
        sc, ix = torch.topk(S, 50, dim=1); ix = vt[ix].int(); ix[sc <= 0] = -1; IX[qq] = ix.cpu().numpy()
    return evaluate(IX, hid, scen, verbose=False)

best = (-1, None)
for lam in lams:
    t = time.time(); torch.cuda.reset_peak_memory_stats()
    A = torch.tensor(Gc, device=dev); A.diagonal().add_(lam)
    Lc = torch.linalg.cholesky(A); del A; torch.cuda.empty_cache()
    # blocked inverse (keeps peak memory at ~2 matrices): B[:, j] = -P[:, j] / P[j, j], diag 0, stored as float16
    Bh = torch.empty(V, V, device=dev, dtype=torch.float16); BS = 4000
    for j0 in range(0, V, BS):
        k = min(BS, V - j0); ar_ = torch.arange(k, device=dev)
        E = torch.zeros(V, k, device=dev); E[j0 + ar_, ar_] = 1
        Pb = torch.cholesky_solve(E, Lc); del E
        dg = Pb[j0 + ar_, ar_].clone(); Pb.div_(-dg[None, :]); Pb[j0 + ar_, ar_] = 0
        Bh[:, j0:j0 + k] = Pb.half(); del Pb
    del Lc; torch.cuda.empty_cache()
    improved = False
    for ls in (0.0, 0.5):
        sc, out, nd, rc = evalB(Bh, ls)
        print(f'ease V={V} lam={lam} seedlam={ls} overall {sc:.4f} | ' + ' '.join(f'{k}:{v[2]:.4f}' for k, v in out.items()) +
              f' | {time.time()-t:.0f}s peak {torch.cuda.max_memory_allocated()/2**30:.1f}GB', flush=True)
        if sc > best[0]: best = (sc, lam, ls); improved = True
    if improved:
        np.save(os.path.expanduser('~/dz/seq/ease_B.npy'), Bh.cpu().numpy()); np.save(os.path.expanduser('~/dz/seq/ease_vocab.npy'), vocab)
    del Bh; torch.cuda.empty_cache()
print('best', best)
p = {g: dict(lam=best[2], ease_lambda=best[1], V=V) for g in ['first1', 'first5', 'first10', 'rand25']}
json.dump(p, open(os.path.expanduser('~/dz/seq/params_ease.json'), 'w'), indent=1)
