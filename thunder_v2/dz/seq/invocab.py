"""In-vocabulary comparison: restrict every scorer's saved top-300 list to the V most frequent tracks (first 50 kept)
and score against in-vocab hidden tracks only. usage: python invocab.py <V list> <names comma-sep> [nv=6000]"""
import sys
from seqlib import *
Vs = [int(x) for x in sys.argv[1].split(',')]; names = sys.argv[2].split(','); nv = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
d = load(); h = d['h']; N = d['N']; ptr, idx = d['ptr'], d['idx']; P = len(ptr) - 1
keep = np.ones(P, bool); keep[h['pl']] = False
cnt = np.bincount(idx[keep[np.repeat(np.arange(P), np.diff(ptr))]], minlength=N); order = np.argsort(-cnt, kind='stable')
seeds, scen, hid = load_queries(d, 'holdout', nv); ns = np.array([len(x) for x in seeds])
for V in Vs:
    inv = np.zeros(N + 1, bool); inv[order[:V]] = True
    hid_v = [x[inv[x]] for x in hid]; qi = np.flatnonzero(np.array([len(x) > 0 for x in hid_v]) & (ns > 0))
    print(f'V={V}: share of hidden tracks in vocab {sum(len(x) for x in hid_v)/sum(len(x) for x in hid):.3f}; queries with in-vocab hidden {len(qi)}/{int((ns>0).sum())}')
    for n in names:
        ix = np.load(OUT + f'{n}_holdout_ix.npy', mmap_mode='r')[:nv]; ix = np.array(ix)
        ok = inv[ix] & (ix >= 0)                       # ix=-1 -> inv[-1] = False (sentinel)
        rk = np.cumsum(ok, 1); R = np.full((nv, 50), -1, np.int32)
        r_, c_ = np.nonzero(ok & (rk <= 50)); R[r_, rk[r_, c_] - 1] = ix[r_, c_]
        sv, out, _, _ = evaluate(R[qi], [hid_v[i] for i in qi], scen[qi], verbose=False)
        print(f'   {n:8s} in-vocab-hidden overall {sv:.4f} | ' + ' '.join(f'{k}:{v[2]:.4f}' for k, v in out.items() if k != 'overall') +
              f' | mean #in-vocab recs {float((R >= 0).sum(1)[ns > 0].mean()):.1f}', flush=True)
