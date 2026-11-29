"""Two-stage title-only recommender: (1) title-kNN votes; (2) pseudo-relevance feedback: the top-m voted tracks are used as weighted
pseudo-seeds for playlist-neighbour CF over the non-holdout training playlists; final = title votes + mu * CF votes.
usage: python3 two.py <E.npy> tune            (validation grid)
       python3 two.py <E.npy> gen <outdir> '<json cfg2>'   (write holdout/test top-500 + metrics)"""
from tcommon import *
import torch.nn.functional as F
Epath, mode = sys.argv[1], sys.argv[2]
cfg = dict(K=500, p=30, lam=0.0, beta=0.5, shrink=3.0, kap=0.0)
Rec.MAXE = 15_000_000
t0 = time.time(); d = get_data(); h = d['h']; rec = Rec(d, build_Mt(d, 0.0)); val = Val(d); P = len(d['ptr']) - 1; T = d['T']; ptr = d['ptr']; idx = d['idx']; N = d['N']
E = F.normalize(torch.tensor(np.load(Epath).astype(np.float32), device=dev), dim=1)
# track -> non-holdout playlists
ln = np.diff(ptr); rows = np.repeat(np.arange(P, dtype=np.int32), ln); km = d['keep'][rows]; cols = idx[km]; rws = rows[km]
oo = np.argsort(cols, kind='stable'); cc = np.bincount(cols, minlength=N); cp = np.zeros(N + 1, np.int64); cp[1:] = np.cumsum(cc)
cptr = torch.tensor(cp, device=dev); cidx = torch.tensor(rws[oo], device=dev); del rows, km, cols, rws, oo
plen = torch.tensor(np.where(d['keep'], ln, 0), device=dev, dtype=torch.float32)
# stack playlist rows under the title rows: row T+p = playlist p (binary)
rowsum = torch.zeros(T, device=dev).index_add_(0, torch.repeat_interleave(torch.arange(T, device=dev), rec.tptr[1:] - rec.tptr[:-1]), rec.tval)
nt = len(rec.tcol)
rec.tptr = torch.cat([rec.tptr, nt + torch.tensor(ptr[1:], device=dev)]); rec.tcol = torch.cat([rec.tcol, torch.tensor(idx, device=dev)]); rec.tval = torch.cat([rec.tval, torch.ones(len(idx), device=dev)])
print('built', time.time() - t0, flush=True)


@torch.no_grad()
def recommend(q, seeds, topn=50, mu=1.0, m=30, gam=1.0, a=0.4, c=0.4, g=1.5, K=1000, nb=10, title=True, b=0.0):
    B = len(q); ar = torch.arange(B, device=dev)
    r, cc_, v = rec.weights(E, q, **cfg); tm = torch.zeros(B, device=dev).index_add_(0, r, v * rowsum[cc_]).clamp(min=1e-20); v = v / tm[r]
    if mu <= 0: return rec.score((r, cc_, v), B, seeds, b=b, topn=topn)
    ix1, sc1 = rec.score((r, cc_, v), B, seeds, b=b, topn=m)  # stage 1 -> pseudo-seeds
    sw = (sc1 / sc1[:, :1].clamp(min=1e-20)).pow(gam); t = ix1.reshape(-1)
    st = cptr[t]; cnt = cptr[t + 1] - st; tot = int(cnt.sum())
    rep = torch.repeat_interleave(torch.arange(B * m, device=dev), cnt); pos = st[rep] + torch.arange(tot, device=dev) - (torch.cumsum(cnt, 0) - cnt)[rep]
    S = torch.zeros(B, P, device=dev)
    S.view(-1).index_add_(0, torch.div(rep, m, rounding_mode='floor') * P + cidx[pos].long(), (sw.reshape(-1) * (cnt.float() + 1).pow(-a))[rep])
    del rep, pos
    S /= (plen + nb).pow(c)[None]
    pv, pi = torch.topk(S, K, dim=1); w = (pv / pv[:, :1].clamp(min=1e-20)).pow(g); w = w / (w * plen[pi]).sum(1, keepdim=True).clamp(min=1e-20) * mu
    del S
    R2 = ar.repeat_interleave(K); C2 = T + pi.reshape(-1); V2 = w.reshape(-1); k = V2 > 0
    if title: wq = (torch.cat([r, R2[k]]), torch.cat([cc_, C2[k]]), torch.cat([v, V2[k]]))
    else: wq = (R2[k], C2[k], V2[k])
    return rec.score(wq, B, seeds, b=b, topn=topn)


def run(qtid, seeds, bs=32, topn=50, **kw):
    I = []; Sx = []
    for i in range(0, len(qtid), bs):
        ix, sc = recommend(torch.tensor(qtid[i:i + bs], device=dev, dtype=torch.int64), seeds[i:i + bs], topn=topn, **kw)
        I.append(ix.cpu().numpy().astype(np.int32)); Sx.append(sc.cpu().numpy().astype(np.float32)); del ix, sc; torch.cuda.empty_cache()
    return np.concatenate(I), np.concatenate(Sx)


def ev(name, topn=50, **kw):
    t1 = time.time(); ix, _ = run(val.qtid, val.seeds, topn=topn, **kw); _, out, nd, rc = evaluate(ix[:, :50], val.hid, val.scen, verbose=False)
    r = dict(s0=out['title_only'], s1=out['title_first_1'], mean=(out['title_only'][2] + out['title_first_1'][2]) / 2, nd=nd, rc=rc)
    if topn > 50: r['r500'] = [float(np.mean([np.isin(val.hid[i], ix[i]).mean() for i in np.where(val.scen == k)[0]])) for k in (0, 1)]
    print(f"{name} {kw} | s0 ndcg {r['s0'][0]:.4f} rec {r['s0'][1]:.4f} hm {r['s0'][2]:.4f} | s1 hm {r['s1'][2]:.4f} | mean {r['mean']:.4f} {r.get('r500', '')} ({time.time() - t1:.0f}s)", flush=True)
    return r


if mode == 'tune':
    best = dict(mu=1.0, m=30, gam=1.0, a=0.4, c=0.4, g=1.5, K=1000)
    ev('title only', mu=0.0); bs_ = ev('start', **best)['mean']; ev('cf only', title=False, **best)
    grid = dict(mu=[0.3, 3.0, 10.0], m=[10, 100], gam=[0.5, 2.0], g=[1.0, 2.5], K=[300, 3000], a=[0.2, 0.6], c=[0.2, 0.6], b=[-0.1, 0.1])
    for rnd in range(2):
        ch = False
        for k, vs in grid.items():
            for v in vs:
                if best.get(k) == v: continue
                c2 = dict(best); c2[k] = v; s = ev('  try', **c2)['mean']
                if s > bs_ + 1e-5: bs_ = s; best = c2; ch = True
            print(f'[round {rnd} after {k}] {bs_:.4f} {best}', flush=True)
        if not ch: break
    print('BEST', bs_, json.dumps(best)); json.dump(dict(best=best, score=bs_), open(C + 'two_best.json', 'w'))
else:
    outd, cfg2 = sys.argv[3], json.loads(sys.argv[4]); os.makedirs(outd, exist_ok=True)
    M = json.load(open(OUT + 'metrics.json')) if os.path.exists(OUT + 'metrics.json') else {}
    r1 = ev('title-kNN only', topn=500, mu=0.0); r2 = ev('two-stage', topn=500, **cfg2); nq = d['ntrain'][val.qtid]; s0 = val.scen == 0; bk = {}
    for lo, hi in [(0, 0), (1, 5), (6, 50), (51, 500), (501, 10 ** 9)]:
        mm = s0 & (nq >= lo) & (nq <= hi); n_, r_ = r2['nd'][mm].mean(), r2['rc'][mm].mean(); bk[f'n_train_title_{lo}-{hi}'] = dict(n=int(mm.sum()), ndcg=float(n_), recall=float(r_), hm=float(2 * n_ * r_ / (n_ + r_ + 1e-12)))
    M['two_stage_title_knn_plus_pseudo_seed_cf'] = dict(config=dict(title=cfg, cf=cfg2), title_only=dict(ndcg50=r2['s0'][0], recall50=r2['s0'][1], hm=r2['s0'][2], recall500=r2['r500'][0]),
                                                        title_first_1_scored_title_only=dict(ndcg50=r2['s1'][0], recall50=r2['s1'][1], hm=r2['s1'][2], recall500=r2['r500'][1]), mean_hm_s0_s1=r2['mean'], title_only_by_title_frequency=bk)
    M['deliverable'] = 'two_stage_title_knn_plus_pseudo_seed_cf'; M['deliverable_config'] = dict(title=cfg, cf=cfg2)
    json.dump(M, open(outd + '/metrics.json', 'w'), indent=1)
    for nm, tid, sp_, si in [('holdout', d['h_tid'], h['seed_ptr'], h['seed_idx']), ('test', d['t_tid'], np.load(O + 'test_indptr.npy'), np.load(O + 'test_indices.npy'))]:
        sel = np.where(tid >= 0)[0]; seeds = lists(sp_, si, sel); t1 = time.time()
        ix, sc = run(tid[sel], seeds, topn=500, **cfg2)
        IX = np.full((len(tid), 500), -1, np.int32); S = np.zeros((len(tid), 500), np.float32); IX[sel] = ix; S[sel] = sc
        np.save(outd + f'/{nm}_ix.npy', IX); np.save(outd + f'/{nm}_sc.npy', S); print(nm, IX.shape, 'rows scored', len(sel), time.time() - t1, flush=True)
        if nm == 'holdout':
            hid = lists(h['hid_ptr'], h['hid_idx'], np.arange(10000)); mk = tid[:10000] >= 0
            evaluate(IX[:10000, :50][mk], [hid[i] for i in np.where(mk)[0]], h['scenario'][:10000][mk], name='saved-file check (title-only, all titled scenarios)')
            assert all(not np.isin(IX[i], h['seed_idx'][h['seed_ptr'][i]:h['seed_ptr'][i + 1]]).any() for i in sel[:3000])
print('done', time.time() - t0, 'peak mem GB', torch.cuda.max_memory_allocated() / 1e9)
