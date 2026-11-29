"""Coordinate-descent tuning on validation queries. usage: python tune.py <fwd|sym|meta>[,..] <nval> [passes]"""
import sys
from seqlib import *
names = sys.argv[1].split(','); nv = int(sys.argv[2]); passes = int(sys.argv[3]) if len(sys.argv) > 3 else 1
d = load(); h = d['h']; t0 = time.time()
m = Model(d['ptr'], d['idx'], d['N'], h['pl']); print('built', time.time() - t0, flush=True)
seeds, scen, hid = load_queries(d, 'holdout', nv)
gkeys = ['first1', 'first5', 'first10', 'rand25']
gmask = {g: np.isin(scen, [s for s, k in GROUPS.items() if k == g]) for g in gkeys}
def gscore(nd, rc):
    return {g: 2 * nd[k].mean() * rc[k].mean() / (nd[k].mean() + rc[k].mean() + 1e-12) for g, k in gmask.items()}
CFG = {
 'fwd': (lambda: m.ii, dict(gamma=0.5, bw=0.3, a=0.5, b=0.3, c=0.0, cap=2000, mu=0.0, lam=0.5, sh=1.0),
         [('gamma', [0.0, 0.25, 1.0]), ('bw', [0.0, 0.1, 1.0]), ('a', [0.25, 0.75, 1.0]), ('b', [0.0, 0.15, 0.45, 0.6]),
          ('c', [0.25, 0.5, 1.0]), ('lam', [0.0, 1.0, 2.0]), ('mu', [1.0, 4.0]), ('tau', [10.0, 30.0]), ('sh', [5.0, 20.0]), ('cap', [500, 5000])]),
 'sym': (lambda: m.ii, dict(gamma=0.0, bw=1.0, a=0.5, b=0.3, c=0.25, cap=2000, mu=0.0, lam=0.0, sh=1.0),
         [('a', [0.25, 0.75, 1.0]), ('b', [0.0, 0.15, 0.45, 0.6]), ('c', [0.0, 0.5, 1.0]), ('lam', [0.5, 1.0]), ('sh', [5.0, 20.0]), ('cap', [500, 5000])]),
 'fwdonly': (lambda: m.ii, dict(gamma=0.25, bw=0.0, a=0.5, b=0.3, c=0.25, cap=2000, mu=1.0, lam=0.5, sh=20.0),
         [('gamma', [0.0, 0.25, 0.5, 1.0]), ('b', [0.0, 0.15, 0.3, 0.45]), ('c', [0.0, 0.25, 0.5]), ('lam', [0.0, 0.5, 1.0, 2.0]), ('mu', [0.0, 1.0, 4.0]), ('tau', [30.0]), ('a', [0.25, 0.5, 0.75])]),
 'artcf': (lambda: ArtCF(m, d['ptr'], d['idx'], h['pl']).score, dict(gamma=0.0, bw=1.0, a=0.5, b=0.3, c=0.25, cap=2000, lam=0.5, sh=20.0, selfw=1.0, pR=1.0, qR=1.0),
         [('qR', [0.0, 0.5]), ('pR', [0.5, 1.5]), ('selfw', [0.0, 0.3, 3.0]), ('a', [0.25, 0.75]), ('b', [0.0, 0.15, 0.5, 0.7]), ('c', [0.0, 0.5]), ('gamma', [0.25, 0.5]), ('lam', [0.0, 1.0]), ('cap', [500, 5000])]
         if '--artcf2' not in sys.argv else [('selfw', [10.0, 30.0]), ('qR', [0.75]), ('b', [0.3, 0.5])]),
 'fwdr': (lambda: m.ii, dict(gamma=0.25, bw=1.0, a=0.5, b=0.3, c=0.25, cap=2000, mu=1.0, lam=0.5, sh=20.0, ridge=0.0),
         [('ridge', [0.1, 0.3, 1.0, 3.0]), ('lam', [0.0, 0.5, 1.0]), ('a', [0.25, 0.5, 0.75]), ('b', [0.15, 0.3, 0.45]), ('ridge', [0.05, 0.2, 0.5, 2.0, 6.0]), ('zmin', [-9.0])]),
 'symr': (lambda: m.ii, dict(gamma=0.0, bw=1.0, a=0.5, b=0.3, c=0.5, cap=2000, mu=0.0, lam=0.0, sh=20.0, ridge=0.0),
         [('ridge', [0.1, 0.3, 1.0, 3.0]), ('lam', [0.0, 0.5, 1.0]), ('a', [0.25, 0.5, 0.75]), ('b', [0.15, 0.3, 0.45]), ('ridge', [0.05, 0.2, 0.5, 2.0, 6.0])]),
 'meta': (lambda: m.meta, dict(WA=1.0, WR=1.0, pA=1.0, qA=1.0, pR=1.0, qR=1.0, rA=1.0, rR=1.0, lam=0.0, rhoA=0.0, rhoR=0.0),
          [('WA', [0.3, 3.0, 10.0]), ('qA', [0.0, 0.5]), ('qR', [0.0, 0.5]), ('pA', [0.5, 1.5]), ('pR', [0.5, 1.5]), ('rA', [0.5, 2.0]), ('rR', [0.5, 2.0]),
           ('lam', [0.5, 1.0, 2.0]), ('rhoA', [0.3, 1.0, 3.0]), ('rhoR', [0.3, 1.0, 3.0]), ('WA', [0.1, 0.3, 3.0, 10.0])]),
}
for name in names:
    mk, base, grid = CFG[name]
    if name in ('meta', 'artcf') and not hasattr(m, 'grp'): m.build_meta()
    fn = mk()
    pf = os.path.expanduser(f'~/dz/seq/params_{name}.json')
    if os.path.exists(pf) and '--fresh' not in sys.argv:
        par = json.load(open(pf)); print('resuming from', pf)
        for g in gkeys: par[g] = {**base, **par[g]}
    else: par = {g: dict(base) for g in gkeys}
    if name in ('fwdr', 'symr') and not os.path.exists(pf):
        src_ = json.load(open(os.path.expanduser(f'~/dz/seq/params_{name[:-1]}.json')))
        par = {g: {**src_[g], 'ridge': 0.0} for g in gkeys}
    if name == 'fwdonly':
        for g in gkeys: par[g]['bw'] = 0.0
    def ev(par, tag):
        t = time.time(); ix, _ = run_scorer(fn, seeds, scen, par, M=50, bs=int(os.environ.get('SEQ_BS', 100)))
        sc, out, nd, rc = evaluate(ix, hid, scen, verbose=False); gs = gscore(nd, rc)
        print(f'{name} {tag:22s} overall {sc:.4f} | ' + ' '.join(f'{g}:{v:.4f}' for g, v in gs.items()) + f' | {time.time()-t:.0f}s', flush=True)
        return gs
    best = ev(par, 'base')
    for ps in range(passes):
        for k, vs in grid:
            res = {}
            for v in vs:
                if all(par[g].get(k, 0.0) == v for g in gkeys): continue
                res[v] = ev({g: {**par[g], k: v} for g in gkeys}, f'{k}={v}')
            for g in gkeys:
                for v, gs in res.items():
                    if gs[g] > best[g] + 1e-5: best[g] = gs[g]; par[g][k] = v
            print('   ->', {g: par[g].get(k, 0.0) for g in gkeys}, flush=True)
            json.dump(par, open(pf, 'w'), indent=1)
        best = ev(par, f'pass{ps} tuned')
    print(name, 'FINAL', json.dumps(par), flush=True)
