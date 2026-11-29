"""Blend the per-scorer top-300 lists into a top-500 list; tune weights on holdout queries 10000..29999, report on 0..9999.
usage: python blend.py [names comma-sep, default fwd,sym,meta(,ease if present)]"""
import sys
from seqlib import *
names = sys.argv[1].split(',') if len(sys.argv) > 1 else [n for n in ['fwd', 'sym', 'meta', 'ease', 'fwdonly', 'artcf'] if os.path.exists(OUT + f'{n}_holdout_ix.npy')]
MB = 500
d = load(); h = d['h']
seeds, scen, hid = load_queries(d, 'holdout'); _, tscen, _ = load_queries(d, 'test')
L = {st: {n: (np.load(OUT + f'{n}_{st}_ix.npy'), np.load(OUT + f'{n}_{st}_sc.npy')) for n in names} for st in ['holdout', 'test']}
gkeys = ['first1', 'first5', 'first10', 'rand25']
G2S = {g: [s for s, k in GROUPS.items() if k == g] for g in gkeys}


@torch.no_grad()
def blend(lists, rows, w, p, M=MB, bs=5000):
    """lists: dict name -> (ix,sc); weighted sum of (sc/rowmax)^p over the union of candidates"""
    IX = np.full((len(rows), M), -1, np.int32); SCO = np.zeros((len(rows), M), np.float32)
    for i in range(0, len(rows), bs):
        r = rows[i:i + bs]; I = []; S = []
        for n in names:
            if w[n] == 0: continue
            ix = torch.tensor(lists[n][0][r], device=dev).long(); sc = torch.tensor(lists[n][1][r], device=dev)
            sc = (sc / sc[:, :1].clamp(min=1e-12)).pow(p[n]) * w[n]; sc[ix < 0] = 0
            I.append(ix); S.append(sc)
        I = torch.cat(I, 1); S = torch.cat(S, 1)
        I, o = torch.sort(I, dim=1); S = torch.gather(S, 1, o)
        cs = torch.cumsum(S.double(), 1)
        first = torch.ones_like(I, dtype=torch.bool); first[:, 1:] = I[:, 1:] != I[:, :-1]
        lastm = torch.ones_like(first); lastm[:, :-1] = first[:, 1:]
        # group total = cs at group end - cs before group start ; kept at the group's last element
        pos = torch.arange(I.shape[1], device=dev).expand_as(I)
        start = torch.cummax(torch.where(first, pos, torch.zeros_like(pos)), 1)[0]
        before = torch.where(start > 0, torch.gather(cs, 1, (start - 1).clamp(min=0)), torch.zeros_like(cs))
        tot = (cs - before).float(); tot[~lastm] = -1; tot[I < 0] = -1
        k = min(M, I.shape[1]); sc, j = torch.topk(tot, k, dim=1); ix = torch.gather(I, 1, j).int()
        ix[sc <= 0] = -1; sc = sc.clamp(min=0)
        IX[i:i + len(r), :k] = ix.cpu().numpy(); SCO[i:i + len(r), :k] = sc.cpu().numpy()
    return IX, SCO


def gs(ix, rows):
    hh = [hid[i] for i in rows]; _, _, nd, rc = evaluate(ix[:, :50], hh, scen[rows], verbose=False)
    return 2 * nd.mean() * rc.mean() / (nd.mean() + rc.mean() + 1e-12)


TUNE = np.arange(10000, 30000); VAL = np.arange(0, 10000)
Wt = {}; Pw = {}
grid = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.5, 4.0]
for g in gkeys:
    rows = TUNE[np.isin(scen[TUNE], G2S[g])]
    single = {n: gs(L['holdout'][n][0][rows], rows) for n in names}
    b0 = max(single, key=single.get)
    w = {n: (1.0 if n == b0 else 0.3) for n in names}; p = {n: 1.0 for n in names}
    best = gs(blend(L['holdout'], rows, w, p, M=50)[0], rows)
    for it in range(2):
        for n in names:
            if n != b0:
                for v in grid:
                    w2 = {**w, n: v}; s = gs(blend(L['holdout'], rows, w2, p, M=50)[0], rows)
                    if s > best + 1e-6: best = s; w = w2
            for v in [0.33, 0.5, 1.0, 2.0, 3.0]:
                p2 = {**p, n: v}; s = gs(blend(L['holdout'], rows, w, p2, M=50)[0], rows)
                if s > best + 1e-6: best = s; p = p2
    Wt[g] = w; Pw[g] = p
    print(g, 'tune-set singles', {n: round(v, 4) for n, v in single.items()}, 'blend', round(best, 4), 'w', w, 'p', p, flush=True)

res = {}
for st, sc_arr in [('holdout', scen), ('test', tscen)]:
    Q = len(sc_arr); IX = np.full((Q, MB), -1, np.int32); SCO = np.zeros((Q, MB), np.float32)
    for g in gkeys:
        rows = np.flatnonzero(np.isin(sc_arr, G2S[g]))
        IX[rows], SCO[rows] = blend(L[st], rows, Wt[g], Pw[g])
    np.save(OUT + f'{st}_ix.npy', IX); np.save(OUT + f'{st}_sc.npy', SCO); res[st] = IX
    print(st, 'saved', IX.shape, 'rows with candidates', int((IX[:, 0] >= 0).sum()), flush=True)

# ---- metrics on validation (0..9999)
vh = [hid[i] for i in VAL]; vs = scen[VAL]; MET = {'blend_weights': Wt, 'blend_powers': Pw, 'scorers': {}}
hits = {}
for n in names + ['blend']:
    ix = (res['holdout'] if n == 'blend' else L['holdout'][n][0])[VAL]
    mt, nd, rc = metrics(ix, vh, vs, name=f'VAL {n:6s}')
    mt['cand_recall@%d' % ix.shape[1]] = cand_recall(ix, vh); mt['cand_recall@300'] = cand_recall(ix, vh, 300); mt['cand_recall@100'] = cand_recall(ix, vh, 100)
    for s in range(1, 6):
        k = np.flatnonzero(vs == s); mt[f'cand_recall@{ix.shape[1]}_{SC[s]}'] = cand_recall(ix[k], [vh[i] for i in k])
    MET['scorers'][n] = mt
    hits[n] = [set(np.intersect1d(ix[i, :50], vh[i]).tolist()) for i in range(len(VAL))]
    hits[n + '@M'] = [set(np.intersect1d(ix[i], vh[i]).tolist()) for i in range(len(VAL))]
# complementarity: overlap of top-50 hits, and coverage of hidden tracks in the top-300 lists
comp = {}
sel = np.flatnonzero(vs > 0); nh = sum(len(vh[i]) for i in sel)
for a in names:
    for b in names:
        if a >= b: continue
        ia = sum(len(hits[a][i] & hits[b][i]) for i in sel); ua = sum(len(hits[a][i] | hits[b][i]) for i in sel)
        na = sum(len(hits[a][i]) for i in sel); nb = sum(len(hits[b][i]) for i in sel)
        comp[f'{a}|{b}'] = dict(hits50_a=na, hits50_b=nb, both=ia, jaccard=ia / max(ua, 1),
                                frac_of_b_not_in_a=1 - ia / max(nb, 1), frac_of_a_not_in_b=1 - ia / max(na, 1))
cov = {n: sum(len(hits[n + '@M'][i]) for i in sel) / nh for n in names}
cov['union_all'] = sum(len(set().union(*[hits[n + '@M'][i] for n in names])) for i in sel) / nh
for n in names:
    others = [x for x in names if x != n]
    cov[n + '_only(not in ' + '+'.join(others) + ')'] = sum(len(hits[n + '@M'][i] - set().union(*[hits[x + '@M'][i] for x in others])) for i in sel) / nh
if 'meta' in names:
    ab = [x for x in names if x in ('fwd', 'sym', 'fwdonly', 'ease')]
    for s in range(1, 6):
        k = np.flatnonzero(vs == s); nhs = sum(len(vh[i]) for i in k)
        cov['meta_adds_over_' + '+'.join(ab) + '_' + SC[s]] = sum(len(hits['meta@M'][i] - set().union(*[hits[x + '@M'][i] for x in ab])) for i in k) / nhs
MET['complementarity_top50_hits'] = comp; MET['hidden_coverage_top300_micro'] = cov
MET['params'] = {n: json.load(open(os.path.expanduser(f'~/dz/seq/params_{n}.json'))) for n in names}
json.dump(MET, open(OUT + 'metrics.json', 'w'), indent=1, default=float)
print(json.dumps({'comp': comp, 'cov': cov}, indent=1, default=float))
