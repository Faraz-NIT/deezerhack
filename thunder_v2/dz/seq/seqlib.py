"""Item-item / order-aware / album-artist scorers on GPU. All scorers return dense [B,N] score matrices."""
import numpy as np, torch, time, sys, os, json
sys.path.insert(0, os.path.expanduser('~/dz/code'))
from common import *
dev = 'cuda'
torch.set_num_threads(4)
OUT = os.path.expanduser('~/dz/seq/out/')
# scenario -> parameter group key
GROUPS = {1: 'first1', 2: 'first5', 3: 'first10', 4: 'first10', 5: 'rand25'}


def expand_off(ptr, keys):
    """keys [M] row ids -> rep [T] (index into keys), src [T] (absolute position in idx), off [T] (offset in row)"""
    st = ptr[keys]; c = ptr[keys + 1] - st
    rep = torch.repeat_interleave(torch.arange(len(keys), device=keys.device), c)
    cs = torch.cumsum(c, 0) - c
    off = torch.arange(int(c.sum()), device=keys.device) - cs[rep]
    return rep, st[rep] + off, off


class Model:
    def __init__(s, ptr, idx, N, exclude):
        P = len(ptr) - 1; keep = np.ones(P, bool); keep[exclude] = False
        ln = np.diff(ptr); rows = np.repeat(np.arange(P, dtype=np.int32), ln); m = keep[rows]
        pos = (np.arange(len(idx)) - np.repeat(ptr[:-1], ln)).astype(np.int16)
        rows = rows[m]; cols = idx[m]; pos = pos[m]
        ln2 = np.where(keep, ln, 0); p2 = np.zeros(P + 1, np.int64); p2[1:] = np.cumsum(ln2)
        s.P = P; s.N = N
        s.rptr = torch.tensor(p2, device=dev); s.ridx = torch.tensor(cols.astype(np.int32), device=dev)
        o = np.argsort(cols, kind='stable'); cnt = np.bincount(cols, minlength=N)
        cp = np.zeros(N + 1, np.int64); cp[1:] = np.cumsum(cnt)
        s.cptr = torch.tensor(cp, device=dev); s.cidx = torch.tensor(rows[o], device=dev)
        s.cpos = torch.tensor(pos[o], device=dev)
        s.cnt_np = cnt; s.cnt = torch.tensor(cnt, device=dev, dtype=torch.float32)
        s._pw = {}
        s.rows_np = rows; s.cols_np = cols  # kept for EASE build

    def cpow(s, b, sh):
        k = (b, sh)
        if k not in s._pw:
            if len(s._pw) > 3: s._pw.clear()
            s._pw[k] = (s.cnt + sh).pow(-b)
        return s._pw[k]

    # ------------------------------------------------------------------ item-item kernel (A and B)
    @torch.no_grad()
    def ii(s, qb, qt, qpos, qk, B, gamma=0.0, bw=1.0, a=0.5, b=0.5, c=0.0, cap=2000, mu=0.0, lam=0.0, sh=1.0,
           tau=0.0, selfw=1.0, ridge=0.0, zmin=0.0, maxE=25_000_000, **_):
        """score_j = sum_seeds sw_i * cnt_i^-a * sum_{playlists u with i} len_u^-c * dirw(d) * |d|^-gamma  / (cnt_j+sh)^b
        d = pos_j - pos_i in u; dirw = 1 if d>0 else bw. Popular seeds: stride-sample `cap` playlists (rescaled).
        mu: bonus for playlists where the seed sits at the same position as in the query. lam: seed recency weight."""
        out = torch.zeros(B, s.N, device=dev)
        sw = ((qpos + 1).float() / qk.float()).pow(lam) if lam else torch.ones(len(qt), device=dev)
        if ridge: sw = sw * s.seed_decor(qb, qt, qpos, qk, B, ridge, zmin)
        st = s.cptr[qt]; ci = s.cptr[qt + 1] - st
        ni = torch.clamp(ci, max=cap)
        if int(ni.sum()) == 0: return out
        cf = ci.float().clamp(min=1)
        scale = sw * cf.pow(-a) * (cf / ni.float().clamp(min=1))
        rep = torch.repeat_interleave(torch.arange(len(qt), device=dev), ni)
        cs = torch.cumsum(ni, 0) - ni
        off = torch.arange(int(ni.sum()), device=dev) - cs[rep]
        src = st[rep] + (off * ci[rep]) // ni[rep]
        pl = s.cidx[src].long(); sp = s.cpos[src].int()
        pst = s.rptr[pl]; L = s.rptr[pl + 1] - pst
        es = scale[rep]
        if c: es = es * L.float().pow(-c)
        if mu: es = es * (1 + mu / (1 + (sp - qpos[rep]).abs().float()))
        eq = qb[rep] * s.N
        cum = torch.cumsum(L, 0); tot = int(cum[-1])
        bnd = [0] + (torch.searchsorted(cum, torch.arange(maxE, tot, maxE, device=dev)).tolist() if tot > maxE else []) + [len(pl)]
        flat = out.view(-1)
        for lo, hi in zip(bnd[:-1], bnd[1:]):
            if hi <= lo: continue
            Lc = L[lo:hi]
            r2 = torch.repeat_interleave(torch.arange(hi - lo, device=dev), Lc)
            o2 = torch.arange(int(Lc.sum()), device=dev) - (torch.cumsum(Lc, 0) - Lc)[r2]
            it = s.ridx[pst[lo:hi][r2] + o2].long()
            w = es[lo:hi][r2]
            if gamma or bw != 1.0 or tau or selfw != 1.0:
                d = (o2 - sp[lo:hi][r2]).float()
                if selfw != 1.0: w = torch.where(d == 0, w * selfw, w)
                ad = d.abs().clamp(min=1)
                if gamma: w = w * ad.pow(-gamma)
                if tau: w = w * torch.exp(-(ad - 1) / tau)
                if bw != 1.0: w = torch.where(d < 0, w * bw, w)
            flat.index_add_(0, eq[lo:hi][r2] + it, w)
            del r2, o2, it, w
        if b: out *= s.cpow(b, sh)
        return out

    @torch.no_grad()
    def seed_decor(s, qb, qt, qpos, qk, B, ridge, zmin=0.0):
        """EASE-style explaining-away restricted to the query's own seeds (per-query ridge / local SLIM):
        z = (1+ridge) * (cos_SS + ridge*I)^-1 1, cos_SS = seed-seed cosine co-occurrence. Correlated seeds (album runs)
        share credit instead of each counting fully; ridge -> inf gives z = 1 (plain kernel)."""
        K = int(qk.max())
        if K == 1: return torch.ones(len(qt), device=dev)
        rep, src, _ = expand_off(s.cptr, qt)
        key = qb[rep] * s.P + s.cidx[src].long()
        key, o = torch.sort(key); sid = rep[o]
        C = torch.zeros(B, K, K, device=dev)
        for off in range(1, K):
            same = key[off:] == key[:-off]
            if not bool(same.any()): break
            a_ = sid[:-off][same]; b_ = sid[off:][same]
            C.index_put_((qb[a_], qpos[a_], qpos[b_]), torch.ones(len(a_), device=dev), accumulate=True)
        C = C + C.transpose(1, 2)
        cn = torch.zeros(B, K, device=dev); cn[qb, qpos] = s.cnt[qt]; dn = cn.clamp(min=1).sqrt()
        C = C / (dn[:, :, None] * dn[:, None, :])
        ar_ = torch.arange(K, device=dev); C[:, ar_, ar_] = 1.0 + ridge
        z = torch.linalg.solve(C, torch.ones(B, K, 1, device=dev)).squeeze(-1) * (1 + ridge)
        return z[qb, qpos].clamp(min=zmin)

    # ------------------------------------------------------------------ album / artist continuation (C)
    def build_meta(s, capA=100, capR=300, kappa=0.3):
        al = np.load(O + 'track_album.npy'); ar = np.load(O + 'track_artist.npy'); pr = np.load(O + 'track_poprank.npy')
        prior = 10.0 * (pr / 1e6) ** 1.5  # poprank is a popularity score (higher = more popular): 1e6 -> 10, 1e5 -> 0.3
        pop = (s.cnt_np + kappa * prior + 0.05).astype(np.float32)
        s.pop = torch.tensor(pop, device=dev)
        s.grp = {}
        for name, g, cap in [('alb', al, capA), ('art', ar, capR)]:
            order = np.lexsort((-pop, g)); order = order[g[order] >= 0]
            gs = g[order]; start = np.r_[0, np.flatnonzero(np.diff(gs)) + 1]
            rank = np.arange(len(gs)) - np.repeat(start, np.diff(np.r_[start, len(gs)]))
            k = rank < cap; order = order[k]; gs = gs[k]
            G = int(g.max()) + 1; c = np.bincount(gs, minlength=G); p = np.zeros(G + 1, np.int64); p[1:] = np.cumsum(c)
            s.grp[name] = dict(G=G, g=torch.tensor(g.astype(np.int64), device=dev), ptr=torch.tensor(p, device=dev),
                               idx=torch.tensor(order.astype(np.int64), device=dev), f={})

    def _gf(s, name, p, q):
        """per-track within-group weight pop^p / (sum_group pop^p)^q"""
        gr = s.grp[name]; k = (p, q)
        if k not in gr['f']:
            if len(gr['f']) > 2: gr['f'].clear()
            pp = s.pop.pow(p); g = gr['g']; v = g >= 0
            tot = torch.zeros(gr['G'], device=dev).index_add_(0, g[v], pp[v])
            f = torch.zeros_like(pp); f[v] = pp[v] / tot[g[v]].pow(q)
            gr['f'][k] = f
        return gr['f'][k]

    @torch.no_grad()
    def meta(s, qb, qt, qpos, qk, B, WA=1.0, WR=1.0, pA=1.0, qA=1.0, pR=1.0, qR=1.0, rA=1.0, rR=1.0, lam=0.0,
             rhoA=0.0, rhoR=0.0, **_):
        """score_j = WA*(share of seeds in album(j) [+rhoA if prefix ends in a run of that album])^rA * popA_j
                   + WR*(same for artist)^rR * popR_j ; share uses recency weights ((pos+1)/k)^lam"""
        out = torch.zeros(B, s.N, device=dev)
        sw = ((qpos + 1).float() / qk.float()).pow(lam) if lam else torch.ones(len(qt), device=dev)
        tot = torch.zeros(B, device=dev).index_add_(0, qb, sw); sw = sw / tot[qb]
        last = torch.zeros(B, dtype=torch.long, device=dev); last[qb[qpos == qk - 1]] = qt[qpos == qk - 1]
        for name, W, p, q, r, rho in [('alb', WA, pA, qA, rA, rhoA), ('art', WR, pR, qR, rR, rhoR)]:
            if W == 0: continue
            gr = s.grp[name]; G = gr['G']; gi = gr['g'][qt]; w = sw
            if rho:
                gl = gr['g'][last][qb]; mis = gi != gl
                lastmis = torch.full((B,), -1, dtype=torch.long, device=dev)
                lastmis.scatter_reduce_(0, qb[mis], qpos[mis], reduce='amax')
                R = (qk - 1 - lastmis[qb])
                inrun = (qpos > lastmis[qb]) & (R >= 2) & (gi >= 0)
                w = w + rho * inrun.float() / R.float().clamp(min=1)
            v = gi >= 0
            if int(v.sum()) == 0: continue
            key = qb[v] * G + gi[v]
            uq, inv = torch.unique(key, return_inverse=True)
            ws = torch.zeros(len(uq), device=dev).index_add_(0, inv, w[v]).pow(r)
            ub = uq // G; ug = uq % G
            rep, src, _ = expand_off(gr['ptr'], ug); it = gr['idx'][src]
            out.view(-1).index_add_(0, ub[rep] * s.N + it, W * ws[rep] * s._gf(name, p, q)[it])
        return out


class ArtCF:
    """Artist-level item-item CF (same kernel on playlists mapped to artists) x within-artist track popularity.
    score_j = S_artist[artist(j)] * pop_j^pR / (sum_{artist} pop^pR)^qR. Needs m.build_meta() for pop."""
    def __init__(s, m, ptr, idx, exclude):
        ar = np.load(O + 'track_artist.npy'); s.NA = int(ar.max()) + 2
        ar = np.where(ar >= 0, ar, s.NA - 1).astype(np.int32)
        s.am = Model(ptr, ar[idx], s.NA, exclude); s.am.rows_np = s.am.cols_np = None
        s.ar = torch.tensor(ar.astype(np.int64), device=dev); s.m = m

    @torch.no_grad()
    def score(s, qb, qt, qpos, qk, B, pR=1.0, qR=1.0, **par):
        S = s.am.ii(qb, s.ar[qt], qpos, qk, B, **par); S[:, s.NA - 1] = 0
        out = S[:, s.ar]; out *= s.m._gf('art', pR, qR)
        return out


class Ease:
    """EASE restricted to the V most frequent tracks. B stored as float16 [V,V] on GPU."""
    def __init__(s, path, N, m=None, vocab=None, Bm=None, cnt=None):
        if vocab is None:
            vocab = np.load(path + '_vocab.npy'); Bm = torch.tensor(np.load(path + '_B.npy'), device=dev)
        s.vocab = torch.tensor(vocab.astype(np.int64), device=dev); s.V = len(vocab); s.Bm = Bm
        s.inv = torch.full((N,), -1, dtype=torch.long, device=dev); s.inv[s.vocab] = torch.arange(s.V, device=dev)
        s.N = N; s.cnt = m.cnt if m is not None else cnt

    @torch.no_grad()
    def vscore(s, qb, qt, qpos, qk, B, lam=0.0, sa=0.0, b=0.0, sh=20.0, **_):
        """[B,V] scores = x_q B. lam: seed recency weight; sa: seed weight cnt_i^-sa; b: target popularity penalty."""
        v = s.inv[qt]; m = v >= 0
        if int(m.sum()) == 0: return None
        sw = ((qpos + 1).float() / qk.float()).pow(lam) if lam else torch.ones(len(qt), device=dev)
        if sa: sw = sw * s.cnt[qt].clamp(min=1).pow(-sa)
        X = torch.zeros(B, s.V, device=dev, dtype=s.Bm.dtype); X.index_put_((qb[m], v[m]), sw[m].to(s.Bm.dtype), accumulate=True)
        S = (X @ s.Bm).float().clamp(min=0)
        if b: S = S * (s.cnt[s.vocab] + sh).pow(-b)
        return S

    @torch.no_grad()
    def score(s, qb, qt, qpos, qk, B, **par):
        out = torch.zeros(B, s.N, device=dev)
        S = s.vscore(qb, qt, qpos, qk, B, **par)
        if S is not None: out[:, s.vocab] = S
        return out


class WRMF:
    """Implicit-feedback MF (WRMF/ALS item factors Y [V,f]) with exact query fold-in:
    x_q = (YtY + alpha*sum_seeds w_i y_i y_i^T + reg*I)^-1 sum_seeds (1+alpha*w_i) y_i ; score_j = relu(x_q . y_j)"""
    def __init__(s, path, N, m=None, vocab=None, Y=None, cnt=None):
        if vocab is None: vocab = np.load(path + '_vocab.npy'); Y = torch.tensor(np.load(path + '_Y.npy'), device=dev)
        s.vocab = torch.tensor(vocab.astype(np.int64), device=dev); s.V = len(vocab); s.Y = Y.float(); s.N = N
        s.inv = torch.full((N,), -1, dtype=torch.long, device=dev); s.inv[s.vocab] = torch.arange(s.V, device=dev)
        s.YtY = s.Y.T @ s.Y; s.cnt = m.cnt if m is not None else cnt

    @torch.no_grad()
    def vscore(s, qb, qt, qpos, qk, B, alpha=100.0, reg=1.0, lam=0.0, b=0.0, sh=20.0, **_):
        v = s.inv[qt]; mk = v >= 0
        if int(mk.sum()) == 0: return None
        f = s.Y.shape[1]
        sw = ((qpos + 1).float() / qk.float()).pow(lam) if lam else torch.ones(len(qt), device=dev)
        Ys = s.Y[v[mk]]; w = alpha * sw[mk]; q = qb[mk]
        A = torch.zeros(B, f, f, device=dev).index_add_(0, q, w[:, None, None] * Ys[:, :, None] * Ys[:, None, :])
        A += s.YtY + reg * torch.eye(f, device=dev)
        rhs = torch.zeros(B, f, device=dev).index_add_(0, q, (1 + w)[:, None] * Ys)
        x = torch.cholesky_solve(rhs[:, :, None], torch.linalg.cholesky(A)).squeeze(-1)
        S = (x @ s.Y.T).clamp(min=0)
        if b: S = S * (s.cnt[s.vocab] + sh).pow(-b)
        return S

    @torch.no_grad()
    def score(s, qb, qt, qpos, qk, B, **par):
        out = torch.zeros(B, s.N, device=dev)
        S = s.vscore(qb, qt, qpos, qk, B, **par)
        if S is not None: out[:, s.vocab] = S
        return out


def flat_queries(sl):
    lens = np.array([len(x) for x in sl])
    qb = torch.tensor(np.repeat(np.arange(len(sl)), lens), device=dev)
    qt = torch.tensor(np.concatenate(sl).astype(np.int64), device=dev)
    qpos = torch.tensor(np.concatenate([np.arange(l) for l in lens]), device=dev)
    qk = torch.tensor(np.repeat(lens, lens), device=dev)
    return qb, qt, qpos, qk


def run_scorer(fn, seeds, scen, params, M=300, bs=100, only=None, verbose=False):
    """fn(qb,qt,qpos,qk,B,**par) -> dense [B,N]. params: dict group-key -> kwargs (or a single kwargs dict).
    Returns ix int32 [Q,M] (-1 where no score), sc float32 [Q,M]."""
    Q = len(seeds); IX = np.full((Q, M), -1, np.int32); SCO = np.zeros((Q, M), np.float32)
    ns = np.array([len(x) for x in seeds]); scen = np.asarray(scen)
    t0 = time.time(); done = 0
    for sc_id in (1, 2, 3, 4, 5):
        if only is not None and sc_id not in only: continue
        par = params.get(GROUPS[sc_id], params) if any(k in params for k in GROUPS.values()) else params
        q = np.flatnonzero((scen == sc_id) & (ns > 0))
        for i in range(0, len(q), bs):
            qq = q[i:i + bs]; B = len(qq)
            qb, qt, qpos, qk = flat_queries([seeds[j] for j in qq])
            out = fn(qb, qt, qpos, qk, B, **par)
            out[qb, qt] = -1
            sc, ix = torch.topk(out, M, dim=1)
            ix = ix.int(); ix[sc <= 0] = -1; sc = sc.clamp(min=0)
            IX[qq] = ix.cpu().numpy(); SCO[qq] = sc.cpu().numpy()
            del out; done += B
            if verbose and (i // bs) % 50 == 0: print(f'  scen {sc_id} {done}/{Q} {time.time()-t0:.0f}s', flush=True)
    return IX, SCO


def score_cands(fn, seeds, scen, params, cand, bs=100, verbose=False, return_max=False):
    """Scores of one scorer for arbitrary candidate lists cand int [Q,C] (-1 = padding) -> float32 [Q,C]
    (0 where the scorer gives no score). Lets a stacker fill features for candidates from other models.
    return_max: also return float32 [Q] = the query's max score over all non-seed tracks (0 = scorer cannot score)."""
    Q, C = cand.shape; OUTS = np.zeros((Q, C), np.float32); MAXS = np.zeros(Q, np.float32)
    ns = np.array([len(x) for x in seeds]); scen = np.asarray(scen); t0 = time.time(); done = 0
    for sc_id in (1, 2, 3, 4, 5):
        par = params.get(GROUPS[sc_id], params) if any(k in params for k in GROUPS.values()) else params
        q = np.flatnonzero((scen == sc_id) & (ns > 0))
        for i in range(0, len(q), bs):
            qq = q[i:i + bs]; B = len(qq)
            qb, qt, qpos, qk = flat_queries([seeds[j] for j in qq])
            out = fn(qb, qt, qpos, qk, B, **par)
            out[qb, qt] = -1
            c = torch.tensor(np.ascontiguousarray(cand[qq]), device=dev).long()
            v = torch.gather(out, 1, c.clamp(min=0)); v[c < 0] = 0
            OUTS[qq] = v.clamp(min=0).cpu().numpy(); MAXS[qq] = out.max(1)[0].clamp(min=0).cpu().numpy(); del out; done += B
            if verbose and (i // bs) % 50 == 0: print(f'  scen {sc_id} {done}/{Q} {time.time()-t0:.0f}s', flush=True)
    return (OUTS, MAXS) if return_max else OUTS


def get_scorer(name, m, d):
    """name -> (fn(qb,qt,qpos,qk,B,**par) -> dense [B,N], per-group params dict, object to keep alive)"""
    par = json.load(open(os.path.expanduser(f'~/dz/seq/params_{name}.json'))); h = d['h']
    kind = par.get('kind', name)
    if kind in ('meta', 'artcf') and not hasattr(m, 'grp'): m.build_meta()
    if kind == 'meta': return m.meta, par, None
    if kind == 'artcf': e = ArtCF(m, d['ptr'], d['idx'], h['pl']); return e.score, par, e
    if kind == 'ease': e = Ease(os.path.expanduser('~/dz/seq/' + par.get('file', 'ease')), d['N'], m); return e.score, par, e
    if kind == 'wrmf': e = WRMF(os.path.expanduser('~/dz/seq/' + par.get('file', 'wrmf')), d['N'], m); return e.score, par, e
    return m.ii, par, None


def cand_recall(ix, hid, M=None):
    return float(np.mean([np.isin(hid[i], ix[i] if M is None else ix[i, :M]).mean() for i in range(len(hid))]))


def top50(ix):
    """evaluate() needs [B,50] ints; -1 never matches a hidden track."""
    return ix[:, :50]


def metrics(ix, hid, scen, name=''):
    sc, out, nd, rc = evaluate(top50(ix), hid, scen, name=name)
    return {'overall': sc, **{k: v[2] for k, v in out.items() if k != 'overall'},
            'ndcg': out['overall'][0], 'recall': out['overall'][1]}, nd, rc


def load_queries(d, which, n=None):
    """which = 'holdout' or 'test' -> seeds list, scen array, hid list (or None)"""
    if which == 'holdout':
        h = d['h']; n = n or len(h['scenario'])
        return lists(h['seed_ptr'], h['seed_idx'], range(n)), h['scenario'][:n], lists(h['hid_ptr'], h['hid_idx'], range(n))
    import pyarrow.parquet as pq
    tp = np.load(O + 'test_indptr.npy'); ti = np.load(O + 'test_indices.npy')
    tt = pq.read_table(O + 'test_meta.parquet')['title'].to_pylist(); nt = np.diff(tp)
    scen = np.zeros(len(nt), np.int64)
    for i, (k, t) in enumerate(zip(nt, tt)):
        scen[i] = 0 if k == 0 else 1 if k == 1 else 2 if k <= 5 else 5 if k > 10 else (4 if t is not None else 3)
    return lists(tp, ti), scen, None
