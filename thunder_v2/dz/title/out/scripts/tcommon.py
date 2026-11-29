"""Shared helpers for the title model: data, title x track vote matrix, GPU recommender, encoders."""
import numpy as np, torch, os, sys, time, json, pyarrow as pa, pyarrow.parquet as pq, scipy.sparse as sp
sys.path.insert(0, os.path.expanduser('~/dz/code'))
from common import load, lists, evaluate, SC, W, HAS_TITLE
torch.set_num_threads(4)
D = os.path.expanduser('~/dz/title/'); C = D + 'cache/'; OUT = D + 'out/'; O = os.path.expanduser('~/dz/proc/')
dev = 'cuda'


def get_data():
    d = load(); h = d['h']
    te = pq.read_table(O + 'test_meta.parquet', columns=['title'])['title'].to_pylist()
    if os.path.exists(OUT + 'titles.parquet'):
        allt = pq.read_table(OUT + 'titles.parquet')['title'].to_pylist()
    else:
        allt = sorted(set(d['titles']) | set(t for t in te if t is not None))
        pq.write_table(pa.table({'title': allt}), OUT + 'titles.parquet')
    t2i = {t: i for i, t in enumerate(allt)}
    P = len(d['titles']); ptid = np.array([t2i[t] for t in d['titles']], np.int64)
    keep = np.ones(P, bool); keep[h['pl']] = False
    d.update(test_titles=te, allt=allt, t2i=t2i, ptid=ptid, keep=keep, T=len(allt))
    d['ntrain'] = np.bincount(ptid[keep], minlength=len(allt))  # non-holdout playlists per title
    d['h_tid'] = np.where(HAS_TITLE[h['scenario']], ptid[h['pl']], -1)
    d['t_tid'] = np.array([t2i[t] if t is not None else -1 for t in te], np.int64)
    return d


def build_Mt(d, c=0.0):
    """csr [N tracks, T titles]: sum over non-holdout playlists with that title of len^-c."""
    f = C + f'Mt_c{c}.npz'
    if os.path.exists(f): return sp.load_npz(f)
    ptr, idx = d['ptr'], d['idx']; ln = np.diff(ptr)
    rows = np.repeat(d['ptid'], ln); km = np.repeat(d['keep'], ln)
    val = np.repeat(np.power(np.maximum(ln, 1).astype(np.float64), -c), ln)[km].astype(np.float32)
    Mt = sp.csr_matrix((val, (idx[km], rows[km])), shape=(d['N'], d['T']))
    Mt.sum_duplicates(); Mt.sort_indices(); sp.save_npz(f, Mt, compressed=False); return Mt


class Rec:
    """title-neighbour voting: score(track) = sum_u w(q,u) * M[u,track]; sparse expand of the selected title rows (fast)."""
    MAXE = 40_000_000

    def __init__(s, d, Mt, tag='c0.0'):
        s.N, s.T = Mt.shape; f = C + f'Mcsc_{tag}_'
        if not os.path.exists(f + 'val.npy'):
            Mc = Mt.tocsc(); Mc.sort_indices(); np.save(f + 'ptr.npy', Mc.indptr.astype(np.int64)); np.save(f + 'col.npy', Mc.indices.astype(np.int32)); np.save(f + 'val.npy', Mc.data.astype(np.float32))
        s.tptr = torch.tensor(np.load(f + 'ptr.npy'), device=dev); s.tcol = torch.tensor(np.load(f + 'col.npy'), device=dev); s.tval = torch.tensor(np.load(f + 'val.npy'), device=dev)
        ln = np.diff(d['ptr']); km = np.repeat(d['keep'], ln)
        s.cnt = torch.tensor(np.bincount(d['idx'][km], minlength=s.N), device=dev, dtype=torch.float32)
        s.pop = s.cnt / s.cnt.max()
        s.ntrain = torch.tensor(d['ntrain'], device=dev, dtype=torch.float32)
        s.has = s.ntrain > 0
        s.mark = torch.zeros(s.N, dtype=torch.bool, device=dev); s.cmap = torch.zeros(s.N, dtype=torch.int64, device=dev); s.toppop = torch.topk(s.cnt, 3000).indices

    @torch.no_grad()
    def weights(s, E, q, K=50, p=5.0, lam=1.0, beta=0.5, shrink=0.0, kap=0.0):
        """E [T,d] normalised title embeddings (or None), q LongTensor [B] title ids -> sparse (query row, title, weight)."""
        B = len(q); ar = torch.arange(B, device=dev); R = []; Cc = []; V = []
        if E is not None and K > 0:
            S = E[q] @ E.t(); S[:, ~s.has] = -1
            v, i = torch.topk(S, K, dim=1); v = v.clamp(min=0).pow(p)
            if kap > 0: v = v * (kap / (kap + s.ntrain[q]))[:, None]  # less fuzzy mass when the exact title is frequent
            R.append(ar.repeat_interleave(K)); Cc.append(i.reshape(-1)); V.append(v.reshape(-1))
        if lam > 0: R.append(ar); Cc.append(q); V.append(torch.full((B,), float(lam), device=dev))
        r = torch.cat(R); c = torch.cat(Cc); v = torch.cat(V)
        v = v * (s.ntrain[c] + shrink).clamp(min=1).pow(-beta); k = (v > 0) & s.has[c]
        return r[k], c[k], v[k]

    @torch.no_grad()
    def score(s, wq, B, seeds, b=0.0, topn=500):
        r, c, v = wq
        st = s.tptr[c]; cnt = s.tptr[c + 1] - st; tot = int(cnt.sum())
        if tot > s.MAXE and B > 1:  # too many votes for one pass: split the batch
            h = B // 2; m = r < h
            i1, s1 = s.score((r[m], c[m], v[m]), h, seeds[:h], b, topn); i2, s2 = s.score((r[~m] - h, c[~m], v[~m]), B - h, seeds[h:], b, topn)
            return torch.cat([i1, i2]), torch.cat([s1, s2])
        rep = torch.repeat_interleave(torch.arange(len(c), device=dev), cnt)
        pos = st[rep] + torch.arange(tot, device=dev) - (torch.cumsum(cnt, 0) - cnt)[rep]
        trk = s.tcol[pos].long()
        s.mark.zero_(); s.mark[trk] = True; s.mark[s.toppop] = True  # compact to the tracks touched by this batch (+ popular fallback)
        nz = s.mark.nonzero().squeeze(1); n = len(nz); s.cmap[nz] = torch.arange(n, device=dev)
        S = torch.zeros(B, n, device=dev)
        S.view(-1).index_add_(0, r[rep] * n + s.cmap[trk], v[rep] * s.tval[pos])
        del rep, pos, trk
        if b: S *= (s.cnt[nz] + 5).pow(-b)[None]
        mx = S.max(dim=1, keepdim=True).values.clamp(min=1e-20); pp = s.pop[nz]
        S.addcmul_(mx, pp[None], value=1e-5)  # tie-break / fallback by popularity
        ls = [len(x) for x in seeds]
        if sum(ls):
            qb = torch.tensor(np.repeat(np.arange(B), ls), device=dev); qt = torch.tensor(np.concatenate(seeds).astype(np.int64), device=dev)
            m = s.mark[qt]; S[qb[m], s.cmap[qt[m]]] = -1
        key, ix = torch.topk(S, topn, dim=1)
        return nz[ix], (key - 1e-5 * mx * pp[ix]).clamp(min=0)

    def run(s, E, qtid, seeds, bs=int(os.environ.get('TBS', 64)), topn=500, b=0.0, **kw):
        I = []; Sx = []
        for i in range(0, len(qtid), bs):
            q = torch.tensor(qtid[i:i + bs], device=dev, dtype=torch.int64)
            ix, sc = s.score(s.weights(E, q, **kw), len(q), seeds[i:i + bs], b=b, topn=topn)
            I.append(ix.cpu().numpy().astype(np.int32)); Sx.append(sc.cpu().numpy().astype(np.float32))
            del ix, sc; torch.cuda.empty_cache()  # keep the reserved pool small (shared GPU)
        return np.concatenate(I), np.concatenate(Sx)


class Val:
    """title-only validation on holdout queries 0..9999 (scenario 0 = official title-only; also s1)."""
    def __init__(s, d, scens=(0, 1), lo=0, hi=10000):
        h = d['h']; sel = np.array([i for i in range(lo, hi) if h['scenario'][i] in scens])
        s.sel = sel; s.scen = h['scenario'][sel]; s.qtid = d['h_tid'][sel]
        s.seeds = lists(h['seed_ptr'], h['seed_idx'], sel); s.hid = lists(h['hid_ptr'], h['hid_idx'], sel)

    def ev(s, rec, E, topn=50, name='', verbose=True, **kw):
        ix, _ = rec.run(E, s.qtid, s.seeds, topn=topn, **kw)
        _, out, nd, rc = evaluate(ix[:, :50], s.hid, s.scen, verbose=False)
        r = {SC[k]: tuple(float(x) for x in out[SC[k]]) for k in np.unique(s.scen)}
        r['mean'] = float(np.mean([r[k][2] for k in r]))
        if topn > 50: r['recall@%d' % topn] = {SC[k]: float(np.mean([np.isin(s.hid[i], ix[i]).mean() for i in np.where(s.scen == k)[0]])) for k in np.unique(s.scen)}
        s.last = (nd, rc, ix)
        if verbose: print(name, ' | '.join(f'{k}: ndcg {v[0]:.4f} rec {v[1]:.4f} hm {v[2]:.4f}' for k, v in r.items() if isinstance(v, tuple)), f"| mean {r['mean']:.4f}", r.get('recall@%d' % topn, ''), flush=True)
        return r


def tokenize(tok, titles, prefix='', maxlen=20, bs=20000):
    ids = []; am = []
    for i in range(0, len(titles), bs):
        e = tok([prefix + t for t in titles[i:i + bs]], padding='max_length', truncation=True, max_length=maxlen, return_tensors='pt')
        ids.append(e['input_ids']); am.append(e['attention_mask'])
    return torch.cat(ids), torch.cat(am)


def pool(model, ids, am):
    L = int(am.sum(1).max()); ids = ids[:, :L]; am = am[:, :L]
    hs = model(input_ids=ids, attention_mask=am).last_hidden_state
    m = am.unsqueeze(-1).to(hs.dtype)
    return (hs * m).sum(1) / m.sum(1).clamp(min=1)


@torch.no_grad()
def embed_all(model, ids, am, bs=4096):
    model.eval(); out = []
    for i in range(0, len(ids), bs):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = pool(model, ids[i:i + bs].to(dev), am[i:i + bs].to(dev))
        out.append(torch.nn.functional.normalize(z.float(), dim=1))
    return torch.cat(out)
