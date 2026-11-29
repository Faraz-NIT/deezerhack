"""Two-tower represent-then-aggregate model: shared library (data prep, model, retrieval)."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, os, sys, zlib, unicodedata, math, time
sys.path.insert(0, os.path.expanduser('~/dz/code'))
from common import *
dev = 'cuda'
TL = 64            # max hashed title features
NB = 1 << 18       # title hash buckets
S_MAX = 30         # max seed tracks fed to the encoder
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
AC = lambda: torch.autocast('cuda', dtype=torch.bfloat16)


def load_ckpt(path, map_location='cpu'):
    """Our own checkpoints (trusted); weights_only=False because some hold a numpy scalar in the metadata."""
    return torch.load(os.path.expanduser(path), map_location=map_location, weights_only=False)


def strip_acc(t):
    return ''.join(c for c in unicodedata.normalize('NFKD', t) if not unicodedata.combining(c))


def title_feats(t):
    tn = strip_acc(t); s = '^' + tn + '$'
    f = ['T:' + t, 'N:' + tn] + ['w:' + w for w in tn.split()]
    for n in (3, 2, 4, 1):
        f += [f'{n}:' + s[i:i + n] for i in range(len(s) - n + 1)]
    return [zlib.crc32(x.encode('utf8')) % (NB - 1) + 1 for x in f[:TL]]


def title_matrix(titles):
    """list of str/None -> int64 [n,TL] (0 = pad), has_title bool [n]"""
    cache = {}; M = np.zeros((len(titles), TL), np.int64); has = np.zeros(len(titles), bool)
    for i, t in enumerate(titles):
        if t is None: continue
        f = cache.get(t)
        if f is None: f = cache[t] = title_feats(t)
        M[i, :len(f)] = f; has[i] = True
    return M, has


def prep(idmin=3, entmin=3, train=True, mm=0):
    """Everything derived from data, deterministic. Only non-holdout playlists are used for counts/training."""
    t0 = time.time()
    d = load(); h = d['h']; ptr = d['ptr']; idx = d['idx']; N = d['N']; P = len(ptr) - 1
    ln = np.diff(ptr); keep = np.ones(P, bool); keep[h['pl']] = False
    rows = np.repeat(np.arange(P), ln); m = keep[rows]; tr_items = idx[m]
    cnt = np.bincount(tr_items, minlength=N)
    art = np.load(O + 'track_artist.npy'); alb = np.load(O + 'track_album.npy'); pr = np.load(O + 'track_poprank.npy')

    def mk(ent):
        c = np.bincount(ent[tr_items] + 1, minlength=int(ent.max()) + 2)
        ok = c >= entmin; ok[0] = False
        mp = np.zeros(len(c), np.int64); mp[ok] = np.arange(ok.sum()) + 2      # 0 = rare/UNK, 1 = missing
        out = mp[ent + 1]; out[ent < 0] = 1
        return out, int(ok.sum()) + 2
    idok = cnt >= idmin; idmap = np.zeros(N, np.int64); idmap[idok] = np.arange(idok.sum()) + 1; n_id = int(idok.sum()) + 1
    artmap, n_art = mk(art); albmap, n_alb = mk(alb)
    popb = np.where(pr > 0, 1 + np.floor(2 * np.log2(np.maximum(pr, 1))).astype(np.int64), 0); n_pop = int(popb.max()) + 1
    scale = np.load(O + 'collab_scale.npy')
    D = dict(N=N, P=P, n_id=n_id, n_art=n_art, n_alb=n_alb, n_pop=n_pop, d=d, h=h, cnt=cnt, keep=keep, ln=ln)
    G = lambda x, dt=None: torch.as_tensor(x, device=dev) if dt is None else torch.as_tensor(x, device=dev, dtype=dt)
    D['idmap'] = G(idmap); D['artmap'] = G(artmap); D['albmap'] = G(albmap); D['popb'] = G(popb)
    D['collab'] = G(np.load(O + 'collab_i8.npy')); D['cscale'] = G(scale * math.sqrt(128.0), torch.float32); D['chas'] = G(scale > 0)
    if mm:   # multimodal item features: audio PCA-128 + e5 text embeddings (artist name / album title / song title, 64-d each)
        ah = np.load(O + 'audio_has.npy'); au = np.load(O + 'audio_pca128.npy', mmap_mode='r')
        sub = np.asarray(au[::50]).astype(np.float32)[ah[::50]]; sc = 1.0 / np.sqrt(sub.std(0)); sc = sc / np.sqrt(((sub * sc) ** 2).mean())
        D['audio'] = torch.as_tensor(np.load(O + 'audio_pca128.npy'), device=dev); D['audio_scale'] = G(sc, torch.float32); D['audio_has'] = G(ah)
        FD = os.path.expanduser('~/dz/nn/feat/')
        for k in ('artist', 'album', 'song'): D[k + '_txt'] = G(np.load(FD + k + '_txt64.npy'))
        assert len(D['song_txt']) == N and len(D['album_txt']) == int(alb.max()) + 1 and len(D['artist_txt']) >= int(art.max()) + 1
        D['art_raw'] = G(art.astype(np.int64)); D['alb_raw'] = G(alb.astype(np.int64)); D['cnt_t'] = G(cnt.astype(np.int32))
    if train:
        train_pl = np.where(keep & (ln >= 2))[0]
        assert not np.isin(train_pl, h['pl']).any(), 'LEAK: holdout playlist in training set'
        D['train_pl'] = G(train_pl); D['ptr'] = G(ptr); D['idx'] = G(idx); D['nnz'] = len(idx)
        ut, inv = np.unique(np.array(d['titles'], dtype=object).astype(str), return_inverse=True)
        TM, _ = title_matrix(list(ut)); D['title_ng'] = G(TM); D['pl_tid'] = G(inv.astype(np.int64))
        w = cnt.astype(np.float64) ** 0.75
        D['cdf'] = G(np.cumsum(w)); D['p75'] = w / w.sum(); D['pcnt'] = cnt / cnt.sum()
        D['lookup'] = torch.full((N,), -1, dtype=torch.int64, device=dev)
    print(f'prep done {time.time()-t0:.1f}s  N={N} n_id={n_id} n_art={n_art} n_alb={n_alb} n_pop={n_pop}', flush=True)
    return D


class SparseTable(nn.Module):
    """Embedding table with a lazy row-wise Adam (only touched rows are read/updated)."""
    def __init__(s, n, d, std=0.02):
        super().__init__()
        s.register_buffer('w', torch.randn(n, d) * std if std > 0 else torch.zeros(n, d))
        s.calls = []; s.m = None; s.v = None

    def forward(s, idx):
        if not (s.training and torch.is_grad_enabled()): return s.w[idx]
        u, inv = torch.unique(idx, return_inverse=True)
        W = s.w[u].requires_grad_()
        s.calls.append((u, W)); return F.embedding(inv, W)

    @torch.no_grad()
    def step(s, lr, t, b1=0.9, b2=0.999, eps=1e-9):
        if s.m is None: s.m = torch.zeros_like(s.w); s.v = torch.zeros_like(s.w)
        calls = [(u, W.grad) for u, W in s.calls if W.grad is not None]; s.calls = []
        if not calls: return
        if len(calls) == 1: u, g = calls[0]
        else:
            u, inv = torch.unique(torch.cat([c[0] for c in calls]), return_inverse=True)
            g = torch.zeros(len(u), s.w.shape[1], device=s.w.device).index_add_(0, inv, torch.cat([c[1] for c in calls]).float())
        m = s.m[u].mul_(b1).add_(g, alpha=1 - b1); v = s.v[u].mul_(b2).addcmul_(g, g, value=1 - b2)
        s.m[u] = m; s.v[u] = v
        c1 = 1 - b1 ** t; c2 = 1 - b2 ** t
        s.w.index_add_(0, u, m / ((v / c2).sqrt_().add_(eps)), alpha=-lr / c1)


class Model(nn.Module):
    def __init__(s, D, d=256, layers=4, heads=8, dropout=0.1, ff=4, mm=0):
        super().__init__()
        s.d = d; s.mm = mm
        # modality dropout (training only): ID dropped with prob id_rare for tracks with < rare_thr training occurrences
        s.md = dict(id_rare=0.5, rare_thr=20, col=0.15, aud=0.1, txt=0.1, ent=0.1)
        if mm:
            s.aud = nn.Sequential(nn.Linear(128, 768), nn.GELU(), nn.Linear(768, d)); s.aud_missing = nn.Parameter(torch.zeros(d))
            s.txt = nn.Sequential(nn.Linear(192, 768), nn.GELU(), nn.Linear(768, d))
            with torch.no_grad():
                for m_ in (s.aud[2], s.txt[2]): m_.weight.mul_(0.05); m_.bias.zero_()
        s.id_emb = SparseTable(D['n_id'], d)
        s.art_emb = SparseTable(D['n_art'], d)
        s.alb_emb = SparseTable(D['n_alb'], d)
        s.id_bias = SparseTable(D['n_id'], 1, std=0)
        s.pop_emb = nn.Embedding(D['n_pop'], d)
        s.pop_bias = nn.Embedding(D['n_pop'], 1)
        s.col = nn.Sequential(nn.Linear(128, 768), nn.GELU(), nn.Linear(768, d))
        s.col_missing = nn.Parameter(torch.zeros(d))
        s.ng = SparseTable(NB, d)
        s.t_ln = nn.LayerNorm(d)
        s.t_mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        s.notitle = nn.Parameter(torch.randn(d) * 0.02)
        s.cls = nn.Parameter(torch.randn(d) * 0.02)
        s.tpos = nn.Parameter(torch.randn(d) * 0.02)
        s.flag = nn.Embedding(2, d)
        s.pos = nn.Parameter(torch.randn(S_MAX, d) * 0.02)
        s.in_ln = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(d, heads, ff * d, dropout, activation='gelu', batch_first=True, norm_first=True)
        s.tr = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        s.out_ln = nn.LayerNorm(d)
        s.out = nn.Linear(d, d)
        for e in (s.pop_emb, s.flag): nn.init.normal_(e.weight, std=0.02)
        nn.init.zeros_(s.pop_bias.weight)
        with torch.no_grad(): s.col[2].weight.mul_(0.2); s.col[2].bias.zero_()
        s.D = {k: D[k] for k in ('idmap', 'artmap', 'albmap', 'popb', 'collab', 'cscale', 'chas') + (('audio', 'audio_scale', 'audio_has', 'artist_txt', 'album_txt', 'song_txt', 'art_raw', 'alb_raw', 'cnt_t') if mm else ())}

    def tables(s):
        return [s.id_emb, s.art_emb, s.alb_emb, s.id_bias, s.ng]

    def dense_params(s):
        return list(s.parameters())

    def item_vec(s, ids, id_drop=0.0):
        D = s.D; tr = s.training and id_drop > 0; md = s.md
        R = lambda p: torch.rand(ids.shape, device=ids.device) < p
        iid = D['idmap'][ids]
        if tr:
            if s.mm: iid = iid.masked_fill(torch.rand(ids.shape, device=ids.device) < torch.where(D['cnt_t'][ids] < md['rare_thr'], md['id_rare'], id_drop), 0)
            else: iid = iid.masked_fill(R(id_drop), 0)
        c = D['collab'][ids].float() * D['cscale'][ids].unsqueeze(-1)
        cv = s.col(c); chas = D['chas'][ids]
        am = D['artmap'][ids]; bm = D['albmap'][ids]
        if tr and s.mm:
            chas = chas & ~R(md['col']); am = am.masked_fill(R(md['ent']), 0); bm = bm.masked_fill(R(md['ent']), 0)
        cv = torch.where(chas.unsqueeze(-1), cv.float(), s.col_missing.float())
        pb = D['popb'][ids]
        v = s.id_emb(iid) + s.art_emb(am) + s.alb_emb(bm) + s.pop_emb(pb).float() + cv
        if s.mm:
            ahas = D['audio_has'][ids]
            if tr: ahas = ahas & ~R(md['aud'])
            av = s.aud((D['audio'][ids].float() * D['audio_scale']).clamp(-8, 8))
            ar = D['art_raw'][ids]; al = D['alb_raw'][ids]
            t = torch.cat([D['artist_txt'][ar.clamp(min=0)] * (ar >= 0).unsqueeze(-1), D['album_txt'][al.clamp(min=0)] * (al >= 0).unsqueeze(-1), D['song_txt'][ids]], -1).float()
            if tr: t = t * (~R(md['txt'])).unsqueeze(-1)
            v = v + torch.where(ahas.unsqueeze(-1), av.float(), s.aud_missing.float()) + s.txt(t).float()
        b = s.id_bias(iid).squeeze(-1) + s.pop_bias(pb).squeeze(-1).float()
        return v, b

    def title_vec(s, tfeat):
        e = (s.ng(tfeat) * (tfeat > 0).unsqueeze(-1)).sum(1)
        n = (tfeat > 0).sum(1, keepdim=True).clamp(min=1).float()
        e = s.t_ln(e / n.sqrt())
        return e + s.t_mlp(e)

    def encode(s, seeds, smask, tfeat, has_title, is_rand, id_drop=0.0):
        B, S = seeds.shape
        v, _ = s.item_vec(seeds, id_drop)
        x = s.in_ln(v) + s.pos[:S].unsqueeze(0)
        tv = s.title_vec(tfeat).float()
        tt = torch.where(has_title.unsqueeze(1), tv, s.notitle.float().unsqueeze(0).expand(B, -1)) + s.tpos
        cls = s.cls.unsqueeze(0) + s.flag(is_rand.long())
        X = torch.cat([cls.unsqueeze(1).float(), tt.unsqueeze(1), x.float()], 1)
        pad = torch.cat([torch.zeros(B, 2, dtype=torch.bool, device=seeds.device), ~smask], 1)
        H = s.tr(X, src_key_padding_mask=pad)
        return s.out(s.out_ln(H[:, 0]))


def build(ca, train=False):
    """(D, model) for a checkpoint's / run's argument dict."""
    D = prep(idmin=ca['idmin'], entmin=ca.get('entmin', 3), train=train, mm=ca.get('mm', 0))
    return D, Model(D, ca['d'], ca['layers'], ca['heads'], ca['dropout'], mm=ca.get('mm', 0)).to(dev)


@torch.no_grad()
def all_items(model, N, chunk=1 << 18):
    """-> E16 [N,d+1] float16 (last column = bias), bias32 [N]"""
    d = model.d; E = torch.empty(N, d + 1, dtype=torch.float16, device=dev); bias = torch.empty(N, device=dev)
    for i in range(0, N, chunk):
        ids = torch.arange(i, min(N, i + chunk), device=dev)
        with AC(): v, b = model.item_vec(ids)
        E[i:i + len(ids), :d] = v.half(); E[i:i + len(ids), d] = b.half(); bias[i:i + len(ids)] = b.float()
    return E, bias


@torch.no_grad()
def encode_queries(model, seed_lists, titles, bs=2048):
    n = len(seed_lists); S = max(1, max(len(x) for x in seed_lists)); assert S <= S_MAX
    seeds = np.zeros((n, S), np.int64); sm = np.zeros((n, S), bool)
    for i, x in enumerate(seed_lists): seeds[i, :len(x)] = x; sm[i, :len(x)] = True
    TM, has = title_matrix(titles); is_rand = np.array([len(x) == 25 for x in seed_lists])
    Q = []
    for i in range(0, n, bs):
        T = lambda a: torch.as_tensor(a[i:i + bs], device=dev)
        with AC(): q = model.encode(T(seeds), T(sm), T(TM), T(has), T(is_rand))
        Q.append(q.float())
    return torch.cat(Q)


@torch.no_grad()
def retrieve(Q, E, bias, seed_lists, M, bs=256, pad=32):
    """score = q @ E[:, :d].float().T + bias ; returns top-M (seeds excluded), exact float32 scores.
    Robust to transient CUDA OOM (other jobs share the GPU): frees the cache, halves the chunk and retries."""
    d = Q.shape[1]; n = len(Q); IX = np.empty((n, M), np.int32); SC = np.empty((n, M), np.float32)
    i = 0; fails = 0
    while i < n:
        Sx = ix = ex = None
        try:
            q = Q[i:i + bs]; b = len(q)
            qa = torch.cat([q, torch.ones(b, 1, device=dev)], 1).half()
            Sx = qa @ E.T
            sl = seed_lists[i:i + b]; rows = np.repeat(np.arange(b), [len(x) for x in sl])
            if len(rows):
                Sx[torch.as_tensor(rows, device=dev), torch.as_tensor(np.concatenate(sl).astype(np.int64), device=dev)] = -float('inf')
            _, ix = torch.topk(Sx, M + pad, dim=1)
            Sx = None
            ex = torch.einsum('bkd,bd->bk', E[ix][:, :, :d].float(), q) + bias[ix]
            o = ex.argsort(1, descending=True)[:, :M]
            IX[i:i + b] = ix.gather(1, o).cpu().numpy(); SC[i:i + b] = ex.gather(1, o).cpu().numpy()
            i += b
        except torch.OutOfMemoryError:
            fails += 1
            if fails > 12: raise
            Sx = ix = ex = None; torch.cuda.empty_cache(); bs = max(8, bs // 2); time.sleep(3)
            print(f'  retrieve: CUDA OOM -> retry with chunk {bs}', flush=True)
    return IX, SC


def holdout_queries(D, sel):
    h = D['h']; titles = D['d']['titles']
    seeds = lists(h['seed_ptr'], h['seed_idx'], sel); hid = lists(h['hid_ptr'], h['hid_idx'], sel)
    scen = h['scenario'][np.asarray(list(sel))]
    tt = [titles[p] if HAS_TITLE[s] else None for p, s in zip(h['pl'][np.asarray(list(sel))], scen)]
    return seeds, tt, hid, scen
