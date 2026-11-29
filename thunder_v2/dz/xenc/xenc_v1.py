#!/usr/bin/env python3
"""Cross-encoder (candidate-aware target attention) reranker over the C fused candidates of every query, OUT-OF-FOLD.

usage:
  python xenc.py <tag>                         # everything: pairs -> tables -> fold A & B (parallel) -> merge
                                               #   writes ~/dz/feat/<tag>_{holdout,test}_xenc.npy + <tag>_xenc_features.json
  python xenc.py <tag> pairs | tables
  python xenc.py <tag> fold A|B [--run NAME] [options]     # train on one fold, predict the other fold + validation + test
  python xenc.py <tag> merge [--run NAME] [--folds AB]     # run 'main' -> deliverables in ~/dz/feat, other runs -> ~/dz/xenc

Folds: validation = holdout rows 0..9,999 (never trained on); A = first half of the remaining rows, B = second half.
Model_A (trained on A minus a 2,000-row dev slice used for early stopping) predicts B, validation, test; Model_B likewise.
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import os, sys, json, time, math, argparse, threading, queue, subprocess, warnings

HOME = os.path.expanduser('~/dz/')
sys.path.insert(0, HOME + 'code')
FEAT, XD, PROC, NN, TT = HOME + 'feat/', HOME + 'xenc/', HOME + 'proc/', HOME + 'nn/out/', HOME + 'title/out/'
NVAL = 10000
BLOCKS = ['X', 'cooc', 'nn', 'ver']      # tabular blocks fed to the model (missing ones are skipped)
SCW = np.array([702, 682, 710, 722, 3500, 684]) / 7000
HAS_TITLE = np.array([1, 1, 0, 0, 1, 1], bool)
NB = 1 << 18          # hash buckets for artist / album ids
NPAIR = 16
NSPEC = 3             # special context tokens: scenario, title, pooled two-tower query vector
dev = 'cuda'


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('stage', nargs='?', default='all')
    ap.add_argument('fold', nargs='?', default=None)
    ap.add_argument('--run', default='main')
    ap.add_argument('--d', type=int, default=192)
    ap.add_argument('--dp', type=int, default=64)
    ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--layers', type=int, default=2)
    ap.add_argument('--enc_layers', type=int, default=2)
    ap.add_argument('--cself', type=int, default=0, help='number of candidate-set self-attention layers (listwise context)')
    ap.add_argument('--drop', type=float, default=0.1)
    ap.add_argument('--epochs', type=float, default=6)
    ap.add_argument('--bs', type=int, default=48)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=0.02)
    ap.add_argument('--loss', default='both', choices=['both', 'list', 'bce'])
    ap.add_argument('--bcew', type=float, default=20.)
    ap.add_argument('--nopair', type=int, default=0, help='ablation: drop per-pair co-occurrence features')
    ap.add_argument('--notab', type=int, default=0, help='ablation: drop tabular candidate features')
    ap.add_argument('--ntrain', type=int, default=0, help='limit number of training queries (quick tests)')
    ap.add_argument('--ndev', type=int, default=2000)
    ap.add_argument('--evals', type=int, default=2, help='dev evaluations per epoch')
    ap.add_argument('--valonly', type=int, default=0, help='ablation mode: predict only the validation rows')
    ap.add_argument('--folds', default='AB')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threads', type=int, default=1)
    return ap.parse_args()


# ----------------------------------------------------------------------------------------------- data
def build_tables(tag):
    """Compact item tables restricted to tracks that appear as candidate or seed (saves GPU memory)."""
    fi, fe = XD + tag + '_items.npy', XD + tag + '_E.npy'
    if os.path.exists(fi) and os.path.exists(fe):
        return
    t0 = time.time()
    N = len(np.load(PROC + 'track_artist.npy', mmap_mode='r'))
    used = np.zeros(N, bool)
    for which in ('holdout', 'test'):
        ca = np.load(FEAT + f'{tag}_{which}_cand.npy', mmap_mode='r')
        for a in range(0, len(ca), 5000):
            c = np.asarray(ca[a:a + 5000]).ravel()
            used[c[c >= 0]] = True
    used[np.load(PROC + 'holdout.npz')['seed_idx']] = True
    used[np.load(PROC + 'test_indices.npy')] = True
    ids = np.flatnonzero(used)
    Emm = np.load(NN + 'item_emb.npy', mmap_mode='r')
    E = np.zeros((len(ids) + 1, Emm.shape[1]), np.float16)
    for a in range(0, len(ids), 200000):
        E[1 + a:1 + a + 200000] = Emm[ids[a:a + 200000]]
    np.save(fe + '.tmp.npy', E)
    os.replace(fe + '.tmp.npy', fe)
    np.save(fi + '.tmp.npy', ids)
    os.replace(fi + '.tmp.npy', fi)
    print(f'tables: {len(ids)} items of {N}  {time.time()-t0:.0f}s', flush=True)


def load_tables(tag):
    G = lambda x, dt=None: torch.as_tensor(x, device=dev) if dt is None else torch.as_tensor(x, device=dev, dtype=dt)
    ids = np.load(XD + tag + '_items.npy')
    n = len(ids) + 1
    art = np.load(PROC + 'track_artist.npy')
    N = len(art)
    lut = np.zeros(N, np.int64)
    lut[ids] = np.arange(1, n)
    T = {'lut': G(lut), 'E': G(np.load(XD + tag + '_E.npy'))}
    cmm = np.load(PROC + 'collab_i8.npy', mmap_mode='r')
    col = np.zeros((n, cmm.shape[1]), np.int8)
    for a in range(0, len(ids), 200000):
        col[1 + a:1 + a + 200000] = cmm[ids[a:a + 200000]]
    T['col'] = G(col)
    pad = lambda x, v=0: np.concatenate([np.array([v], x.dtype), x])
    hasc = pad(np.load(PROC + 'collab_scale.npy')[ids] > 0, False)
    art = pad(art[ids].astype(np.int64), -1)
    alb = pad(np.load(PROC + 'track_album.npy')[ids].astype(np.int64), -1)
    cnt = pad(np.load(XD + 'cnt.npy')[ids].astype(np.float32), 0)
    bias = pad(np.load(NN + 'item_bias.npy')[ids].astype(np.float32), 0)
    T['hasc'] = G(hasc)
    T['artid'] = G(art)
    T['albid'] = G(alb)
    T['arth'] = G(np.where(art >= 0, 1 + (art * 2654435761) % (NB - 1), 0))
    T['albh'] = G(np.where(alb >= 0, 1 + (alb * 2654435761) % (NB - 1), 0))
    T['cnt'] = G(cnt)
    scal = np.stack([np.log1p(cnt) / 10, bias, hasc.astype(np.float32), (cnt == 0).astype(np.float32)], 1)
    scal[0] = 0
    T['scal'] = G(scal.astype(np.float32))
    T['TE'] = G(np.load(TT + 'title_emb.npy'))
    return T


class QSet:
    """One query set (holdout or test); big arrays stay memory-mapped, rows are copied batch by batch."""

    def __init__(s, tag, which):
        import pyarrow.parquet as pq
        s.which = which
        s.cand = np.load(FEAT + f'{tag}_{which}_cand.npy', mmap_mode='r')
        s.Q, s.C = s.cand.shape
        blocks = [b for b in BLOCKS if os.path.exists(FEAT + f'{tag}_holdout_{b}.npy')]
        s.tabs = [np.load(FEAT + f'{tag}_{which}_{b}.npy', mmap_mode='r') for b in blocks]
        s.fn = sum([json.load(open(FEAT + tag + ('_' if b == 'X' else '_' + b + '_') + 'features.json')) for b in blocks], [])
        s.F = sum(t.shape[2] for t in s.tabs)
        assert s.F == len(s.fn)
        s.pair = np.load(XD + f'{tag}_{which}_pair.npy', mmap_mode='r')
        s.S = s.pair.shape[2]
        t2row = {t: i for i, t in enumerate(pq.read_table(TT + 'titles.parquet')['title'].to_pylist())}
        if which == 'holdout':
            h = np.load(PROC + 'holdout.npz')
            ptr, idx = h['seed_ptr'], h['seed_idx']
            s.scen = h['scenario'].astype(np.int64)
            s.nh = np.diff(h['hid_ptr'])
            tr = pq.read_table(PROC + 'train_meta.parquet', columns=['title'])['title'].to_pylist()
            titles = [tr[p] if HAS_TITLE[sc] else None for p, sc in zip(h['pl'], s.scen)]
            s.y = np.load(FEAT + f'{tag}_{which}_y.npy', mmap_mode='r')
        else:
            ptr, idx = np.load(PROC + 'test_indptr.npy'), np.load(PROC + 'test_indices.npy')
            titles = pq.read_table(PROC + 'test_meta.parquet')['title'].to_pylist()
            s.y = None
        n = np.diff(ptr)
        if which != 'holdout':
            ht = np.array([t is not None for t in titles])
            s.scen = np.select([n == 0, n <= 2, (n <= 7) & ~ht, ~ht, n <= 17], [0, 1, 2, 3, 4], 5).astype(np.int64)
        s.nseed = n.astype(np.int64)
        s.seeds = np.full((s.Q, s.S), -1, np.int64)
        s.seeds[np.repeat(np.arange(s.Q), n), np.arange(len(idx)) - np.repeat(ptr[:-1], n)] = idx
        s.tid = np.array([t2row.get(t, -1) if t is not None else -1 for t in titles], np.int64)
        s.q = np.load(NN + f'q_{which}.npy', mmap_mode='r')
        assert len(s.q) == s.Q and len(s.tid) == s.Q and len(s.pair) == s.Q

    def batch(s, r):
        """r: sorted int array of rows"""
        sl = slice(int(r[0]), int(r[-1]) + 1) if r[-1] - r[0] + 1 == len(r) else r
        b = dict(rows=torch.from_numpy(np.asarray(r)),
                 cand=torch.from_numpy(np.asarray(s.cand[sl]).astype(np.int64)),
                 tab=torch.from_numpy(np.concatenate([np.asarray(t[sl]) for t in s.tabs], -1)),
                 pair=torch.from_numpy(np.ascontiguousarray(s.pair[sl])),
                 seeds=torch.from_numpy(s.seeds[sl]), scen=torch.from_numpy(s.scen[sl]), nseed=torch.from_numpy(s.nseed[sl]),
                 tid=torch.from_numpy(s.tid[sl]), q=torch.from_numpy(np.asarray(s.q[sl]).astype(np.float32)))
        if s.y is not None:
            b['y'] = torch.from_numpy(np.ascontiguousarray(s.y[sl]))
        return b


def prefetch(gen, n=6):
    q = queue.Queue(n)

    def work():
        try:
            for x in gen:
                q.put(x)
        finally:
            q.put(None)
    threading.Thread(target=work, daemon=True).start()
    while True:
        x = q.get()
        if x is None:
            return
        yield x


def batches(qs, rows, bs, shuffle=False, epochs=1.0, seed=0):
    rng = np.random.default_rng(seed)
    done, total = 0, int(epochs * (len(rows) // bs)) if shuffle else None
    while True:
        perm = rng.permutation(rows) if shuffle else rows
        for i in range(0, len(perm) - (bs - 1 if shuffle else 0), bs):
            yield qs.batch(np.sort(perm[i:i + bs]))
            done += 1
            if shuffle and done >= total:
                return
        if not shuffle:
            return


def gpu(b):
    return {k: v.to(dev, non_blocking=True) for k, v in b.items()}


def tab_stats(qs, rows, n=1500, seed=0):
    """Per-feature transform fitted on a sample of training rows: signed log1p for heavy-tailed features, then standardise."""
    r = np.sort(np.random.default_rng(seed).choice(rows, min(n, len(rows)), replace=False))
    x = np.concatenate([np.concatenate([np.asarray(t[r[a:a + 100]]) for t in qs.tabs], -1).astype(np.float32).reshape(-1, qs.F)
                        for a in range(0, len(r), 100)])
    x[~np.isfinite(x)] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        logm = np.nan_to_num(np.nanpercentile(np.abs(x), 99.9, axis=0)) > 20
        x = np.where(logm[None], np.sign(x) * np.log1p(np.abs(x)), x)
        mu = np.nan_to_num(np.nanmean(x, 0))
        sd = np.nan_to_num(np.nanstd(x, 0))
    sd = np.maximum(sd, 0.02 * (np.abs(mu) + 1))
    return logm, mu.astype(np.float32), sd.astype(np.float32)


# ----------------------------------------------------------------------------------------------- model
class XBlock(nn.Module):
    """Cross-attention candidates -> context tokens; attention logits get a bias computed from the pair representation,
    and the pair representation itself is pooled (attention-weighted per head + max) into the candidate state."""

    def __init__(s, d, dp, H, drop):
        super().__init__()
        s.H = H
        s.ln1 = nn.LayerNorm(d)
        s.q, s.k, s.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        s.pbias = nn.Linear(dp, H)
        s.pval = nn.Linear(dp, dp)
        s.o = nn.Linear(d + 2 * dp, d)
        s.ln2 = nn.LayerNorm(d)
        s.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))
        s.drop = nn.Dropout(drop)

    def forward(s, hc, ht, p, tmask):
        B, C, d = hc.shape
        T, H = ht.shape[1], s.H
        dh = d // H
        q = s.q(s.ln1(hc)).view(B, C, H, dh).transpose(1, 2)            # B,H,C,dh
        k = s.k(ht).view(B, T, H, dh).transpose(1, 2)                    # B,H,T,dh
        v = s.v(ht).view(B, T, H, dh).transpose(1, 2)
        att = q @ k.transpose(-1, -2) / math.sqrt(dh) + s.pbias(p).permute(0, 3, 1, 2)      # B,H,C,T
        att = att.float().masked_fill(~tmask[:, None, None, :], float('-inf')).softmax(-1).to(q.dtype)
        o1 = (att @ v).transpose(1, 2).reshape(B, C, d)
        pv = s.pval(p)                                                   # B,C,T,dp
        o2 = torch.einsum('bhct,bcthp->bchp', att, pv.view(B, C, T, H, -1)).reshape(B, C, -1)
        o3 = pv.masked_fill(~tmask[:, None, :, None], -1e4).amax(2)
        hc = hc + s.drop(s.o(torch.cat([o1, o2, o3], -1)))
        return hc + s.drop(s.ff(s.ln2(hc)))


class XEnc(nn.Module):
    def __init__(s, cfg, T, F_tab, S, norm):
        super().__init__()
        s.cfg, s.T, s.S = cfg, T, S
        d, dp, H, p = cfg['d'], cfg['dp'], cfg['heads'], cfg['drop']
        s.art, s.alb = nn.Embedding(NB, 32), nn.Embedding(NB, 16)
        nn.init.normal_(s.art.weight, std=0.05)
        nn.init.normal_(s.alb.weight, std=0.05)
        din = T['E'].shape[1] + T['col'].shape[1] + 32 + 16 + T['scal'].shape[1]
        s.item = nn.Sequential(nn.Linear(din, 2 * d), nn.GELU(), nn.Dropout(p), nn.Linear(2 * d, d))
        s.item_ln = nn.LayerNorm(d)
        if not cfg['notab']:
            s.tab = nn.Sequential(nn.Linear(2 * F_tab, 2 * d), nn.GELU(), nn.Dropout(p), nn.Linear(2 * d, d))
        s.register_buffer('logm', torch.as_tensor(norm[0]))
        s.register_buffer('mu', torch.as_tensor(norm[1]))
        s.register_buffer('sd', torch.as_tensor(norm[2]))
        s.pos_f, s.pos_b = nn.Embedding(S + 1, d), nn.Embedding(S + 1, d)
        s.scen_tok, s.scen_c, s.ttype = nn.Embedding(6, d), nn.Embedding(6, d), nn.Embedding(4, d)
        s.title = nn.Sequential(nn.Linear(T['TE'].shape[1], d), nn.GELU(), nn.Linear(d, d))
        s.qv = nn.Sequential(nn.Linear(256, d), nn.GELU(), nn.Linear(d, d))
        s.tok_ln = nn.LayerNorm(d)
        if cfg['enc_layers']:
            lay = nn.TransformerEncoderLayer(d, H, 2 * d, p, activation='gelu', batch_first=True, norm_first=True)
            s.enc = nn.TransformerEncoder(lay, cfg['enc_layers'], enable_nested_tensor=False)
        s.pk, s.pu, s.pv, s.pa, s.pb = nn.Linear(NPAIR, dp), nn.Linear(d, dp), nn.Linear(d, dp), nn.Linear(d, dp), nn.Linear(d, dp)
        s.pm = nn.Sequential(nn.Linear(dp, dp), nn.GELU())
        s.blocks = nn.ModuleList([XBlock(d, dp, H, p) for _ in range(cfg['layers'])])
        if cfg['cself']:
            s.cs = nn.ModuleList([nn.TransformerEncoderLayer(d, H, 2 * d, p, activation='gelu', batch_first=True, norm_first=True)
                                  for _ in range(cfg['cself'])])
        s.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def item_feat(s, ix):
        T = s.T
        e = T['E'][ix].float()
        col = F.normalize(T['col'][ix].float(), dim=-1)
        x = torch.cat([e * 2.5, col * 11.3, s.art(T['arth'][ix]), s.alb(T['albh'][ix]), T['scal'][ix]], -1)
        return s.item_ln(s.item(x)), F.normalize(e, dim=-1), col

    def tabfeat(s, tab):
        x = tab.float()
        miss = ~torch.isfinite(x)
        x = torch.where(miss, torch.zeros_like(x), x)
        x = torch.where(s.logm, torch.sign(x) * torch.log1p(x.abs()), x)
        x = ((x - s.mu) / s.sd).clamp(-6, 6)
        x = torch.where(miss, torch.zeros_like(x), x)
        return torch.cat([x, miss.float()], -1)

    def forward(s, b):
        T, cfg = s.T, s.cfg
        cand, seeds = b['cand'], b['seeds']
        B, C = cand.shape
        S = seeds.shape[1]
        sval = seeds >= 0
        ci = T['lut'][cand.clamp_min(0)] * (cand >= 0)
        si = T['lut'][seeds.clamp_min(0)] * sval
        hc, ec, colc = s.item_feat(ci)
        hs, es, cols = s.item_feat(si)
        scen, n = b['scen'], b['nseed']
        if not cfg['notab']:
            hc = hc + s.tab(s.tabfeat(b['tab']))
        hc = hc + s.scen_c(scen)[:, None]
        j = torch.arange(S, device=cand.device)[None, :].expand(B, S)
        back = (n[:, None] - 1 - j).clamp_min(0)
        tw = s.ttype.weight
        hs = hs + s.pos_f(j) + s.pos_b(back) + tw[3]
        tid = b['tid']
        t_tok = s.title(T['TE'][tid.clamp_min(0)].float() * 16) + tw[1]
        q_tok = s.qv(b['q'] * 0.1) + tw[2]
        s_tok = s.scen_tok(scen) + tw[0]
        tok = s.tok_ln(torch.cat([s_tok[:, None], t_tok[:, None], q_tok[:, None], hs], 1))
        one = torch.ones(B, 1, dtype=torch.bool, device=cand.device)
        tmask = torch.cat([one, (tid >= 0)[:, None], one, sval], 1)
        ht = s.enc(tok, src_key_padding_mask=~tmask) if cfg['enc_layers'] else tok
        # ---- per-pair scalar features [B,C,S,NPAIR]
        lm = b['pair'].float()
        cnt = torch.expm1(lm)
        cs = T['cnt'][si][:, None, :]
        cc = T['cnt'][ci][:, :, None]
        den = cs.clamp_min(1) * cc.clamp_min(1)
        f = [lm / 5, (cnt / cs.clamp_min(1)).clamp(0, 1).sqrt(), (cnt / cc.clamp_min(1)).clamp(0, 1).sqrt(),
             (cnt / den.sqrt()).clamp(0, 1).sqrt(), (cnt > 0).float(),
             torch.where(cnt > 0, (torch.log(cnt.clamp_min(1e-3) * 890000. / den)).clamp(-5, 12) / 5, torch.zeros_like(cnt))]
        if cfg['nopair']:
            f = [torch.zeros_like(x) for x in f]
        ac, asd = T['artid'][ci][:, :, None], T['artid'][si][:, None, :]
        bc, bsd = T['albid'][ci][:, :, None], T['albid'][si][:, None, :]
        ex = lambda x: x[:, None, :].expand(B, C, S).float()
        f += [torch.einsum('bcd,bsd->bcs', ec, es).float(), torch.einsum('bcd,bsd->bcs', colc, cols).float(),
              (T['hasc'][ci][:, :, None] & T['hasc'][si][:, None, :]).float(),
              ((ac == asd) & (ac >= 0)).float(), ((bc == bsd) & (bc >= 0)).float(),
              (torch.log1p(cs) / 10).expand(B, C, S), ex(j / S), ex(back / S), ex(back == 0), ex(T['cnt'][si] == 0)]
        P = torch.stack(f, -1) * sval[:, None, :, None]
        P = F.pad(P, (0, 0, NSPEC, 0))                                    # special tokens: all-zero pair features
        p = s.pk(P) + s.pu(hc)[:, :, None] * s.pv(ht)[:, None] + s.pa(ht)[:, None] + s.pb(hc)[:, :, None]
        p = F.gelu(p)
        p = p + s.pm(p)
        for blk in s.blocks:
            hc = blk(hc, ht, p, tmask)
        if cfg['cself']:
            for l in s.cs:
                hc = l(hc, src_key_padding_mask=(cand < 0))
        return s.head(hc).squeeze(-1)


def loss_fn(z, y, valid, kind, bcew):
    z = z.float()
    out = 0.
    if kind in ('list', 'both'):
        ls = torch.log_softmax(z.masked_fill(~valid, float('-inf')), 1)
        npos = y.sum(1)
        l = -(ls.masked_fill(~y, 0)).sum(1) / npos.clamp_min(1)
        out = out + (l * (npos > 0)).sum() / (npos > 0).sum().clamp_min(1)
    if kind in ('bce', 'both'):
        l = F.binary_cross_entropy_with_logits(z, y.float(), reduction='none')
        out = out + bcew * (l * valid).sum() / valid.sum()
    return out


DISC = 1 / np.log2(np.arange(2, 52))
CD = np.concatenate([[0], np.cumsum(DISC)])


def fast_eval(sc, y, nh, scen):
    """Same metric as common.evaluate (candidates are unique tracks, so hits = labels of the top-50)."""
    sc = np.where(np.isfinite(sc), sc, -1e9)
    top = np.argsort(-sc, 1, kind='stable')[:, :50]
    hit = np.take_along_axis(y, top, 1).astype(np.float64)
    nd = (hit * DISC).sum(1) / CD[np.minimum(nh, 50)]
    rc = hit.sum(1) / nh
    Nn = R = 0.
    out = {}
    for k in range(6):
        m = scen == k
        if m.sum() == 0:
            continue
        a, r = nd[m].mean(), rc[m].mean()
        out[k] = 2 * a * r / (a + r + 1e-12)
        Nn += SCW[k] * a
        R += SCW[k] * r
    return 2 * Nn * R / (Nn + R + 1e-12), out


@torch.no_grad()
def predict(model, qs, a, b, bs=100):
    model.eval()
    out = np.empty((b - a, qs.C), np.float32)
    i = 0
    for bt in prefetch(batches(qs, np.arange(a, b), bs)):
        bt = gpu(bt)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = model(bt)
        z = z.float().clamp(-30, 30).masked_fill(bt['cand'] < 0, float('nan'))
        out[i:i + len(z)] = z.cpu().numpy()
        i += len(z)
    return out


def run_fold(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    tag, fold, run = args.tag, args.fold, args.run
    name = f'{tag}_{run}_{fold}'
    t0 = time.time()
    build_tables(tag)
    T = load_tables(tag)
    H = QSet(tag, 'holdout')
    Q = H.Q
    half = NVAL + (Q - NVAL) // 2
    lo, hi = (NVAL, half) if fold == 'A' else (half, Q)
    olo, ohi = (half, Q) if fold == 'A' else (NVAL, half)
    dev_lo = hi - args.ndev
    train_rows = np.arange(lo, dev_lo)
    if args.ntrain:
        train_rows = train_rows[:args.ntrain]
    norm = tab_stats(H, train_rows, seed=args.seed)
    cfg = {k: getattr(args, k) for k in ('d', 'dp', 'heads', 'layers', 'enc_layers', 'cself', 'drop', 'nopair', 'notab')}
    model = XEnc(cfg, T, H.F, H.S, norm).to(dev)
    print(f'[{name}] setup {time.time()-t0:.0f}s  items {len(T["E"])}  F {H.F}  S {H.S}  train rows {len(train_rows)} [{lo},{dev_lo})  '
          f'params {sum(p.numel() for p in model.parameters())/1e6:.1f}M  args {vars(args)}', flush=True)
    emb = [p for n_, p in model.named_parameters() if n_.startswith(('art.', 'alb.'))]
    oth = [p for n_, p in model.named_parameters() if not n_.startswith(('art.', 'alb.'))]
    opt = torch.optim.AdamW([{'params': emb, 'weight_decay': 0.}, {'params': oth, 'weight_decay': args.wd}], lr=args.lr, betas=(0.9, 0.98))
    spe = len(train_rows) // args.bs
    total = int(args.epochs * spe)
    warm = min(300, total // 10)
    ev = max(1, spe // args.evals)
    yd, nhd, scd = np.asarray(H.y[dev_lo:hi]), H.nh[dev_lo:hi], H.scen[dev_lo:hi]
    yv, nhv, scv = np.asarray(H.y[:2000]), H.nh[:2000], H.scen[:2000]
    best, best_state, t1, la, ln_ = -1, None, time.time(), 0., 0
    model.train()
    for step, bt in enumerate(prefetch(batches(H, train_rows, args.bs, True, args.epochs, args.seed)), 1):
        bt = gpu(bt)
        lr = args.lr * min(1., step / warm) * (0.5 * (1 + math.cos(math.pi * min(1., step / total))))
        for g in opt.param_groups:
            g['lr'] = lr
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = model(bt)
        loss = loss_fn(z, bt['y'], bt['cand'] >= 0, args.loss, args.bcew)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        la += loss.item()
        ln_ += 1
        if step % ev == 0 or step == total:
            sd_, _ = fast_eval(predict(model, H, dev_lo, hi), yd, nhd, scd)
            sv_, _ = fast_eval(predict(model, H, 0, 2000), yv, nhv, scv)
            model.train()
            if sd_ > best:
                best = sd_
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            print(f'[{name}] step {step}/{total} ep {step/spe:.2f} loss {la/ln_:.4f} dev {sd_:.4f} val2k {sv_:.4f} lr {lr:.2e} '
                  f'{time.time()-t1:.0f}s gpu {torch.cuda.max_memory_allocated()/2**30:.1f}G', flush=True)
            la, ln_ = 0., 0
    ttrain = time.time() - t1
    model.load_state_dict(best_state)
    torch.save({'state': best_state, 'cfg': cfg, 'norm': norm, 'args': vars(args), 'dev': best, 'features': H.fn}, XD + name + '.pt')
    # ---- out-of-fold predictions
    PH = np.lib.format.open_memmap(XD + name + '_holdout.npy', 'w+', np.float32, (Q, H.C))
    PH[:] = np.nan
    PH[:NVAL] = predict(model, H, 0, NVAL)
    if not args.valonly:
        for a in range(olo, ohi, 10000):
            PH[a:min(a + 10000, ohi)] = predict(model, H, a, min(a + 10000, ohi))
    PH.flush()
    if not args.valonly:
        Tq = QSet(tag, 'test')
        np.save(XD + name + '_test.npy', predict(model, Tq, 0, Tq.Q))
    sc, det = fast_eval(np.asarray(PH[:NVAL]), np.asarray(H.y[:NVAL]), H.nh[:NVAL], H.scen[:NVAL])
    print(f'[{name}] DONE train {ttrain:.0f}s total {time.time()-t0:.0f}s best dev {best:.4f} | VAL standalone {sc:.4f} | '
          + ' '.join(f's{k}:{v:.4f}' for k, v in det.items()), flush=True)
    json.dump({'val': sc, 'val_scen': det, 'dev': best, 'train_s': ttrain, 'args': vars(args)}, open(XD + name + '_metrics.json', 'w'))


def merge(args):
    from common import evaluate, lists
    tag, run = args.tag, args.run
    dst = FEAT if run == 'main' else XD
    blk = 'xenc' if run == 'main' else 'xenc' + run
    for which in ('holdout', 'test'):
        fs = [XD + f'{tag}_{run}_{f}_{which}.npy' for f in args.folds]
        fs = [f for f in fs if os.path.exists(f)]
        if not fs:
            continue
        P = [np.load(f, mmap_mode='r') for f in fs]
        Q, C = P[0].shape
        out = np.lib.format.open_memmap(dst + f'{tag}_{which}_{blk}.npy', 'w+', np.float16, (Q, C, 2))
        for a in range(0, Q, 5000):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                m = np.nanmean(np.stack([np.asarray(p[a:a + 5000]) for p in P]), 0)
                mu = np.nanmean(m, 1, keepdims=True)
                sd = np.maximum(np.nanstd(m, 1, keepdims=True), 1e-6)
            out[a:a + 5000, :, 0] = m
            out[a:a + 5000, :, 1] = (m - mu) / sd
        out.flush()
        ca = np.load(FEAT + f'{tag}_{which}_cand.npy', mmap_mode='r')
        nan_valid = sum(int((np.isnan(np.asarray(out[a:a + 5000, :, 0])) & (np.asarray(ca[a:a + 5000]) >= 0)).sum()) for a in range(0, Q, 5000))
        print(which, 'written', out.shape, 'from', len(fs), 'fold models; valid candidates without a score:', nan_valid, flush=True)
        if which == 'holdout':
            h = np.load(PROC + 'holdout.npz')
            hid = lists(h['hid_ptr'], h['hid_idx'], range(NVAL))
            cv = np.asarray(ca[:NVAL])
            for nm, src in [('avg', None)] + [(f'model_{os.path.basename(f).split("_")[-2]}', p) for f, p in zip(fs, P)]:
                s = np.asarray(out[:NVAL, :, 0]).astype(np.float32) if src is None else np.asarray(src[:NVAL])
                s = np.where(np.isfinite(s) & (cv >= 0), s, -1e9)
                rec = np.take_along_axis(cv, np.argsort(-s, 1, kind='stable')[:, :50], 1)
                evaluate(rec, hid, h['scenario'][:NVAL], name=f'XENC standalone {run} {nm} |')
    json.dump([blk + '_logit', blk + '_z'], open(dst + f'{tag}_{blk}_features.json', 'w'))


if __name__ == '__main__':
    args = get_args()
    if args.stage == 'pairs':
        subprocess.check_call([sys.executable, XD + 'xpairs.py', args.tag])
    elif args.stage == 'tables':
        build_tables(args.tag)
    elif args.stage == 'fold':
        run_fold(args)
    elif args.stage == 'merge':
        merge(args)
    else:
        if not all(os.path.exists(XD + f'{args.tag}_{w}_pair.npy') for w in ('holdout', 'test')):
            subprocess.check_call([sys.executable, XD + 'xpairs.py', args.tag])
        build_tables(args.tag)
        extra = sys.argv[2:] if len(sys.argv) > 2 and sys.argv[2].startswith('--') else sys.argv[3:]
        ps = [subprocess.Popen([sys.executable, os.path.abspath(__file__), args.tag, 'fold', f] + extra,
                               stdout=open(XD + f'{args.tag}_{args.run}_{f}.log', 'w'), stderr=subprocess.STDOUT) for f in 'AB']
        assert all(p.wait() == 0 for p in ps), 'fold training failed, see logs in ~/dz/xenc'
        merge(args)
