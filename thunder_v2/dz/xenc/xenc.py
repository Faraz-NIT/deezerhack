#!/usr/bin/env python3
"""Cross-encoder (candidate-aware target attention) reranker over the C fused candidates of every query, OUT-OF-FOLD.

usage:
  python xenc.py <tag> [--block xenc2 --write 1] [options]   # everything: pairs -> tables -> K fold models (x seeds) -> merge
        --write 1 puts <tag>_{holdout,test}_<block>.npy + <tag>_<block>_features.json into ~/dz/feat, otherwise into ~/dz/xenc
  python xenc.py <tag> pairs | tables
  python xenc.py <tag> fold <k> [--nfold K --seed s --run NAME] [options]   # one fold model
  python xenc.py <tag> merge [--run NAME --block B --write 1]

Protocol: validation = holdout rows 0..9,999 (never trained on). The remaining rows are cut into K contiguous folds.
Fold model k trains on the other K-1 folds (minus a random 2,000-row dev slice used only for checkpoint selection) and predicts
fold k (out-of-fold), the validation rows and the test queries. Validation / test scores = mean over all fold models.
(K=2: fold 0 = rows 10,000..59,999 is predicted by the model trained on 60,000..109,999 and vice versa.)
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import os, sys, json, time, math, argparse, threading, queue, subprocess, warnings, glob

HOME = os.path.expanduser('~/dz/')
sys.path.insert(0, HOME + 'code')
FEAT, XD, PROC, TT = HOME + 'feat/', HOME + 'xenc/', HOME + 'proc/', HOME + 'title/out/'
NVAL = 10000
SCW = np.array([702, 682, 710, 722, 3500, 684]) / 7000
HAS_TITLE = np.array([1, 1, 0, 0, 1, 1], bool)
NB = 1 << 18          # hash buckets for artist / album ids
NSPEC = 3             # special context tokens: scenario, title, pooled two-tower query vector
dev = 'cuda'
MODEL_KEYS = ('d', 'dp', 'heads', 'layers', 'enc_layers', 'cself', 'twopass', 'topn', 'drop', 'idrop', 'entdim', 'nopair', 'notab', 'qdot', 'qnorm', 'scond')


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('stage', nargs='?', default='all')
    ap.add_argument('fold', nargs='?', type=int, default=0)
    ap.add_argument('--run', default='main')
    ap.add_argument('--block', default='xenc2', help='name of the feature block written by merge')
    ap.add_argument('--write', type=int, default=0, help='1: merge writes the block into ~/dz/feat (deliverable)')
    ap.add_argument('--blocks', default='X,cooc,nn,ver,seqsc', help='tabular blocks fed to the model (missing ones are skipped)')
    ap.add_argument('--embdir', default=HOME + 'nn/out/', help='directory with item_emb.npy, item_bias.npy, q_{holdout,test}.npy')
    ap.add_argument('--embkey', default='', help='cache key of the extracted embedding table (change it when embdir content changes)')
    ap.add_argument('--audio', type=int, default=1, help='use ~/dz/proc/audio_pca128.npy if present')
    ap.add_argument('--nfold', type=int, default=2)
    ap.add_argument('--seeds', default='0', help="'all' stage: comma separated seeds per fold")
    ap.add_argument('--par', type=int, default=2, help="'all' stage: fold processes run in parallel")
    # model
    ap.add_argument('--d', type=int, default=192)
    ap.add_argument('--dp', type=int, default=64)
    ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--layers', type=int, default=2)
    ap.add_argument('--enc_layers', type=int, default=2)
    ap.add_argument('--cself', type=int, default=0, help='number of candidate-set self-attention layers (listwise context)')
    ap.add_argument('--twopass', type=int, default=0, help='1: self-attention runs after a first-pass score which it gets as input')
    ap.add_argument('--topn', type=int, default=0, help='twopass: self-attention only over the top-N first-pass candidates (0 = all)')
    ap.add_argument('--drop', type=float, default=0.1)
    ap.add_argument('--idrop', type=float, default=0.0, help='dropout on the raw item feature vector')
    ap.add_argument('--entdim', type=int, default=32, help='hashed artist embedding dim (album = half); 0 disables both')
    ap.add_argument('--qdot', type=int, default=0, help='1: explicit two-tower score q.e_c + bias (raw, z, rank) as candidate features')
    ap.add_argument('--qnorm', type=int, default=0, help='1: add within-query z-score of every tabular feature + its per-query mean')
    ap.add_argument('--scond', type=int, default=0, help='1: scenario-specific FiLM on the candidate state + scenario-specific output heads')
    ap.add_argument('--full', type=int, default=0, help='1: final refit on ALL holdout rows (validation included), fixed epochs, test predictions only')
    ap.add_argument('--nopair', type=int, default=0, help='ablation: drop per-pair co-occurrence features')
    ap.add_argument('--notab', type=int, default=0, help='ablation: drop tabular candidate features')
    # training
    ap.add_argument('--epochs', type=float, default=3)
    ap.add_argument('--bs', type=int, default=48)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=0.02)
    ap.add_argument('--ema', type=float, default=0.999, help='EMA decay of the weights used for evaluation / prediction (0 = off)')
    ap.add_argument('--loss', default='both', choices=['both', 'list', 'bce', 'lambda'])
    ap.add_argument('--bcew', type=float, default=20.)
    ap.add_argument('--lamw', type=float, default=0., help='weight of the NDCG@50/Recall@50 lambda pair loss added to --loss')
    ap.add_argument('--ntrain', type=int, default=0, help='limit number of training queries (quick tests)')
    ap.add_argument('--ndev', type=int, default=2000)
    ap.add_argument('--evals', type=int, default=2, help='dev evaluations per epoch')
    ap.add_argument('--valonly', type=int, default=0, help='experiment mode: predict only the validation rows')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threads', type=int, default=1)
    return ap.parse_args()


# ----------------------------------------------------------------------------------------------- data
def build_tables(args):
    """Compact item tables restricted to tracks that appear as candidate or seed (saves GPU memory) + copies of the
    two-tower query vectors, so that a fold model never mixes two versions of the retriever."""
    tag, key, ed = args.tag, args.embkey, args.embdir
    fi, fe = XD + tag + '_items.npy', XD + f'{tag}_E{key}.npy'
    t0 = time.time()
    if not os.path.exists(fi):
        N = len(np.load(PROC + 'track_artist.npy', mmap_mode='r'))
        used = np.zeros(N, bool)
        for which in ('holdout', 'test'):
            ca = np.load(FEAT + f'{tag}_{which}_cand.npy', mmap_mode='r')
            for a in range(0, len(ca), 5000):
                c = np.asarray(ca[a:a + 5000]).ravel()
                used[c[c >= 0]] = True
        used[np.load(PROC + 'holdout.npz')['seed_idx']] = True
        used[np.load(PROC + 'test_indices.npy')] = True
        np.save(fi + '.tmp.npy', np.flatnonzero(used))
        os.replace(fi + '.tmp.npy', fi)
    ids = np.load(fi)
    if not os.path.exists(fe):
        Emm = np.load(ed + 'item_emb.npy', mmap_mode='r')
        E = np.zeros((len(ids) + 1, Emm.shape[1]), np.float16)
        for a in range(0, len(ids), 200000):
            E[1 + a:1 + a + 200000] = Emm[ids[a:a + 200000]]
        np.save(fe + '.tmp.npy', E)
        os.replace(fe + '.tmp.npy', fe)
        print(f'tables: {len(ids)} items  {time.time()-t0:.0f}s', flush=True)
    for nm, src in [('bias', 'item_bias.npy'), ('qholdout', 'q_holdout.npy'), ('qtest', 'q_test.npy')]:
        f = XD + f'{tag}_{nm}{key}.npy'
        if not os.path.exists(f):
            x = np.load(ed + src)
            np.save(f + '.tmp.npy', x[ids].astype(np.float32) if nm == 'bias' else x.astype(np.float32))
            os.replace(f + '.tmp.npy', f)


def load_tables(args):
    tag, key = args.tag, args.embkey
    G = lambda x, dt=None: torch.as_tensor(x, device=dev) if dt is None else torch.as_tensor(x, device=dev, dtype=dt)
    ids = np.load(XD + tag + '_items.npy')
    n = len(ids) + 1
    art = np.load(PROC + 'track_artist.npy')
    N = len(art)
    lut = np.zeros(N, np.int64)
    lut[ids] = np.arange(1, n)
    T = {'lut': G(lut), 'E': G(np.load(XD + f'{tag}_E{key}.npy'))}

    def gather(path, dt):
        mm = np.load(path, mmap_mode='r')
        out = np.zeros((n, mm.shape[1]), dt)
        for a in range(0, len(ids), 200000):
            out[1 + a:1 + a + 200000] = mm[ids[a:a + 200000]]
        return out
    T['col'] = G(gather(PROC + 'collab_i8.npy', np.int8))
    pad = lambda x, v=0: np.concatenate([np.array([v], x.dtype), x])
    hasc = pad(np.load(PROC + 'collab_scale.npy')[ids] > 0, False)
    art = pad(art[ids].astype(np.int64), -1)
    alb = pad(np.load(PROC + 'track_album.npy')[ids].astype(np.int64), -1)
    cnt = pad(np.load(XD + 'cnt.npy')[ids].astype(np.float32), 0)
    bias = pad(np.load(XD + f'{tag}_bias{key}.npy').astype(np.float32), 0)
    T['hasc'] = G(hasc)
    T['artid'] = G(art)
    T['albid'] = G(alb)
    T['arth'] = G(np.where(art >= 0, 1 + (art * 2654435761) % (NB - 1), 0))
    T['albh'] = G(np.where(alb >= 0, 1 + (alb * 2654435761) % (NB - 1), 0))
    T['cnt'] = G(cnt)
    scal = [np.log1p(cnt) / 10, bias, hasc.astype(np.float32), (cnt == 0).astype(np.float32)]
    fa = PROC + 'audio_pca128.npy'
    if args.audio and os.path.exists(fa) and os.path.exists(PROC + 'audio_has.npy'):
        hasa = pad(np.load(PROC + 'audio_has.npy')[ids].astype(bool), False)
        A = gather(fa, np.float16)
        A[~hasa] = 0
        T['aud'] = G(A)
        T['hasa'] = G(hasa)
        scal.append(hasa.astype(np.float32))
    scal = np.stack(scal, 1).astype(np.float32)
    scal[0] = 0
    T['scal'] = G(scal)
    T['TE'] = G(np.load(TT + 'title_emb.npy'))
    T['qdim'] = np.load(XD + f'{tag}_qholdout{key}.npy', mmap_mode='r').shape[1]
    return T


class QSet:
    """One query set (holdout or test); big arrays stay memory-mapped, rows are copied batch by batch."""

    def __init__(s, args, which):
        import pyarrow.parquet as pq
        tag = args.tag
        s.which = which
        s.cand = np.load(FEAT + f'{tag}_{which}_cand.npy', mmap_mode='r')
        s.Q, s.C = s.cand.shape
        s.blocks = [b for b in args.blocks.split(',') if os.path.exists(FEAT + f'{tag}_holdout_{b}.npy')]
        s.tabs = [np.load(FEAT + f'{tag}_{which}_{b}.npy', mmap_mode='r') for b in s.blocks]
        s.fn = sum([json.load(open(FEAT + tag + ('_' if b == 'X' else '_' + b + '_') + 'features.json')) for b in s.blocks], [])
        s.F = sum(t.shape[2] for t in s.tabs)
        assert s.F == len(s.fn)
        s.pair = np.load(XD + f'{tag}_{which}_pair.npy', mmap_mode='r')
        s.S = s.pair.shape[2]
        t2row = {t: i for i, t in enumerate(pq.read_table(TT + 'titles.parquet')['title'].to_pylist())}
        if which == 'holdout':
            h = np.load(PROC + 'holdout.npz')
            ptr, idx = h['seed_ptr'], h['seed_idx']
            s.scen = h['scenario'].astype(np.int64)
            s.nh = np.diff(h['hid_ptr']).astype(np.int64)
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
            s.nh = np.ones(s.Q, np.int64)
        s.nseed = n.astype(np.int64)
        s.seeds = np.full((s.Q, s.S), -1, np.int64)
        s.seeds[np.repeat(np.arange(s.Q), n), np.arange(len(idx)) - np.repeat(ptr[:-1], n)] = idx
        s.tid = np.array([t2row.get(t, -1) if t is not None else -1 for t in titles], np.int64)
        s.q = np.load(XD + f'{tag}_q{which}{args.embkey}.npy', mmap_mode='r')
        assert len(s.q) == s.Q and len(s.tid) == s.Q and len(s.pair) == s.Q

    def batch(s, r):
        """r: sorted int array of rows"""
        sl = slice(int(r[0]), int(r[-1]) + 1) if r[-1] - r[0] + 1 == len(r) else r
        b = dict(cand=torch.from_numpy(np.asarray(s.cand[sl]).astype(np.int64)),
                 tab=torch.from_numpy(np.concatenate([np.asarray(t[sl]) for t in s.tabs], -1)),
                 pair=torch.from_numpy(np.array(s.pair[sl])),
                 seeds=torch.from_numpy(s.seeds[sl]), scen=torch.from_numpy(s.scen[sl]), nseed=torch.from_numpy(s.nseed[sl]),
                 nh=torch.from_numpy(s.nh[sl]), tid=torch.from_numpy(s.tid[sl]), q=torch.from_numpy(np.array(s.q[sl], np.float32)))
        if s.y is not None:
            b['y'] = torch.from_numpy(np.array(s.y[sl]))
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
        s.aud = 'aud' in T
        s.npair = 16 + 2 * s.aud
        ed = cfg['entdim']
        if ed:
            s.art, s.alb = nn.Embedding(NB, ed), nn.Embedding(NB, ed // 2)
            nn.init.normal_(s.art.weight, std=0.05)
            nn.init.normal_(s.alb.weight, std=0.05)
        din = T['E'].shape[1] + T['col'].shape[1] + (ed + ed // 2 if ed else 0) + T['scal'].shape[1] + (T['aud'].shape[1] if s.aud else 0)
        s.idrop = nn.Dropout(cfg['idrop'])
        s.item = nn.Sequential(nn.Linear(din, 2 * d), nn.GELU(), nn.Dropout(p), nn.Linear(2 * d, d))
        s.item_ln = nn.LayerNorm(d)
        if not cfg['notab']:
            s.tab = nn.Sequential(nn.Linear((4 if cfg['qnorm'] else 2) * F_tab, 2 * d), nn.GELU(), nn.Dropout(p), nn.Linear(2 * d, d))
        s.register_buffer('logm', torch.as_tensor(norm[0]))
        s.register_buffer('mu', torch.as_tensor(norm[1]))
        s.register_buffer('sd', torch.as_tensor(norm[2]))
        s.pos_f, s.pos_b = nn.Embedding(S + 1, d), nn.Embedding(S + 1, d)
        s.scen_tok, s.scen_c, s.ttype = nn.Embedding(6, d), nn.Embedding(6, d), nn.Embedding(4, d)
        s.title = nn.Sequential(nn.Linear(T['TE'].shape[1], d), nn.GELU(), nn.Linear(d, d))
        s.qv = nn.Sequential(nn.Linear(T['qdim'], d), nn.GELU(), nn.Linear(d, d))
        if cfg['qdot']:
            s.qd = nn.Sequential(nn.Linear(3, d), nn.GELU(), nn.Linear(d, d))
        s.tok_ln = nn.LayerNorm(d)
        mk = lambda: nn.TransformerEncoderLayer(d, H, 2 * d, p, activation='gelu', batch_first=True, norm_first=True)
        if cfg['enc_layers']:
            s.enc = nn.TransformerEncoder(mk(), cfg['enc_layers'], enable_nested_tensor=False)
        s.pk, s.pu, s.pv, s.pa, s.pb = nn.Linear(s.npair, dp), nn.Linear(d, dp), nn.Linear(d, dp), nn.Linear(d, dp), nn.Linear(d, dp)
        s.pm = nn.Sequential(nn.Linear(dp, dp), nn.GELU())
        s.blocks = nn.ModuleList([XBlock(d, dp, H, p) for _ in range(cfg['layers'])])
        s.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        if cfg['scond']:
            s.film = nn.ModuleList([nn.Embedding(6, d) for _ in range(4)])       # (gain, shift) before the blocks and before the heads
            for e in s.film:
                nn.init.zeros_(e.weight)
            s.sheads = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1)) for _ in range(6)])
            for hd in s.sheads:
                nn.init.zeros_(hd[-1].weight)
                nn.init.zeros_(hd[-1].bias)
        if cfg['cself']:
            s.cs = nn.ModuleList([mk() for _ in range(cfg['cself'])])
            if cfg['twopass']:
                s.sf = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
                s.head2 = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
                nn.init.zeros_(s.head2[-1].weight)
                nn.init.zeros_(s.head2[-1].bias)

    def item_feat(s, ix):
        T = s.T
        e = T['E'][ix].float()
        col = F.normalize(T['col'][ix].float(), dim=-1)
        x = [e * 2.5, col * 11.3, T['scal'][ix]]
        if s.cfg['entdim']:
            x += [s.art(T['arth'][ix]), s.alb(T['albh'][ix])]
        au = None
        if s.aud:
            au = F.normalize(T['aud'][ix].float(), dim=-1)
            x.append(au * 11.3)
        return s.item_ln(s.item(s.idrop(torch.cat(x, -1)))), e, col, au

    def tabfeat(s, tab, valid):
        x = tab.float()
        miss = ~torch.isfinite(x)
        x = torch.where(miss, torch.zeros_like(x), x)
        x = torch.where(s.logm, torch.sign(x) * torch.log1p(x.abs()), x)
        x = ((x - s.mu) / s.sd).clamp(-6, 6)
        x = torch.where(miss, torch.zeros_like(x), x)
        if not s.cfg['qnorm']:
            return torch.cat([x, miss.float()], -1)
        ok = (~miss & valid[:, :, None]).float()                         # listwise context: position of the candidate inside its own candidate set
        n = ok.sum(1, keepdim=True).clamp_min(1)
        mu = (x * ok).sum(1, keepdim=True) / n
        sd = (((x - mu) ** 2 * ok).sum(1, keepdim=True) / n).sqrt().clamp_min(1e-3)
        return torch.cat([x, miss.float(), ((x - mu) / sd).clamp(-6, 6) * ok, mu.expand_as(x)], -1)

    def forward(s, b):
        """returns (final logits [B,C], first-pass logits or None)"""
        T, cfg = s.T, s.cfg
        cand, seeds = b['cand'], b['seeds']
        B, C = cand.shape
        S = seeds.shape[1]
        sval, valid = seeds >= 0, cand >= 0
        ci = T['lut'][cand.clamp_min(0)] * valid
        si = T['lut'][seeds.clamp_min(0)] * sval
        hc, ec, colc, auc = s.item_feat(ci)
        hs, es, cols, aus = s.item_feat(si)
        if cfg['qdot']:
            qd = (torch.einsum('bcd,bd->bc', ec, b['q']).float() + T['scal'][ci][..., 1]) * valid
            nv = valid.sum(1, keepdim=True).clamp_min(1)
            mu = qd.sum(1, keepdim=True) / nv
            sd = (((qd - mu) ** 2 * valid).sum(1, keepdim=True) / nv).sqrt().clamp_min(1e-3)
            rk = qd.masked_fill(~valid, -1e4).argsort(1, descending=True).argsort(1).float()
            hc = hc + s.qd(torch.stack([qd / 10, (qd - mu) / sd, torch.log1p(rk) / 6], -1))
        ec, es = F.normalize(ec, dim=-1), F.normalize(es, dim=-1)
        scen, n = b['scen'], b['nseed']
        if not cfg['notab']:
            hc = hc + s.tab(s.tabfeat(b['tab'], valid))
        hc = hc + s.scen_c(scen)[:, None]
        if cfg['scond']:
            hc = hc * (1 + s.film[0](scen)[:, None]) + s.film[1](scen)[:, None]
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
        # ---- per-pair scalar features [B,C,S,npair]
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
        if s.aud:
            f += [torch.einsum('bcd,bsd->bcs', auc, aus).float(), (T['hasa'][ci][:, :, None] & T['hasa'][si][:, None, :]).float()]
        P = torch.stack(f, -1) * sval[:, None, :, None]
        P = F.pad(P, (0, 0, NSPEC, 0))                                    # special tokens: all-zero pair features
        p = s.pk(P) + s.pu(hc)[:, :, None] * s.pv(ht)[:, None] + s.pa(ht)[:, None] + s.pb(hc)[:, :, None]
        p = F.gelu(p)
        p = p + s.pm(p)
        for blk in s.blocks:
            hc = blk(hc, ht, p, tmask)
        if cfg['cself'] and not cfg['twopass']:
            for l in s.cs:
                hc = l(hc, src_key_padding_mask=~valid)
        if cfg['scond']:
            hc = hc * (1 + s.film[2](scen)[:, None]) + s.film[3](scen)[:, None]
        z1 = s.head(hc).squeeze(-1)
        if cfg['scond']:
            zs = torch.stack([hd(hc).squeeze(-1) for hd in s.sheads], 0)                     # [6,B,C]
            z1 = z1 + zs.gather(0, scen[None, :, None].expand(1, B, C))[0]
        if not (cfg['cself'] and cfg['twopass']):
            return z1, None
        # ---- second pass: candidates see each other and the first-pass scores
        zd = z1.detach().float().masked_fill(~valid, -30.)
        nv = valid.sum(1, keepdim=True).clamp_min(1)
        mu = (zd * valid).sum(1, keepdim=True) / nv
        sd = (((zd - mu) ** 2 * valid).sum(1, keepdim=True) / nv).sqrt().clamp_min(1e-3)
        rk = zd.argsort(1, descending=True).argsort(1).float()
        sf = torch.stack([zd / 5, (zd - mu) / sd, torch.log1p(rk) / 6, (rk < 50).float(), torch.sigmoid(zd)], -1)
        h2 = hc + s.sf(sf)
        N = cfg['topn']
        if N and N < C:
            ix = zd.topk(N, 1).indices
            h2 = h2.gather(1, ix[:, :, None].expand(-1, -1, h2.shape[-1]))
            pm = ~valid.gather(1, ix)
        else:
            pm = ~valid
        for l in s.cs:
            h2 = l(h2, src_key_padding_mask=pm)
        dl = s.head2(h2).squeeze(-1).to(z1.dtype)
        if N and N < C:
            dl = torch.zeros_like(z1).scatter(1, ix, dl)
        return z1 + dl, z1


def base_loss(z, y, valid, kind, bcew):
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


def lambda_loss(z, y, valid, nh, k=50, eps=0.01):
    """LambdaRank-style pairwise logistic loss; a (positive, negative) pair is weighted by the change of
    NDCG@50 + Recall@50 (the two halves of the competition metric) caused by swapping the two in the current ranking."""
    zf = z.masked_fill(~valid, -1e4)
    rank = zf.argsort(1, descending=True).argsort(1)
    intop = rank < k
    disc = torch.where(intop, 1 / torch.log2(rank.float() + 2), torch.zeros_like(zf))
    idcg = CDT.to(z.device)[nh.clamp(max=k)].clamp_min(1e-6)
    w = (disc[:, :, None] - disc[:, None, :]).abs() / idcg[:, None, None]
    w = w + (intop[:, :, None] != intop[:, None, :]).float() / nh.clamp_min(1)[:, None, None].float() + eps
    pm = (y[:, :, None] & (~y & valid)[:, None, :]).float()          # [B, i=pos, j=neg]
    w = w * pm
    l = F.softplus(zf[:, None, :] - zf[:, :, None])
    return ((w * l).sum((1, 2)) / w.sum((1, 2)).clamp_min(1e-6)).mean()


def total_loss(z, bt, args):
    z = z.float()
    valid = bt['cand'] >= 0
    if args.loss == 'lambda':
        return lambda_loss(z, bt['y'], valid, bt['nh'])
    l = base_loss(z, bt['y'], valid, args.loss, args.bcew)
    if args.lamw > 0:
        l = l + args.lamw * lambda_loss(z, bt['y'], valid, bt['nh'])
    return l


DISC = 1 / np.log2(np.arange(2, 52))
CD = np.concatenate([[0], np.cumsum(DISC)])
CDT = torch.tensor(CD, dtype=torch.float32)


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
def predict(model, qs, rows, bs=100):
    model.eval()
    out = np.empty((len(rows), qs.C), np.float32)
    i = 0
    for bt in prefetch(batches(qs, rows, bs)):
        bt = gpu(bt)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z, _ = model(bt)
        z = z.float().clamp(-30, 30).masked_fill(bt['cand'] < 0, float('nan'))
        out[i:i + len(z)] = z.cpu().numpy()
        i += len(z)
    return out


class EMA:
    def __init__(s, model, decay):
        s.decay, s.n = decay, 0
        s.sh = {k: v.detach().clone() for k, v in model.state_dict().items() if v.dtype.is_floating_point}

    @torch.no_grad()
    def update(s, model):
        s.n += 1
        d = min(s.decay, (1 + s.n) / (10 + s.n))
        for k, v in model.state_dict().items():
            if k in s.sh:
                s.sh[k].lerp_(v.detach(), 1 - d)

    @torch.no_grad()
    def swap(s, model):
        for k, v in model.state_dict().items():
            if k in s.sh:
                t = v.detach().clone()
                v.copy_(s.sh[k])
                s.sh[k].copy_(t)


def fold_rows(Q, K, k):
    b = NVAL + (Q - NVAL) * np.arange(K + 1) // K
    return int(b[k]), int(b[k + 1])


def mname(args, k=None, seed=None):
    return f'{args.tag}_{args.run}_f{args.fold if k is None else k}of{args.nfold}_s{args.seed if seed is None else seed}'


def run_fold(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    name = mname(args) if not args.full else f'{args.tag}_{args.run}_full_s{args.seed}'
    t0 = time.time()
    build_tables(args)
    T = load_tables(args)
    H = QSet(args, 'holdout')
    Q = H.Q
    lo, hi = fold_rows(Q, args.nfold, args.fold)                      # rows predicted out-of-fold by this model
    rest = np.concatenate([np.arange(NVAL, lo), np.arange(hi, Q)])    # never contains validation rows
    assert rest.min() >= NVAL and not ((rest >= lo) & (rest < hi)).any()
    dev_rows = np.sort(np.random.default_rng(1000 + args.fold).choice(rest, args.ndev, replace=False))
    train_rows = np.setdiff1d(rest, dev_rows)
    if args.full:                                                     # final refit: every labelled row, nothing held out
        train_rows, lo, hi = np.arange(Q), 0, 0
    if args.ntrain:
        train_rows = train_rows[:args.ntrain]
    norm = tab_stats(H, train_rows, seed=args.seed)
    cfg = {k: getattr(args, k) for k in MODEL_KEYS}
    model = XEnc(cfg, T, H.F, H.S, norm).to(dev)
    print(f'[{name}] setup {time.time()-t0:.0f}s  items {len(T["E"])}  blocks {H.blocks} F {H.F}  audio {model.aud}  S {H.S}  '
          f'oof rows [{lo},{hi})  train rows {len(train_rows)}  params {sum(p.numel() for p in model.parameters())/1e6:.1f}M  '
          f'args {vars(args)}', flush=True)
    emb = [p for n_, p in model.named_parameters() if n_.startswith(('art.', 'alb.'))]
    oth = [p for n_, p in model.named_parameters() if not n_.startswith(('art.', 'alb.'))]
    opt = torch.optim.AdamW([{'params': emb, 'weight_decay': 0.}, {'params': oth, 'weight_decay': args.wd}], lr=args.lr, betas=(0.9, 0.98))
    ema = EMA(model, args.ema) if args.ema > 0 else None
    spe = len(train_rows) // args.bs
    total = int(args.epochs * spe)
    warm = min(300, max(1, total // 10))
    ev = max(1, spe // args.evals)
    vrows = np.arange(2000)
    yd, nhd, scd = np.asarray(H.y[dev_rows]), H.nh[dev_rows], H.scen[dev_rows]
    yv, nhv, scv = np.asarray(H.y[:2000]), H.nh[:2000], H.scen[:2000]
    best, best_state, t1, la, ln_ = -1, None, time.time(), 0., 0
    model.train()
    for step, bt in enumerate(prefetch(batches(H, train_rows, args.bs, True, args.epochs, args.seed)), 1):
        bt = gpu(bt)
        lr = args.lr * min(1., step / warm) * (0.5 * (1 + math.cos(math.pi * min(1., step / total))))
        for g in opt.param_groups:
            g['lr'] = lr
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z, z1 = model(bt)
        loss = total_loss(z, bt, args)
        if z1 is not None:
            loss = loss + 0.3 * total_loss(z1, bt, args)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if ema:
            ema.update(model)
        la += loss.item()
        ln_ += 1
        if step % ev == 0 or step == total:
            if ema:
                ema.swap(model)
            sd_, _ = fast_eval(predict(model, H, dev_rows), yd, nhd, scd)
            sv_, _ = fast_eval(predict(model, H, vrows), yv, nhv, scv)
            if sd_ > best or args.full:                                # full refit: no selection possible, keep the last state
                best = sd_
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if ema:
                ema.swap(model)
            model.train()
            print(f'[{name}] step {step}/{total} ep {step/spe:.2f} loss {la/ln_:.4f} dev {sd_:.4f} val2k {sv_:.4f} lr {lr:.2e} '
                  f'{time.time()-t1:.0f}s gpu {torch.cuda.max_memory_allocated()/2**30:.1f}G', flush=True)
            la, ln_ = 0., 0
    ttrain = time.time() - t1
    model.load_state_dict(best_state)
    if not args.valonly:
        torch.save({'state': best_state, 'cfg': cfg, 'norm': norm, 'args': vars(args), 'dev': best, 'features': H.fn}, XD + name + '.pt')
    if args.full:
        Tq = QSet(args, 'test')
        np.save(XD + name + '_test.npy', predict(model, Tq, np.arange(Tq.Q)))
        print(f'[{name}] DONE full refit train {ttrain:.0f}s (dev/val numbers above are IN-SAMPLE)', flush=True)
        return
    pv = predict(model, H, np.arange(NVAL))
    np.save(XD + name + '_val.npy', pv)
    if not args.valonly:
        np.save(XD + name + '_oof.npy', predict(model, H, np.arange(lo, hi)))
        Tq = QSet(args, 'test')
        np.save(XD + name + '_test.npy', predict(model, Tq, np.arange(Tq.Q)))
    sc, det = fast_eval(pv, np.asarray(H.y[:NVAL]), H.nh[:NVAL], H.scen[:NVAL])
    print(f'[{name}] DONE train {ttrain:.0f}s total {time.time()-t0:.0f}s best dev {best:.4f} | VAL standalone {sc:.4f} | '
          + ' '.join(f's{k}:{v:.4f}' for k, v in det.items()), flush=True)
    json.dump({'val': sc, 'val_scen': det, 'dev': best, 'train_s': ttrain, 'args': vars(args)}, open(XD + name + '_metrics.json', 'w'))


def merge(args):
    from common import evaluate, lists
    tag, run, K, blk = args.tag, args.run, args.nfold, args.block
    dst = FEAT if args.write else XD
    ca = np.load(FEAT + f'{tag}_holdout_cand.npy', mmap_mode='r')
    Q, C = ca.shape
    mean = lambda fs: np.mean([np.load(f) for f in fs], 0)

    def zs(m):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            mu = np.nanmean(m, 1, keepdims=True)
            sd = np.maximum(np.nanstd(m, 1, keepdims=True), 1e-6)
        return np.stack([m, (m - mu) / sd], -1).astype(np.float16)
    out = np.lib.format.open_memmap(dst + f'{tag}_holdout_{blk}.npy.tmp', 'w+', np.float16, (Q, C, 2))
    vf = sorted(glob.glob(XD + f'{tag}_{run}_f*of{K}_s*_val.npy'))
    out[:NVAL] = zs(mean(vf))
    nmod = []
    for k in range(K):
        lo, hi = fold_rows(Q, K, k)
        fs = sorted(glob.glob(XD + f'{tag}_{run}_f{k}of{K}_s*_oof.npy'))
        assert fs, f'no model for fold {k}'
        nmod.append(len(fs))
        out[lo:hi] = zs(mean(fs))
    out.flush()
    bad = sum(int((np.isnan(np.asarray(out[a:a + 5000, :, 0])) != (np.asarray(ca[a:a + 5000]) < 0)).sum()) for a in range(0, Q, 5000))
    del out
    os.replace(dst + f'{tag}_holdout_{blk}.npy.tmp', dst + f'{tag}_holdout_{blk}.npy')
    tf = sorted(glob.glob(XD + f'{tag}_{run}_f*of{K}_s*_test.npy'))
    np.save(dst + f'{tag}_test_{blk}.npy', zs(mean(tf)))
    json.dump([blk + '_logit', blk + '_z'], open(dst + f'{tag}_{blk}_features.json', 'w'))
    print(f'merged run {run}: {len(vf)} models on validation, {len(tf)} on test, per-fold models {nmod}; '
          f'score/padding mismatches: {bad} -> {dst}{tag}_holdout_{blk}.npy', flush=True)
    h = np.load(PROC + 'holdout.npz')
    hid = lists(h['hid_ptr'], h['hid_idx'], range(NVAL))
    cv = np.asarray(ca[:NVAL])
    s = np.asarray(np.load(dst + f'{tag}_holdout_{blk}.npy', mmap_mode='r')[:NVAL, :, 0]).astype(np.float32)
    s = np.where(np.isfinite(s) & (cv >= 0), s, -1e9)
    rec = np.take_along_axis(cv, np.argsort(-s, 1, kind='stable')[:, :50], 1)
    sc, det, _, _ = evaluate(rec, hid, h['scenario'][:NVAL], name=f'XENC standalone {run} avg of {len(vf)} |')
    if args.write:
        m0 = json.load(open(sorted(glob.glob(XD + f'{tag}_{run}_f*of{K}_s*_metrics.json'))[0]))
        cfgs = ' '.join(f'{k}={v}' for k, v in m0['args'].items() if k not in ('tag', 'stage', 'fold', 'seed', 'threads', 'valonly', 'ntrain', 'write', 'par'))
        with open(XD + 'STATUS.md', 'a') as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} | block `{blk}` written: {dst}{tag}_{{holdout,test}}_{blk}.npy | "
                    f"standalone validation {sc:.4f} (" + ', '.join(f'{k}:{v[2]:.4f}' for k, v in det.items()) + f") | {K} folds, "
                    f"{len(vf)} models averaged on val/test, per-fold OOF models {nmod} | run {run} | {cfgs}" + chr(10))
    return sc, det, len(vf)


if __name__ == '__main__':
    args = get_args()
    if args.stage == 'pairs':
        subprocess.check_call([sys.executable, XD + 'xpairs.py', args.tag])
    elif args.stage == 'tables':
        build_tables(args)
    elif args.stage == 'fold':
        run_fold(args)
    elif args.stage == 'merge':
        merge(args)
    elif args.stage == 'mergefull':                                       # test-only block from the full-refit models
        fs = sorted(glob.glob(XD + f'{args.tag}_{args.run}_full_s*_test.npy'))
        m = np.mean([np.load(f) for f in fs], 0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            z = (m - np.nanmean(m, 1, keepdims=True)) / np.maximum(np.nanstd(m, 1, keepdims=True), 1e-6)
        dst = FEAT if args.write else XD
        np.save(dst + f'{args.tag}_test_{args.block}.npy', np.stack([m, z], -1).astype(np.float16))
        json.dump([args.block + '_logit', args.block + '_z'], open(dst + f'{args.tag}_{args.block}_features.json', 'w'))
        print(f'full-refit block {args.block}: {len(fs)} models -> {dst}{args.tag}_test_{args.block}.npy', flush=True)
    else:
        if not all(os.path.exists(XD + f'{args.tag}_{w}_pair.npy') for w in ('holdout', 'test')):
            subprocess.check_call([sys.executable, XD + 'xpairs.py', args.tag])
        build_tables(args)
        extra = [a for a in (sys.argv[2:] if len(sys.argv) > 2 and sys.argv[2].startswith('--') else sys.argv[3:])]
        jobs = [(k, sd) for sd in args.seeds.split(',') for k in range(args.nfold)]
        running = []
        while jobs or running:
            running = [p for p in running if p.poll() is None]
            pf = XD + f'par_{args.run}.txt'                                   # optional live override of --par
            par = int(open(pf).read().strip() or args.par) if os.path.exists(pf) else args.par
            while jobs and len(running) < par:
                k, sd = jobs.pop(0)
                if os.path.exists(XD + mname(args, k, sd) + '_test.npy'):
                    continue                                              # already done (resume)
                running.append(subprocess.Popen([sys.executable, os.path.abspath(__file__), args.tag, 'fold', str(k)] + extra + ['--seed', str(sd)],
                                                stdout=open(XD + mname(args, k, sd) + '.log', 'w'), stderr=subprocess.STDOUT))
            time.sleep(5)
        merge(args)
