"""One ranker experiment on the cached features (see build_cache.py). Tuning set = holdout rows 100000..109999,
validation = rows 0..9999 (reported only, never used for decisions). Appends a line to ~/dz/rk/results.jsonl.
Data goes host float16 -> torch CUDA float32 chunks -> xgboost QuantileDMatrix (GPU native, tiny host RAM).
example: python exp.py --name a1 --ntr 30000 --pm topk --npair 50"""
import numpy as np, os, sys, json, time, argparse, re, types

RK = os.path.expanduser('~/dz/rk/')
FEAT = os.path.expanduser('~/dz/feat/')
CACHE = RK + 'cache/'
SC = ['title_only', 'title_first_1', 'first_5', 'first_10', 'title_first_10', 'title_random_25']
W = np.array([702, 682, 710, 722, 3500, 684]) / 7000
GROUPS = {
    'nn': r'^(nn_|z_nn_|g_nn_)',
    'cooc': r'^(co_|z_co_|r_co_|g_co_)',
    'knn': r'^(knn|z_knn)',
    'seq': r'^(fwd|sym|meta|fwdonly)_|^z_(fwd|sym|meta|fwdonly)_',
    'metadata': r'^(art_|alb_|albsize|lalbcnt|lartcnt|seed_nart_frac|seed_nalb_frac)',
    'collab': r'^(cos_|emb_norm|seed_emb_frac|z_cos_|r_cos_|g_cos_)',
    'itemstats': r'^(lcnt|lpoprank|mpos|firstfrac|mlen|lcnt_minus_seed|z_lcnt|r_lcnt|g_lcnt)',
    'title': r'^(title_|knnT|ltitlecnt|z_title|z_knnT)',
    'qf': r'^qf',
    'fused': r'^(rrf|nsrc)$',
    'ease': r'^(ease_|z_ease_)',
    'artcf': r'^(artcf_|z_artcf_)',
    'ver': r'^ver_',
}
DISC = 1 / np.log2(np.arange(2, 52))
CD = np.concatenate([[0], np.cumsum(DISC)])
C = 600


def stub_cupy():
    """xgboost only needs `import cupy` to succeed to accept any __cuda_array_interface__ object (torch CUDA tensors)."""
    try:
        import cupy  # noqa
    except Exception:
        st = types.ModuleType('cupy')
        st.bool_ = np.bool_
        st.float32 = np.float32
        sys.modules['cupy'] = st


def fast_eval(pred, Yq, nh, scen):
    """pred [Q,C] (-inf = never recommend), Yq bool [Q,C], nh [Q] number of hidden tracks. Same maths as common.evaluate."""
    part = np.argpartition(-pred, 50, axis=1)[:, :50]
    ps = np.take_along_axis(pred, part, 1)
    o = np.argsort(-ps, 1, kind='stable')
    top = np.take_along_axis(part, o, 1)
    hit = np.take_along_axis(Yq, top, 1) & np.isfinite(np.take_along_axis(pred, top, 1))
    nd = (hit * DISC).sum(1) / CD[np.minimum(50, nh)]
    rc = hit.sum(1) / nh
    out = {}
    N = R = 0.0
    wt = 0.0
    for s in range(6):
        m = scen == s
        if m.sum() == 0:
            continue
        n, r = nd[m].mean(), rc[m].mean()
        out[SC[s]] = (float(n), float(r), float(2 * n * r / (n + r + 1e-12)))
        N += W[s] * n
        R += W[s] * r
        wt += W[s]
    N, R = N / wt, R / wt
    out['overall'] = (float(N), float(R), float(2 * N * R / (N + R + 1e-12)))
    return out['overall'][2], out


def mem():
    return ' '.join(l.strip().replace('\t', '') for l in open('/proc/self/status') if l.startswith(('RssAnon', 'RssFile', 'VmHWM')))


def fmt(out):
    return ' | '.join(f'{k}:{v[2]:.4f}' for k, v in out.items()) + f" | ndcg {out['overall'][0]:.4f} rec {out['overall'][1]:.4f}"


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='v3')
    ap.add_argument('--extra', default='cooc,nn,ver')
    ap.add_argument('--name', required=True)
    ap.add_argument('--split', default='train')
    ap.add_argument('--ntr', type=int, default=90000)
    ap.add_argument('--k1', type=int, default=100)
    ap.add_argument('--frac', type=float, default=0.2)
    ap.add_argument('--pos', type=int, default=0)     # 1 = force-keep all positives when down-sampling (biased!)
    ap.add_argument('--feats', default='all')        # all | base (no derived)
    ap.add_argument('--drop', default='')            # comma list of groups
    ap.add_argument('--dropre', default='')
    ap.add_argument('--obj', default='rank:ndcg')
    ap.add_argument('--pm', default='topk')
    ap.add_argument('--npair', type=int, default=50)
    ap.add_argument('--eta', type=float, default=0.08)
    ap.add_argument('--depth', type=int, default=8)
    ap.add_argument('--mcw', type=float, default=20)
    ap.add_argument('--sub', type=float, default=0.8)
    ap.add_argument('--col', type=float, default=0.7)
    ap.add_argument('--bins', type=int, default=128)
    ap.add_argument('--rounds', type=int, default=2000)
    ap.add_argument('--es', type=int, default=100)
    ap.add_argument('--ev', type=int, default=20)
    ap.add_argument('--P', default='{}')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--scen', default='')
    ap.add_argument('--threads', type=int, default=3)
    ap.add_argument('--save', action='store_true')
    ap.add_argument('--fixed', type=int, default=0)  # train exactly this many rounds (no early stopping)
    ap.add_argument('--trall', action='store_true')  # also train on the tuning rows (final models, needs --fixed)
    return ap.parse_args(argv)


class Raw:
    """row-range reader for a float16 [n,F] block stored in a file at byte offset (plain reads, no mmap RSS)."""

    def __init__(s, path, n, F, offset=0):
        s.path, s.n, s.F, s.offset = path, n, F, offset

    def read(s, i0, i1):
        return np.fromfile(s.path, dtype=np.float16, count=(i1 - i0) * s.F, offset=s.offset + i0 * s.F * 2).reshape(i1 - i0, s.F)


class Data:
    def __init__(s, a):
        s.a = a
        s.key = a.tag + ''.join('+' + e for e in a.extra.split(',') if e)
        allfn = json.load(open(CACHE + s.key + '_features.json'))
        base = json.load(open(FEAT + a.tag + '_features.json'))
        for e in a.extra.split(','):
            if e:
                base = base + json.load(open(FEAT + a.tag + '_' + e + '_features.json'))
        s.nbase = len(base)
        keep = list(range(len(allfn))) if a.feats == 'all' else list(range(len(base)))
        drops = [g for g in a.drop.split(',') if g]
        pats = [GROUPS[g] for g in drops if g != 'derived'] + ([a.dropre] if a.dropre else [])
        if 'derived' in drops:
            keep = [i for i in keep if i < len(base)]
        keep = [i for i in keep if not any(re.search(p, allfn[i]) for p in pats)]
        s.cols = np.array(keep)
        s.fn = [allfn[i] for i in keep]
        s.Fall = len(allfn)
        h = np.load(os.path.expanduser('~/dz/proc/holdout.npz'))
        s.scen_all = h['scenario']
        s.nh_all = np.diff(h['hid_ptr'])
        s.Y = np.load(FEAT + a.tag + '_holdout_y.npy', mmap_mode='r')
        s.CA = np.load(FEAT + a.tag + '_holdout_cand.npy', mmap_mode='r')
        s.scens = [int(x) for x in a.scen.split(',') if x != '']

    def qmask(s, sc):
        return np.isin(sc, s.scens) if s.scens else np.ones(len(sc), bool)

    def train_rows(s):
        a = s.a
        pre = CACHE + s.key + '_' + a.split
        meta = json.load(open(pre + '_meta.json'))
        raw = Raw(pre + '_X.bin', meta['n'], meta['F'])
        q = np.load(pre + '_q.npy')
        slot = np.load(pre + '_slot.npy')
        y = np.load(pre + '_y.npy')
        u = np.load(pre + '_u.npy').astype(np.float32)
        keep = q < meta['a'] + a.ntr
        sel = (slot < min(a.k1, meta['K1'])) | (u < min(a.frac, meta['frac']))
        if a.pos:
            sel |= y
        keep &= sel
        if s.scens:
            keep &= np.isin(s.scen_all[q], s.scens)
        return raw, q, y, keep

    def full(s, split):
        mm = np.load(CACHE + s.key + '_' + split + '_X.npy', mmap_mode='r')
        Q, C_, F = mm.shape
        off = mm.offset
        del mm
        return Raw(CACHE + s.key + '_' + split + '_X.npy', Q * C_, F, off), Q

    def gpu(s, raw, i0, i1, mask=None):
        import torch
        t = torch.from_numpy(raw.read(i0, i1)).cuda()
        if mask is not None:
            t = t[torch.from_numpy(mask).cuda()]
        if len(s.cols) < s.Fall:
            t = t[:, torch.from_numpy(s.cols).cuda()]
        return t.float().contiguous()


def test_scen():
    import pyarrow.parquet as pq
    O = os.path.expanduser('~/dz/proc/')
    nt = np.diff(np.load(O + 'test_indptr.npy'))
    ht = np.array([t is not None for t in pq.read_table(O + 'test_meta.parquet')['title'].to_pylist()])
    return np.select([nt == 0, nt == 1, nt == 5, (nt == 10) & ~ht, (nt == 10) & ht, nt == 25], [0, 1, 2, 3, 4, 5], -1)


def run(a):
    stub_cupy()
    import xgboost as xgb, torch
    t0 = time.time()
    D = Data(a)
    raw, q, y, keep = D.train_rows()
    ntrain = int(keep.sum())
    print('features', len(D.fn), 'train rows', ntrain, 'queries', len(np.unique(q[keep])), flush=True)
    tq = D.qmask(D.scen_all[100000:110000])
    Yt = np.asarray(D.Y[100000:110000])
    padt = np.asarray(D.CA[100000:110000]) < 0
    nht = D.nh_all[100000:110000]
    sct = D.scen_all[100000:110000]
    TU, _ = D.full('tune')
    rank = a.obj.startswith('rank')
    STEP = 1200000
    ut = np.random.default_rng(7).random((10000, C)).astype(np.float32)
    tr_sel_t = ((np.arange(C)[None, :] < a.k1) | (ut < a.frac)) & ~padt & tq[:, None]

    class TrIt(xgb.DataIter):
        def __init__(s):
            s.i, s.phase, s.t = 0, 0, None
            super().__init__()

        def next(s, inp):
            if s.phase == 0:
                while s.i < len(q):
                    i0, i1 = s.i, min(len(q), s.i + STEP)
                    s.i = i1
                    m = keep[i0:i1]
                    if m.sum() == 0:
                        continue
                    s.t = D.gpu(raw, i0, i1, None if m.all() else m)
                    kw = dict(data=s.t, label=y[i0:i1][m].astype(np.float32))
                    if rank:
                        kw['qid'] = q[i0:i1][m]
                    inp(**kw)
                    return True
                if not a.trall:
                    return False
                s.phase, s.i = 1, 0
            if s.i >= 10000:
                return False
            c0, c1 = s.i, s.i + 1000
            s.i = c1
            m = tr_sel_t[c0:c1].reshape(-1)
            s.t = D.gpu(TU, c0 * C, c1 * C, m)
            kw = dict(data=s.t, label=Yt[c0:c1].reshape(-1)[m].astype(np.float32))
            if rank:
                kw['qid'] = np.repeat(np.arange(100000 + c0, 100000 + c1), C)[m]
            inp(**kw)
            return True

        def reset(s):
            s.i, s.phase = 0, 0

    class FullIt(xgb.DataIter):
        """all 600 slots of the selected queries of a full cache (padding rows included, masked after prediction)"""

        def __init__(s, rawf, nq, qm, Yf=None):
            s.raw, s.nq, s.qm, s.Y, s.i, s.t = rawf, nq, qm, Yf, 0, None
            super().__init__()

        def next(s, inp):
            while s.i < s.nq:
                c0, c1 = s.i, min(s.nq, s.i + 1000)
                s.i = c1
                qm = s.qm[c0:c1]
                if qm.sum() == 0:
                    continue
                m = np.repeat(qm, C)
                s.t = D.gpu(s.raw, c0 * C, c1 * C, None if qm.all() else m)
                kw = dict(data=s.t)
                if s.Y is not None:
                    kw['label'] = s.Y[c0:c1].reshape(-1)[m].astype(np.float32)
                if rank:
                    kw['qid'] = np.repeat(np.arange(c0, c1), C)[m]
                inp(**kw)
                return True
            return False

        def reset(s):
            s.i = 0

    dtr = xgb.QuantileDMatrix(TrIt(), max_bin=a.bins, nthread=a.threads)
    dtu = xgb.QuantileDMatrix(FullIt(TU, 10000, tq, Yt), max_bin=a.bins, nthread=a.threads, ref=dtr)
    dtr.feature_names = D.fn
    dtu.feature_names = D.fn
    torch.cuda.empty_cache()
    tmat = time.time() - t0
    print('matrices', round(tmat, 1), 'rows', dtr.num_row(), dtu.num_row(), mem(), flush=True)
    params = dict(objective=a.obj, tree_method='hist', device='cuda', eta=a.eta, max_depth=a.depth, min_child_weight=a.mcw,
                  subsample=a.sub, colsample_bytree=a.col, max_bin=a.bins, nthread=a.threads, seed=a.seed)
    if rank:
        params.update(lambdarank_pair_method=a.pm, lambdarank_num_pair_per_sample=a.npair, eval_metric='ndcg@50')
    else:
        params.update(eval_metric='logloss')
    params.update(json.loads(a.P))
    Ytq, nhtq, sctq, padtq = Yt[tq], nht[tq], sct[tq], padt[tq]

    def tune_pred(model, it=None):
        p = model.predict(dtu, output_margin=True) if it is None else model.predict(dtu, output_margin=True, iteration_range=(0, it))
        p = p.reshape(-1, C).astype(np.float32)
        p[padtq] = -np.inf
        return p

    class CB(xgb.callback.TrainingCallback):
        def __init__(s):
            s.best, s.best_it, s.hist = -1, 0, []

        def after_iteration(s, model, epoch, evals_log):
            if (epoch + 1) % a.ev:
                return False
            sc, out = fast_eval(tune_pred(model), Ytq, nhtq, sctq)
            s.hist.append((epoch + 1, round(sc, 5)))
            if sc > s.best:
                s.best, s.best_it = sc, epoch + 1
            if (epoch + 1) % (5 * a.ev) == 0:
                print(epoch + 1, 'tune', round(sc, 5), 'best', round(s.best, 5), '@', s.best_it, 'xgb', {k: round(v[-1], 5) for k, v in evals_log['tune'].items()}, round(time.time() - t0), flush=True)
            return (not a.fixed) and epoch + 1 - s.best_it >= a.es

    cb = CB()
    t1 = time.time()
    bst = xgb.train(params, dtr, a.fixed or a.rounds, evals=[(dtu, 'tune')], verbose_eval=False, callbacks=[cb])
    ttrain = time.time() - t1
    best_it = a.fixed or cb.best_it
    print(mem())
    os.system('nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | grep "^%d,"' % os.getpid())
    pt = tune_pred(bst, best_it)
    tsc, tout = fast_eval(pt, Ytq, nhtq, sctq)
    print('TUNE', a.name, 'best_it', best_it, fmt(tout), flush=True)
    full = np.full((10000, C), np.nan, np.float32)
    full[tq] = pt
    np.save(RK + 'preds/' + a.name + '_tune.npy', full)
    del dtu

    def predict_full(split, cand, qm):
        rawf, nq = D.full(split)
        dq = xgb.QuantileDMatrix(FullIt(rawf, nq, qm), max_bin=a.bins, nthread=a.threads, ref=dtr)
        out = np.full((nq, C), np.nan, np.float32)
        out[qm] = bst.predict(dq, output_margin=True, iteration_range=(0, best_it)).reshape(-1, C)
        out[cand < 0] = -np.inf
        out[~qm] = np.nan
        return out

    vq = D.qmask(D.scen_all[:10000])
    pv = predict_full('val', np.asarray(D.CA[:10000]), vq)
    vsc, vout = fast_eval(pv[vq], np.asarray(D.Y[:10000])[vq], D.nh_all[:10000][vq], D.scen_all[:10000][vq])
    print('VAL ', a.name, fmt(vout), flush=True)
    imp = bst.get_score(importance_type='total_gain')
    tot = sum(imp.values())
    top = sorted(imp.items(), key=lambda kv: -kv[1])
    print('top features:', ', '.join(k + ':' + str(round(100 * v / tot, 1)) for k, v in top[:30]))
    if a.save:
        np.save(RK + 'preds/' + a.name + '_val.npy', pv)
        CT = np.load(FEAT + a.tag + '_test_cand.npy')
        tm = np.isin(test_scen(), D.scens) if D.scens else np.ones(len(CT), bool)
        np.save(RK + 'preds/' + a.name + '_test.npy', predict_full('test', CT, tm))
    res = dict(name=a.name, args=vars(a), F=len(D.fn), train_rows=ntrain, best_it=best_it, tune=tsc, val=vsc,
               tune_detail={k: v[2] for k, v in tout.items()}, val_detail={k: v[2] for k, v in vout.items()},
               tune_nr=tout['overall'][:2], val_nr=vout['overall'][:2], t_mat=round(tmat), t_train=round(ttrain),
               t_total=round(time.time() - t0), hist=cb.hist[-12:], top=[(k, round(100 * v / tot, 2)) for k, v in top[:40]])
    with open(RK + 'results.jsonl', 'a') as f:
        f.write(json.dumps(res) + '\n')
    print('DONE', a.name, 'tune', round(tsc, 5), 'val', round(vsc, 5), 'best_it', best_it, 'train_s', round(ttrain), 'total_s', round(time.time() - t0), flush=True)
    return res


if __name__ == '__main__':
    run(get_args())
