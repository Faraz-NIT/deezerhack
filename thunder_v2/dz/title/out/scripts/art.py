"""Title-kNN votes + artist-name match: a title that (nearly) equals an artist name votes for that artist's most popular tracks
(mostly useful for rare / unseen titles; gated by the number of training playlists with the exact title).
usage: python3 art.py <ft E.npy> <model dir> tune
       python3 art.py <ft E.npy> <model dir> gen <outdir> '<json cfg2>'"""
from tcommon import *
import pandas as pd, torch.nn.functional as F
Epath, mdir, mode = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = dict(K=500, p=30, lam=0.0, beta=0.7, shrink=10.0, kap=0.0)
Rec.MAXE = 15_000_000
t0 = time.time(); d = get_data(); h = d['h']; rec = Rec(d, build_Mt(d, 0.0)); val = Val(d); T = d['T']; N = d['N']
ld = lambda f: F.normalize(torch.tensor(np.load(f).astype(np.float32), device=dev), dim=1)
E = ld(Epath); EQ = dict(ft=E, zs=ld(C + 'zs_e5b.npy'))
# ---- artist table: artists with >= 20 track occurrences in the non-holdout playlists, top-100 tracks each, weight = track count
f = C + 'artists.npz'
if not os.path.exists(f):
    cnt = rec.cnt.cpu().numpy().astype(np.int64); art = np.load(O + 'track_artist.npy')
    tt = pq.read_table(O + 'track_text.parquet', columns=['artist_name']).to_pandas(); n = len(tt)
    df = pd.DataFrame(dict(art=art[:n], cnt=cnt[:n], an=tt.artist_name.str.lower().str.strip())); df['trk'] = np.arange(n); del tt
    df = df[(df.art >= 0) & (df.cnt > 0) & df.an.notna() & (df.an.str.len() > 0)]
    df['atot'] = df.art.map(df.groupby('art').cnt.sum()); df = df[df.atot >= 20]
    ap = df.drop_duplicates('art')[['art', 'an', 'atot']].sort_values('atot', ascending=False).drop_duplicates('an')  # one (most popular) artist per name
    df = df[df.art.isin(ap.art)].sort_values(['art', 'cnt'], ascending=[True, False]); df['rk'] = df.groupby('art').cumcount(); df = df[df.rk < 100]
    ap = ap.sort_values('art'); a_ids = ap.art.values; ai = np.searchsorted(a_ids, df.art.values)
    aptr = np.zeros(len(a_ids) + 1, np.int64); aptr[1:] = np.cumsum(np.bincount(ai, minlength=len(a_ids)))
    np.savez(f, ptr=aptr, trk=df.trk.values.astype(np.int32), val=df.cnt.values.astype(np.float32), pop=ap.atot.values.astype(np.float32), ids=a_ids)
    pq.write_table(pa.table({'name': ap.an.tolist()}), C + 'artist_names.parquet'); del df
az = np.load(f); names = pq.read_table(C + 'artist_names.parquet')['name'].to_pylist(); NA = len(names); print('artists', NA, time.time() - t0, flush=True)
A = {}
for k, src in [('zs', 'intfloat/multilingual-e5-base'), ('ft', mdir)]:
    fe = C + f'artist_emb_{k}_{os.path.basename(mdir.rstrip("/"))}.npy' if k == 'ft' else C + 'artist_emb_zs.npy'
    if not os.path.exists(fe):
        from transformers import AutoTokenizer, AutoModel
        tok = AutoTokenizer.from_pretrained(src); model = AutoModel.from_pretrained(src).to(dev)
        ids, am = tokenize(tok, names, 'query: '); np.save(fe, embed_all(model, ids, am).cpu().numpy().astype(np.float16)); del model; torch.cuda.empty_cache()
    A[k] = ld(fe)
print('artist emb', time.time() - t0, flush=True)
# ---- stack artist rows under the title rows: row T+a
rowsum = torch.zeros(T, device=dev).index_add_(0, torch.repeat_interleave(torch.arange(T, device=dev), rec.tptr[1:] - rec.tptr[:-1]), rec.tval)
nt = len(rec.tcol); aval = torch.tensor(az['val'], device=dev); aptr = torch.tensor(az['ptr'], device=dev)
arow = torch.zeros(NA, device=dev).index_add_(0, torch.repeat_interleave(torch.arange(NA, device=dev), aptr[1:] - aptr[:-1]), aval)
apop = torch.tensor(az['pop'], device=dev)
rec.tptr = torch.cat([rec.tptr, nt + aptr[1:]]); rec.tcol = torch.cat([rec.tcol, torch.tensor(az['trk'], device=dev)]); rec.tval = torch.cat([rec.tval, aval])


@torch.no_grad()
def recommend(q, seeds, topn=50, nu=1.0, pa=50.0, kap=5.0, Ka=3, emb='zs', dpop=0.0, b=0.0):
    B = len(q); ar = torch.arange(B, device=dev)
    r, c, v = rec.weights(E, q, **cfg); tm = torch.zeros(B, device=dev).index_add_(0, r, v * rowsum[c]).clamp(min=1e-20); v = v / tm[r]  # title part: unit vote mass
    if nu > 0:
        va, ia = torch.topk(EQ[emb][q] @ A[emb].t(), Ka, dim=1); w = va.clamp(min=0).pow(pa) * nu
        if kap > 0: w = w * (kap / (kap + rec.ntrain[q]))[:, None]  # trust the artist match less when the exact title has many training playlists
        if dpop: w = w * (apop[ia] / 1000).clamp(max=1).pow(dpop)
        w = w / arow[ia]; R2 = ar.repeat_interleave(Ka); C2 = T + ia.reshape(-1); V2 = w.reshape(-1); k = V2 > 0
        r = torch.cat([r, R2[k]]); c = torch.cat([c, C2[k]]); v = torch.cat([v, V2[k]])
    return rec.score((r, c, v), B, seeds, b=b, topn=topn)


def run(qtid, seeds, bs=48, topn=50, **kw):
    I = []; Sx = []
    for i in range(0, len(qtid), bs):
        ix, sc = recommend(torch.tensor(qtid[i:i + bs], device=dev, dtype=torch.int64), seeds[i:i + bs], topn=topn, **kw)
        I.append(ix.cpu().numpy().astype(np.int32)); Sx.append(sc.cpu().numpy().astype(np.float32)); del ix, sc; torch.cuda.empty_cache()
    return np.concatenate(I), np.concatenate(Sx)


nq = d['ntrain'][val.qtid]; BK = [(0, 0), (1, 5), (6, 50), (51, 500), (501, 10 ** 9)]


def ev(name, topn=50, verbose=True, **kw):
    t1 = time.time(); ix, _ = run(val.qtid, val.seeds, topn=topn, **kw); _, out, nd, rc = evaluate(ix[:, :50], val.hid, val.scen, verbose=False)
    r = dict(s0=out['title_only'], s1=out['title_first_1'], mean=(out['title_only'][2] + out['title_first_1'][2]) / 2, nd=nd, rc=rc)
    if topn > 50: r['r500'] = [float(np.mean([np.isin(val.hid[i], ix[i]).mean() for i in np.where(val.scen == k)[0]])) for k in (0, 1)]
    bk = []
    for lo, hi in BK:
        mm = (nq >= lo) & (nq <= hi); n_, r_ = nd[mm].mean(), rc[mm].mean(); bk.append(2 * n_ * r_ / (n_ + r_ + 1e-12))
    if verbose: print(f"{name} {kw} | s0 ndcg {r['s0'][0]:.4f} rec {r['s0'][1]:.4f} hm {r['s0'][2]:.4f} | s1 hm {r['s1'][2]:.4f} | mean {r['mean']:.4f} | buckets(s0+s1) {' '.join('%.4f' % x for x in bk)} {r.get('r500', '')} ({time.time() - t1:.0f}s)", flush=True)
    return r


if mode == 'tune':
    ev('title only', nu=0.0)
    best = dict(nu=1.0, pa=50.0, kap=5.0, Ka=3, emb='zs', dpop=0.0); bs_ = ev('start', **best)['mean']
    grid = dict(emb=['ft'], nu=[0.3, 3.0, 10.0], pa=[20.0, 100.0, 200.0], kap=[1.0, 20.0, 100.0, 0.0], Ka=[1, 10], dpop=[0.5])
    for rnd in range(2):
        ch = False
        for k, vs in grid.items():
            for v in vs:
                if best.get(k) == v: continue
                c2 = dict(best); c2[k] = v; s = ev('  try', **c2)['mean']
                if s > bs_ + 1e-5: bs_ = s; best = c2; ch = True
            print(f'[round {rnd} after {k}] {bs_:.4f} {best}', flush=True)
        if not ch: break
    print('BEST', bs_, json.dumps(best)); json.dump(dict(best=best, score=bs_), open(C + 'art_best.json', 'w'))
else:
    outd, cfg2 = sys.argv[4], json.loads(sys.argv[5]); os.makedirs(outd, exist_ok=True)
    M = json.load(open(outd + '/metrics.json')) if os.path.exists(outd + '/metrics.json') else {}
    ev('title-kNN only', topn=500, nu=0.0); r2 = ev('title-kNN + artist-name match', topn=500, **cfg2); s0 = val.scen == 0; bk = {}
    for lo, hi in BK:
        mm = s0 & (nq >= lo) & (nq <= hi); n_, r_ = r2['nd'][mm].mean(), r2['rc'][mm].mean(); bk[f'n_train_title_{lo}-{hi}'] = dict(n=int(mm.sum()), ndcg=float(n_), recall=float(r_), hm=float(2 * n_ * r_ / (n_ + r_ + 1e-12)))
    M['title_knn_plus_artist_name_match'] = dict(config=dict(title=cfg, artist=cfg2), title_only=dict(ndcg50=r2['s0'][0], recall50=r2['s0'][1], hm=r2['s0'][2], recall500=r2['r500'][0]),
                                                 title_first_1_scored_title_only=dict(ndcg50=r2['s1'][0], recall50=r2['s1'][1], hm=r2['s1'][2], recall500=r2['r500'][1]), mean_hm_s0_s1=r2['mean'], title_only_by_title_frequency=bk)
    M['deliverable'] = 'title_knn_plus_artist_name_match'; M['deliverable_config'] = dict(title=cfg, artist=cfg2)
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
