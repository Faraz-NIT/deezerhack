"""Song-version (alias) features: tracks sharing artist + normalised song title are versions of one song.
usage: ver.py <tag>  -> ~/dz/feat/<tag>_{holdout,test}_ver.npy [Q,C,8]"""
import numpy as np, torch, sys, os, json, re, unicodedata, pyarrow.parquet as pq
from common import *
from knn_src import queries
OUT = os.path.expanduser('~/dz/feat/')
tag = sys.argv[1]
dev = 'cuda'
kf = OUT + 'track_songkey.npy'
if not os.path.exists(kf):
    art = np.load(O + 'track_artist.npy')
    tt = pq.read_table(O + 'track_text.parquet', columns=['song_title'])['song_title'].to_pylist()
    pat = re.compile(r'\(.*?\)|\[.*?\]|\s-\s.*$|\bfeat\.?\b.*$|\bft\.?\b.*$')
    keys = {}
    key = np.full(len(art), -1, np.int64)
    for i, t in enumerate(tt):
        if t is None or art[i] < 0:
            continue
        s = unicodedata.normalize('NFKD', t.lower())
        s = ''.join(c for c in s if not unicodedata.combining(c))
        s = re.sub(r'[^a-z0-9]+', ' ', pat.sub(' ', s)).strip()
        if not s:
            continue
        key[i] = keys.setdefault((int(art[i]), s), len(keys))
    np.save(kf, key)
    print('song keys', len(keys), 'tracks with key', (key >= 0).sum(), flush=True)
key = np.load(kf)
NK = int(key.max()) + 1
cnt = np.load(OUT + 'item_stats.npz')['cnt']
kc = np.bincount(key[key >= 0], weights=cnt[key >= 0], minlength=NK)
kn = np.bincount(key[key >= 0], minlength=NK)
kmax = np.zeros(NK)
np.maximum.at(kmax, key[key >= 0], cnt[key >= 0])
T = lambda a, dt=None: torch.tensor(a, device=dev, dtype=dt)
keyt = T(key)
cntt = T(cnt)
kct = T(kc.astype(np.float32))
knt = T(kn.astype(np.float32))
kmt = T(kmax.astype(np.float32))
FN = ['ver_seed', 'ver_ncand', 'ver_share', 'ver_isbest', 'ver_lkeycnt', 'ver_nver', 'ver_rrf_sum', 'ver_rrf_frac']
json.dump(FN, open(OUT + tag + '_ver_features.json', 'w'))
fn = json.load(open(OUT + tag + '_features.json'))
ir = fn.index('rrf')
d = load()
for which in ['holdout', 'test']:
    seeds, _ = queries(d, which)
    CA = np.load(OUT + tag + '_' + which + '_cand.npy')
    X0 = np.load(OUT + tag + '_' + which + '_X.npy', mmap_mode='r')
    Q, C = CA.shape
    X = np.lib.format.open_memmap(OUT + tag + '_' + which + '_ver.npy', 'w+', np.float16, (Q, C, len(FN)))
    bs = 2000
    for b0 in range(0, Q, bs):
        c = T(CA[b0:b0 + bs].astype(np.int64))
        B = c.shape[0]
        ok = c >= 0
        cc = c.clamp_min(0)
        k = keyt[cc]
        hk = ok & (k >= 0)
        rrf = torch.nan_to_num(T(np.asarray(X0[b0:b0 + bs, :, ir]).astype(np.float32)))
        x = torch.full((B, C, len(FN)), float('nan'), device=dev)
        # unique song id per (row, key); tracks without a key are their own song
        gk = torch.where(hk, k, NK + cc)
        flat = torch.arange(B, device=dev)[:, None] * (NK + len(key)) + gk
        uniq, inv = torch.unique(flat.reshape(-1), return_inverse=True)
        okf = ok.reshape(-1).float()
        n = torch.zeros(len(uniq), device=dev).index_add_(0, inv, okf)
        rs = torch.zeros(len(uniq), device=dev).index_add_(0, inv, rrf.reshape(-1) * okf)
        mx = torch.zeros(len(uniq), device=dev).scatter_reduce_(0, inv, (cntt[cc].reshape(-1) + 1) * okf, 'amax')
        sl = [len(s) for s in seeds[b0:b0 + bs]]
        Sm = max(max(sl), 1)
        sdn = np.full((B, Sm), -1, np.int64)
        for i, s in enumerate(seeds[b0:b0 + bs]):
            if len(s):
                sdn[i, :len(s)] = s
        sd = T(sdn)
        sk = torch.where(sd >= 0, keyt[sd.clamp_min(0)], torch.full_like(sd, -2))
        sk = torch.where(sk < 0, torch.full_like(sk, -2), sk)
        x[:, :, 0] = ((k[:, :, None] == sk[:, None, :]) & hk[:, :, None]).any(-1).float()
        x[:, :, 1] = n[inv].view(B, C)
        kk = k.clamp_min(0)
        x[:, :, 2] = torch.where(hk, (cntt[cc] + 1) / (kct[kk] + knt[kk]), torch.ones_like(rrf))
        x[:, :, 3] = ((cntt[cc] + 1) >= mx[inv].view(B, C)).float()
        x[:, :, 4] = torch.where(hk, torch.log1p(kct[kk]), torch.log1p(cntt[cc]))
        x[:, :, 5] = torch.where(hk, knt[kk], torch.ones_like(rrf))
        x[:, :, 6] = rs[inv].view(B, C)
        x[:, :, 7] = rrf / rs[inv].view(B, C).clamp_min(1e-9)
        x[~ok] = float('nan')
        X[b0:b0 + bs] = x.half().cpu().numpy()
    X.flush()
    v = np.asarray(X[:2000])
    print(which, 'done; mean ver_seed %.4f, mean ver_ncand %.3f, frac cands with other versions in list %.3f' % (np.nanmean(v[:, :, 0]), np.nanmean(v[:, :, 1]), np.nanmean(v[:, :, 1] > 1)), flush=True)
