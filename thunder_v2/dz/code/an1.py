import numpy as np, pyarrow.parquet as pq, os, unicodedata, re
from common import *
d = load(); h = d['h']
art = np.load(O + 'track_artist.npy'); alb = np.load(O + 'track_album.npy')
CA = np.load(os.path.expanduser('~/dz/feat/v0_holdout_cand.npy'), mmap_mode='r')
nv = NVAL
seeds = lists(h['seed_ptr'], h['seed_idx'], range(nv)); hid = lists(h['hid_ptr'], h['hid_idx'], range(nv)); scen = h['scenario'][:nv]
cnt = np.load(os.path.expanduser('~/dz/feat/item_stats.npz'))['cnt']
names = pq.read_table(O + 'artist_names.parquet')['artist_name'].to_pylist()
def norm(s):
    if s is None: return ''
    s = unicodedata.normalize('NFKD', s.lower()); s = ''.join(c for c in s if not unicodedata.combining(c))
    return re.sub(r'[^a-z0-9]+', ' ', s).strip()
an = {}
# artist popularity = total train count
acnt = np.bincount(art[art >= 0], weights=cnt[art >= 0], minlength=len(names))
for i, n in enumerate(names):
    k = norm(n)
    if k and (k not in an or acnt[i] > acnt[an[k]]): an[k] = i
tt = pq.read_table(O + 'track_text.parquet', columns=['album_title'])['album_title'].to_pylist()
albn = {}
bcnt = np.bincount(alb[alb >= 0], weights=cnt[alb >= 0], minlength=alb.max() + 1)
for i in range(len(tt)):
    a = alb[i]
    if a < 0: continue
    k = norm(tt[i])
    if k and (k not in albn or bcnt[a] > bcnt[albn[k]]): albn[k] = a
print('artists', len(an), 'albums', len(albn))
R = {s: dict(n=0, art=0, alb=0, cand=0, art_miss=0, alb_miss=0, cold=0, cold_art=0, rare=0, rare_cand=0) for s in range(6)}
TM = {s: dict(n=0, tart=0, tart_hit=0, talb=0, talb_hit=0) for s in range(6)}
for i in range(nv):
    s = scen[i]; hd = hid[i]; sd = seeds[i]; r = R[s]
    inc = np.isin(hd, CA[i])
    sa = np.isin(art[hd], art[sd][art[sd] >= 0]) if len(sd) else np.zeros(len(hd), bool)
    sb = np.isin(alb[hd], alb[sd][alb[sd] >= 0]) if len(sd) else np.zeros(len(hd), bool)
    cold = cnt[hd] == 0; rare = cnt[hd] < 10
    r['n'] += 1; r['art'] += sa.mean(); r['alb'] += sb.mean(); r['cand'] += inc.mean(); r['art_miss'] += (sa & ~inc).mean(); r['alb_miss'] += (sb & ~inc).mean()
    r['cold'] += cold.mean(); r['cold_art'] += (cold & sa).mean(); r['rare'] += rare.mean(); r['rare_cand'] += (rare & inc).mean()
    if HAS_TITLE[s]:
        t = norm(d['titles'][h['pl'][i]]); m = TM[s]; m['n'] += 1
        if t in an:
            m['tart'] += 1; m['tart_hit'] += (art[hd] == an[t]).mean()
        if t in albn:
            m['talb'] += 1; m['talb_hit'] += (alb[hd] == albn[t]).mean()
for s in range(6):
    r = R[s]; n = r['n']
    print(SC[s], n, ' '.join(k + '=' + str(round(v / n, 3)) for k, v in r.items() if k != 'n'))
for s in range(6):
    m = TM[s]
    if m['n']: print(SC[s], 'title==artist frac', round(m['tart'] / m['n'], 3), 'hidden-by-that-artist (when matched)', round(m['tart_hit'] / max(m['tart'], 1), 3), '| title==album frac', round(m['talb'] / m['n'], 3), 'hidden-in-that-album', round(m['talb_hit'] / max(m['talb'], 1), 3))
ln = np.array([len(x) for x in hid]); print('upper bound recall@50', np.mean(np.minimum(50, ln) / ln))
