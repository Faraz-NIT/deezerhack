"""CPU exploration: how often is a playlist title an artist / album name, and how good are 'artist top tracks' as a prediction?"""
import os; os.environ['CUDA_VISIBLE_DEVICES'] = ''
from tcommon import *
import pandas as pd
d = get_data(); h = d['h']; val = Val(d); N = d['N']
ln = np.diff(d['ptr']); km = np.repeat(d['keep'], ln); cnt = np.bincount(d['idx'][km], minlength=N)
art = np.load(O + 'track_artist.npy'); alb = np.load(O + 'track_album.npy')
print(pq.read_schema(O + 'artist_names.parquet'), pq.read_schema(O + 'track_text.parquet'), flush=True)
tt = pq.read_table(O + 'track_text.parquet', columns=['album_title', 'artist_name']).to_pandas(); n = len(tt); print(tt.head(5), n, flush=True)
df = pd.DataFrame(dict(art=art[:n], alb=alb[:n], cnt=cnt[:n], an=tt.artist_name.str.lower().str.strip(), al=tt.album_title.str.lower().str.strip())); df['trk'] = np.arange(n)
# artist name -> most popular artist id with that name ; album title -> most popular album id
ap = df.groupby(['an', 'art']).cnt.sum().reset_index().sort_values('cnt', ascending=False).drop_duplicates('an'); name2art = dict(zip(ap.an, zip(ap.art, ap.cnt)))
bp = df.groupby(['al', 'alb']).cnt.sum().reset_index().sort_values('cnt', ascending=False).drop_duplicates('al'); name2alb = dict(zip(bp.al, zip(bp.alb, bp.cnt)))
print('artists names', len(name2art), 'album titles', len(name2alb), flush=True)
o = np.lexsort((-df.cnt.values, df.art.values)); a_sorted = df.art.values[o]; a_start = np.searchsorted(a_sorted, np.arange(a_sorted.max() + 2))
o2 = np.lexsort((-df.cnt.values, df.alb.values)); b_sorted = df.alb.values[o2]; b_start = np.searchsorted(b_sorted, np.arange(b_sorted.max() + 2))
cur = np.load(OUT + 'holdout_ix.npy', mmap_mode='r')
disc = 1 / np.log2(np.arange(2, 52)); cd = np.concatenate([[0], np.cumsum(disc)])
def score(rec, hid):
    r = np.isin(rec, hid); nd = (r[:50] * disc[:len(r[:50])]).sum() / cd[min(50, len(hid))]; rc = r[:50].sum() / len(hid); return nd, rc
nq = d['ntrain'][val.qtid]; rows = []
for j, (qi, tid) in enumerate(zip(val.sel, val.qtid)):
    t = d['allt'][tid].strip(); hid = val.hid[j]; sd = val.seeds[j]
    base = score(np.asarray(cur[qi][:50]), hid); ra = rb = None
    if t in name2art and name2art[t][1] >= 20:
        a = name2art[t][0]; tr = o[a_start[a]:a_start[a + 1]][:60]; tr = tr[~np.isin(tr, sd)][:50]; ra = score(tr, hid)
    if t in name2alb and name2alb[t][1] >= 20:
        b = name2alb[t][0]; tr = o2[b_start[b]:b_start[b + 1]][:60]; tr = tr[~np.isin(tr, sd)][:50]; rb = score(tr, hid)
    rows.append((val.scen[j], nq[j], t, base, ra, rb))
hm = lambda x: 2 * np.mean([a for a, b in x]) * np.mean([b for a, b in x]) / (np.mean([a for a, b in x]) + np.mean([b for a, b in x]) + 1e-12) if len(x) else float('nan')
for lo, hi in [(0, 0), (1, 5), (6, 50), (51, 500), (501, 10 ** 9), (0, 10 ** 9)]:
    R = [r for r in rows if lo <= r[1] <= hi]; A = [r for r in R if r[4] is not None]; Bb = [r for r in R if r[5] is not None]
    print(f'n_train {lo}-{hi}: n={len(R)} base hm {hm([r[3] for r in R]):.4f} | artist-name match {len(A)}: base {hm([r[3] for r in A]):.4f} artist-top {hm([r[4] for r in A]):.4f} | album-title match {len(Bb)}: base {hm([r[3] for r in Bb]):.4f} album {hm([r[5] for r in Bb]):.4f}', flush=True)
    # oracle-free combination: use artist top tracks whenever the title is an artist name
    print('    replace-by-artist hm', round(hm([r[4] if r[4] is not None else r[3] for r in R]), 4))
import random; random.seed(0)
for r in random.sample([r for r in rows if r[4] is not None], 25): print(r[1], repr(r[2]), 'base %.3f/%.3f' % r[3], 'artist %.3f/%.3f' % r[4])
for r in random.sample([r for r in rows if r[5] is not None and r[4] is None], 15): print(r[1], repr(r[2]), 'base %.3f/%.3f' % r[3], 'album %.3f/%.3f' % r[5])
