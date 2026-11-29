import numpy as np, pyarrow.parquet as pq, os, json
from common import *
d = load(); h = d['h']
cnt = np.load(os.path.expanduser('~/dz/feat/item_stats.npz'))['cnt']
tc = json.load(open(os.path.expanduser('~/dz/feat/title_cnt.json')))
art = np.load(O + 'track_artist.npy'); alb = np.load(O + 'track_album.npy'); pr = np.load(O + 'track_poprank.npy')
ts = lists(np.load(O + 'test_indptr.npy'), np.load(O + 'test_indices.npy')); tt = pq.read_table(O + 'test_meta.parquet')['title'].to_pylist()
sm = {(0, True): 0, (1, True): 1, (5, False): 2, (10, False): 3, (10, True): 4, (25, True): 5}
tsc = np.array([sm[(len(s), t is not None)] for s, t in zip(ts, tt)])
hs = lists(h['seed_ptr'], h['seed_idx']); hsc = h['scenario']; ht = [d['titles'][p] for p in h['pl']]
def desc(seeds, titles, scen, s):
    ix = np.flatnonzero(scen == s)[:5000]
    c = np.concatenate([cnt[seeds[i]] for i in ix]) if s else np.zeros(1)
    p = np.concatenate([pr[seeds[i]] for i in ix]) if s else np.zeros(1)
    na = np.mean([len(set(art[seeds[i]])) / len(seeds[i]) for i in ix]) if s else 0
    nb = np.mean([len(set(alb[seeds[i]])) / len(seeds[i]) for i in ix]) if s else 0
    t = np.array([tc.get(titles[i], 0) for i in ix]) if HAS_TITLE[s] else np.zeros(1)
    return 'seedcnt pct[10,25,50,75,90]=%s zero=%.3f | poprank med=%d | uniq art frac=%.3f alb=%.3f | titlecnt pct[10,25,50,75,90]=%s zero=%.3f' % (
        np.percentile(c, [10, 25, 50, 75, 90]).round(0).tolist(), (c == 0).mean(), np.median(p), na, nb, np.percentile(t, [10, 25, 50, 75, 90]).round(0).tolist(), (t == 0).mean())
for s in range(6):
    print(SC[s]); print('  test   ', desc(ts, tt, tsc, s)); print('  holdout', desc(hs, ht, hsc, s))
# random-25: are test seeds in "playlist order"? compare adjacency structure: fraction of consecutive seed pairs sharing album
for nm, seeds, scen in [('test', ts, tsc), ('holdout', hs, hsc)]:
    for s in [3, 4, 5]:
        ix = np.flatnonzero(scen == s)[:3000]
        print(nm, SC[s], 'consecutive same-album frac', np.mean([np.mean(alb[seeds[i]][1:] == alb[seeds[i]][:-1]) for i in ix]), 'same-artist', np.mean([np.mean(art[seeds[i]][1:] == art[seeds[i]][:-1]) for i in ix]))
