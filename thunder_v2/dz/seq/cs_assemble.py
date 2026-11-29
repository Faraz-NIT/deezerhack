"""Assemble the stacker feature block from per-scorer candidate scores (cs_run.py outputs).
usage: python cs_assemble.py <tag e.g. v3> <names comma-sep>
writes ~/dz/feat/<tag>_{holdout,test}_seqsc.npy float16 [Q,C,2k] and ~/dz/feat/<tag>_seqsc_features.json
 x_<name>     = raw score * scale (constant per scorer, chosen so values fit float16; see ~/dz/seq/cs/<tag>_scales.json)
 x_<name>_rel = raw score / the query's max score over all non-seed tracks
NaN = padding slot (cand < 0) or the scorer cannot score the query (no seeds / no known seeds). 0 = scored query, candidate gets nothing."""
import sys
from seqlib import *
tag = sys.argv[1]; names = sys.argv[2].split(',')
CS = os.path.expanduser('~/dz/seq/cs/'); FE = os.path.expanduser('~/dz/feat/')
scales = {}
for st in ['holdout', 'test']:
    cand = np.load(FE + f'{tag}_{st}_cand.npy'); Q, C = cand.shape; pad = cand < 0
    out = np.lib.format.open_memmap(FE + f'{tag}_{st}_seqsc.npy.tmp', mode='w+', dtype=np.float16, shape=(Q, C, 2 * len(names)))
    for k, n in enumerate(names):
        raw = np.load(CS + f'{tag}_{st}_{n}_raw.npy'); mx = np.load(CS + f'{tag}_{st}_{n}_max.npy')
        if st == 'holdout':
            pos = raw[::20][raw[::20] > 0]; q = float(np.quantile(pos, 0.999)) if len(pos) else 1.0
            scales[n] = float(10.0 ** np.round(np.log10(1000.0 / q)))
        bad = pad | (mx <= 0)[:, None]
        a = np.clip(raw * scales[n], 0, 6e4).astype(np.float16); a[bad] = np.nan; out[:, :, 2 * k] = a
        r = (raw / np.maximum(mx, 1e-30)[:, None]).astype(np.float16); r[bad] = np.nan; out[:, :, 2 * k + 1] = r
        print(st, n, 'scale', scales[n], 'raw max', float(raw.max()), 'scored queries', int((mx > 0).sum()), 'NaN frac', float(bad.mean()),
              'frac of nonzero raw that became 0 in float16', float(((a == 0) & (raw > 0) & ~bad).sum() / max((raw > 0).sum(), 1)), flush=True)
    out.flush(); del out
    os.replace(FE + f'{tag}_{st}_seqsc.npy.tmp', FE + f'{tag}_{st}_seqsc.npy')
feats = [f for n in names for f in (f'x_{n}', f'x_{n}_rel')]
json.dump(feats, open(FE + f'{tag}_seqsc_features.json', 'w')); json.dump(scales, open(CS + f'{tag}_scales.json', 'w'), indent=1)
print('features', feats)
# ---- verification against the saved top-300 lists: a candidate that is in a scorer's list must carry the same score
rng = np.random.default_rng(0)
for st in ['holdout', 'test']:
    cand = np.load(FE + f'{tag}_{st}_cand.npy'); blk = np.load(FE + f'{tag}_{st}_seqsc.npy', mmap_mode='r')
    qs = rng.choice(len(cand), 1500, replace=False)
    for k, n in enumerate(names):
        if not os.path.exists(OUT + f'{n}_{st}_ix.npy'): continue
        ix = np.load(OUT + f'{n}_{st}_ix.npy', mmap_mode='r'); sc = np.load(OUT + f'{n}_{st}_sc.npy', mmap_mode='r')
        nm = 0; bad = 0; miss_top = 0; worst = 0.0
        for q in qs:
            li = np.array(ix[q]); ls = np.array(sc[q]); v = li >= 0
            if not v.any(): continue
            pos = {t: j for j, t in enumerate(li[v])}
            cq = cand[q]; row = np.array(blk[q, :, 2 * k], dtype=np.float32) / scales[n]; rel = np.array(blk[q, :, 2 * k + 1], dtype=np.float32)
            for c in range(len(cq)):
                j = pos.get(cq[c])
                if j is None: continue
                nm += 1; e1 = abs(row[c] - ls[j]) / max(ls[j], 1e-30); e2 = abs(rel[c] - ls[j] / ls[0])
                if not (e1 < 5e-3 or abs(row[c] - ls[j]) * scales[n] < 1e-4) or not e2 < 5e-3: bad += 1; worst = max(worst, float(e1))
        print(f'verify {st} {n}: {nm} (query,candidate) pairs found in the top-300 list, mismatches {bad} (worst rel err {worst:.2g})', flush=True)
