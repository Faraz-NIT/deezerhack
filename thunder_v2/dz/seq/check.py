"""Sanity checks on the deliverables in ~/dz/seq/out."""
import glob
from seqlib import *
d = load(); h = d['h']
Q = {'holdout': load_queries(d, 'holdout'), 'test': load_queries(d, 'test')}
for f in sorted(glob.glob(OUT + '*_ix.npy')):
    ix = np.load(f); sc = np.load(f.replace('_ix.npy', '_sc.npy')); st = 'holdout' if 'holdout' in f else 'test'
    seeds, scen, hid = Q[st]
    assert ix.dtype == np.int32 and sc.dtype == np.float32 and ix.shape == sc.shape and len(ix) == len(seeds), f
    assert (np.diff(sc, axis=1) <= 1e-6 * np.abs(sc[:, :-1]) + 1e-12).all(), f + ' not sorted'
    assert ((ix >= 0) == (sc > 0)).all(), f + ' pad mismatch'
    assert (ix[scen == 0] == -1).all(), f + ' title-only rows not empty'
    rng = np.random.default_rng(0); bad = dup = 0
    for i in rng.choice(len(seeds), 3000, replace=False):
        v = ix[i][ix[i] >= 0]; bad += np.isin(v, seeds[i]).sum(); dup += len(v) - len(np.unique(v))
    assert bad == 0 and dup == 0, f + f' seeds in recs {bad} dups {dup}'
    print(os.path.basename(f), ix.shape, 'rows with cands', int((ix[:, 0] >= 0).sum()), 'mean #cands', float((ix >= 0).sum(1).mean()), 'OK', flush=True)
