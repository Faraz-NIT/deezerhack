"""Score arbitrary candidate lists with each scorer (features for a stacker).
usage: python score_cands.py <holdout|test> <names comma-sep> <cand_ix.npy [Q,C] int, -1 pad> <out_prefix> [nq]
writes <out_prefix>_<name>.npy float32 [Q,C] (0 = no score / seed-less query)."""
import sys
from seqlib import *
st = sys.argv[1]; names = sys.argv[2].split(','); cand = np.load(sys.argv[3]); pref = sys.argv[4]
nq = int(sys.argv[5]) if len(sys.argv) > 5 else None
d = load(); h = d['h']
m = Model(d['ptr'], d['idx'], d['N'], h['pl'])
seeds, scen, hid = load_queries(d, st, nq if st == 'holdout' else None)
cand = cand[:len(seeds)]
for name in names:
    fn, par, e = get_scorer(name, m, d)
    t = time.time(); sc = score_cands(fn, seeds, scen, par, cand, bs=int(os.environ.get('SEQ_BS', 100)), verbose=True)
    np.save(f'{pref}_{name}.npy', sc); print(name, sc.shape, 'nonzero frac', float((sc > 0).mean()), f'{time.time()-t:.0f}s', flush=True)
    del e, fn
    torch.cuda.empty_cache()
