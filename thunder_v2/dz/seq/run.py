"""Generate top-M lists per scorer. usage: python run.py <holdout|test|both> <names comma-sep> [M=300] [nq]
Reads ~/dz/seq/params_<name>.json (per scenario-group hyperparameters); writes out/<name>_<set>_{ix,sc}.npy"""
import sys
from seqlib import *
which = sys.argv[1]; names = sys.argv[2].split(','); M = int(sys.argv[3]) if len(sys.argv) > 3 else 300
nq = int(sys.argv[4]) if len(sys.argv) > 4 else None
os.makedirs(OUT, exist_ok=True)
d = load(); h = d['h']; t0 = time.time()
m = Model(d['ptr'], d['idx'], d['N'], h['pl']); print('built', time.time() - t0, flush=True)
sets = ['holdout', 'test'] if which == 'both' else [which]
for name in names:
    fn, par, e = get_scorer(name, m, d)
    for st in sets:
        seeds, scen, hid = load_queries(d, st, nq if st == 'holdout' else None)
        t = time.time(); ix, sc = run_scorer(fn, seeds, scen, par, M=M, bs=int(os.environ.get('SEQ_BS', 100)), verbose=True)
        suf = '' if nq is None or st == 'test' else f'_n{nq}'
        np.save(OUT + f'{name}_{st}{suf}_ix.npy', ix); np.save(OUT + f'{name}_{st}{suf}_sc.npy', sc)
        print(name, st, ix.shape, f'{time.time()-t:.0f}s', flush=True)
        if hid is not None:
            nv = min(NVAL, len(hid)); metrics(ix[:nv], hid[:nv], scen[:nv], name=f'{name} val')
            print(name, 'cand recall@%d' % M, cand_recall(ix[:nv], hid[:nv]), flush=True)
    del e, fn
    torch.cuda.empty_cache()
