"""Exact scorer values for external candidate lists (stacker features).
usage: python cs_run.py <tag e.g. v3> <names comma-sep> [sets=holdout,test]
reads ~/dz/feat/<tag>_<set>_cand.npy int [Q,C]; writes ~/dz/seq/cs/<tag>_<set>_<name>_{raw,max}.npy (float32 [Q,C], [Q])"""
import sys
from seqlib import *
tag = sys.argv[1]; names = sys.argv[2].split(','); sets = sys.argv[3].split(',') if len(sys.argv) > 3 else ['holdout', 'test']
CS = os.path.expanduser('~/dz/seq/cs/'); os.makedirs(CS, exist_ok=True)
d = load(); h = d['h']; m = Model(d['ptr'], d['idx'], d['N'], h['pl'])
for name in names:
    fn, par, e = get_scorer(name, m, d)
    for st in sets:
        cand = np.load(os.path.expanduser(f'~/dz/feat/{tag}_{st}_cand.npy')); seeds, scen, hid = load_queries(d, st)
        assert len(cand) == len(seeds)
        t = time.time(); raw, mx = score_cands(fn, seeds, scen, par, cand, bs=int(os.environ.get('SEQ_BS', 100)), return_max=True)
        np.save(CS + f'{tag}_{st}_{name}_raw.npy', raw); np.save(CS + f'{tag}_{st}_{name}_max.npy', mx)
        print(name, st, raw.shape, 'scored queries', int((mx > 0).sum()), 'nonzero frac', float((raw > 0).mean()), f'{time.time()-t:.0f}s', flush=True)
    del e, fn; torch.cuda.empty_cache()
