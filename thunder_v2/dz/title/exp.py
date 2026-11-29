"""Quick experiments: ensemble of fine-tuned + zero-shot similarity, length-normalised votes.
usage: python3 exp.py <ft E> <zs E>"""
from tcommon import *
import torch.nn.functional as F
d = get_data(); rec = Rec(d, build_Mt(d, 0.0)); val = Val(d)
ld = lambda f: F.normalize(torch.tensor(np.load(f).astype(np.float32), device=dev), dim=1)
E = ld(sys.argv[1]); Z = ld(sys.argv[2]); res = {}
base = dict(K=500, p=30, lam=0.0, beta=0.5, b=0.0, shrink=3.0, kap=0.0)
res['ft'] = val.ev(rec, E, name='ft', **base)['mean']
for w in [0.3, 0.5, 0.7]:
    Ec = F.normalize(torch.cat([w ** 0.5 * E, (1 - w) ** 0.5 * Z], 1), dim=1)
    for p in [30, 40]:
        res[f'ens w{w} p{p}'] = val.ev(rec, Ec, name=f'ens w={w} p={p}', **dict(base, p=p))['mean']
    del Ec
for c in [0.5]:
    rec5 = Rec(d, build_Mt(d, c), tag=f'c{c}')
    res[f'ft c{c}'] = val.ev(rec5, E, name=f'ft c={c}', **base)['mean']
    w = 0.5; Ec = F.normalize(torch.cat([w ** 0.5 * E, (1 - w) ** 0.5 * Z], 1), dim=1)
    res[f'ens w0.5 p40 c{c}'] = val.ev(rec5, Ec, name=f'ens w=0.5 p=40 c={c}', **dict(base, p=40))['mean']
    for bb in [-0.1, 0.1]:
        res[f'ft c{c} b{bb}'] = val.ev(rec5, E, name=f'ft c={c} b={bb}', **dict(base, b=bb))['mean']
json.dump(res, open(C + 'exp_res.json', 'w'), indent=1)
print('peak mem GB', torch.cuda.max_memory_allocated() / 1e9)
