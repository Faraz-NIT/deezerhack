"""Generalisation gap diagnostic: same metric on pseudo-queries built from TRAINING playlists vs holdout."""
import argparse
from nnlib import *
torch.set_num_threads(4)
ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); a = ap.parse_args()
ck = load_ckpt(a.ckpt); ca = ck['args']
D = prep(idmin=ca['idmin'], train=False); N = D['N']; h = D['h']; d = D['d']; ptr = d['ptr']; idx = d['idx']
model = Model(D, ca['d'], ca['layers'], ca['heads'], ca['dropout']).to(dev); model.load_state_dict(ck['model']); model.eval()
E, bias = all_items(model, N)
rng = np.random.default_rng(0)
cand = np.where(D['keep'] & (D['ln'] >= 26))[0]; pls = rng.choice(cand, 3000, replace=False); scen = rng.choice(6, 3000, p=W)
K = [0, 1, 5, 10, 10, 25]; seeds = []; hid = []; tt = []
for p, s in zip(pls, scen):
    full = idx[ptr[p]:ptr[p + 1]]
    if s == 5:
        m = np.zeros(len(full), bool); m[rng.choice(len(full), 25, replace=False)] = True; seeds.append(full[m]); hid.append(full[~m])
    else: seeds.append(full[:K[s]]); hid.append(full[K[s]:])
    tt.append(d['titles'][p] if HAS_TITLE[s] else None)
Q = encode_queries(model, seeds, tt); ix, _ = retrieve(Q, E, bias, seeds, 50, bs=128)
evaluate(ix, hid, scen, name='[TRAIN pseudo-queries len>=26]')
sel = [i for i in range(10000) if D['ln'][h['pl'][i]] >= 26][:3000]
seeds, tt, hid, scen = holdout_queries(D, sel)
Q = encode_queries(model, seeds, tt); ix, _ = retrieve(Q, E, bias, seeds, 50, bs=128)
evaluate(ix, hid, scen, name='[HOLDOUT queries   len>=26]')
