"""Evaluate concatenated-embedding ensembles of checkpoints on val10k (score = sum_i w_i * score_i). Read-only, low memory."""
import argparse
from nnlib import *
torch.set_num_threads(4)
ap = argparse.ArgumentParser(); ap.add_argument('--ckpts', nargs='+', required=True); ap.add_argument('--ws', nargs='+', default=None)
ap.add_argument('--nv', type=int, default=10000); ap.add_argument('--bs', type=int, default=128)
a = ap.parse_args()
cas = [load_ckpt(c)['args'] for c in a.ckpts]; dtot = sum(c['d'] for c in cas)
E = None; off = 0; Qs = []; bs_ = []
for path, c in zip(a.ckpts, cas):
    D, model = build(c); N = D['N']
    if E is None:
        E = torch.empty(N, dtot + 1, dtype=torch.float16, device=dev); seeds, tt, hid, scen = holdout_queries(D, range(a.nv))
    model.load_state_dict(load_ckpt(path)['model']); model.eval()
    Ei, bi = all_items(model, N); E[:, off:off + c['d']] = Ei[:, :c['d']]; off += c['d']; bs_.append(bi); Qs.append(encode_queries(model, seeds, tt))
    del model, Ei, D; torch.cuda.empty_cache()
    print('loaded', path, flush=True)
for ws in (a.ws or [','.join(['1'] * len(Qs))]):
    w = [float(x) for x in ws.split(',')]; assert len(w) == len(Qs)
    bias = sum(wi * b for wi, b in zip(w, bs_)); E[:, dtot] = bias.half(); Q = torch.cat([wi * q for wi, q in zip(w, Qs)], 1)
    ix, _ = retrieve(Q, E, bias, seeds, 50, bs=a.bs); evaluate(ix, hid, scen, name=f'[ens w={ws}]')
