"""Quick check for the dense 'neural playlist-neighbour' retriever: cosine vs dot, p_train_full vs p_train_pref10.
For validation queries: K nearest NON-holdout training playlists in tower space -> items voted with min-max normalised similarity."""
import argparse, numpy as np, torch, os, sys
sys.path.insert(0, os.path.expanduser('~/dz/code'))
from common import *
ap = argparse.ArgumentParser(); ap.add_argument('--dir', default='~/dz/nn/out_v2'); ap.add_argument('--nv', type=int, default=2000); ap.add_argument('--K', type=int, default=200)
a = ap.parse_args(); DIR = os.path.expanduser(a.dir); dev = 'cuda'; torch.set_num_threads(4)
d = load(); h = d['h']; N = d['N']; nv = a.nv
ptr = torch.as_tensor(d['ptr'], device=dev); idx = torch.as_tensor(d['idx'], device=dev).long()
seeds = lists(h['seed_ptr'], h['seed_idx'], range(nv)); hid = lists(h['hid_ptr'], h['hid_idx'], range(nv)); scen = h['scenario'][:nv]
Q = torch.as_tensor(np.load(DIR + '/q_holdout.npy', mmap_mode='r')[:nv].astype(np.float32), device=dev)
hold = torch.as_tensor(h['pl'], device=dev); ln = torch.as_tensor(np.diff(d['ptr']), device=dev)
for pname in ('p_train_pref10', 'p_train_full'):
    P = torch.as_tensor(np.load(DIR + f'/{pname}.npy'), device=dev).float()
    for sim in ('cosine', 'dot'):
        Pn = torch.nn.functional.normalize(P, dim=1) if sim == 'cosine' else P
        Qn = torch.nn.functional.normalize(Q, dim=1) if sim == 'cosine' else Q
        recs = np.zeros((nv, 50), np.int64)
        for i in range(0, nv, 100):
            S = Qn[i:i + 100] @ Pn.T; S[:, hold] = -1e9; S[:, ln < 2] = -1e9
            w, p = torch.topk(S, a.K, dim=1); B = len(w)
            w = (w - w[:, -1:]) / (w[:, :1] - w[:, -1:] + 1e-9) + 0.05
            out = torch.zeros(B, N, device=dev)
            fb = torch.arange(B, device=dev).repeat_interleave(a.K); rep, it = expand(ptr, idx, p.reshape(-1))
            out.view(-1).index_add_(0, fb[rep] * N + it, w.reshape(-1)[rep])
            sl = seeds[i:i + B]; qb = torch.as_tensor(np.repeat(np.arange(B), [len(x) for x in sl]), device=dev)
            if len(qb): out[qb, torch.as_tensor(np.concatenate(sl).astype(np.int64), device=dev)] = -1
            recs[i:i + B] = torch.topk(out, 50, dim=1).indices.cpu().numpy(); del out, S
        evaluate(recs, hid, scen, name=f'[nbr {pname} {sim} K={a.K}]')
    del P
