"""Neural two-tower score for every candidate: q . item_emb + bias.
usage: nnfeat.py <tag> [nn_dir=~/dz/nn/out] [block=nn]"""
import numpy as np, torch, sys, os, json
OUT = os.path.expanduser('~/dz/feat/')
tag = sys.argv[1]
nd = os.path.expanduser(sys.argv[2] if len(sys.argv) > 2 else '~/dz/nn/out') + '/'
blk = sys.argv[3] if len(sys.argv) > 3 else 'nn'
dev = 'cuda'
E = torch.tensor(np.load(nd + 'item_emb.npy'), device=dev)
bias = torch.tensor(np.load(nd + 'item_bias.npy'), device=dev)
json.dump([blk + '_dot', blk + '_dot_z', blk + '_dot_rank'], open(OUT + tag + '_' + blk + '_features.json', 'w'))
for which in ['holdout', 'test']:
    q = np.load(nd + 'q_' + which + '.npy')
    CA = np.load(OUT + tag + '_' + which + '_cand.npy')
    Q, C = CA.shape
    X = np.lib.format.open_memmap(OUT + tag + '_' + which + '_' + blk + '.npy', 'w+', np.float16, (Q, C, 3))
    for b0 in range(0, Q, 2000):
        c = torch.tensor(CA[b0:b0 + 2000].astype(np.int64), device=dev)
        ok = c >= 0
        cc = c.clamp_min(0)
        s = torch.einsum('bcd,bd->bc', E[cc].float(), torch.tensor(q[b0:b0 + 2000], device=dev).float()) + bias[cc]
        s = s.masked_fill(~ok, float('nan'))
        mu = s.nanmean(1, keepdim=True)
        sd = ((s - mu) ** 2).nanmean(1, keepdim=True).sqrt().clamp_min(1e-6)
        rk = (-s.masked_fill(~ok, -1e9)).argsort(1).argsort(1).float().masked_fill(~ok, float('nan'))
        X[b0:b0 + 2000] = torch.stack([s, (s - mu) / sd, rk], -1).half().cpu().numpy()
    X.flush()
    print(which, 'done', flush=True)
