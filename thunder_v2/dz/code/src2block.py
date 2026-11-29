"""Attach a top-M source (ix, sc) to an existing candidate set as a feature block (score, score/max, rank).
usage: src2block.py <tag> <block> <src_prefix>   (src_prefix_{holdout,test}_{ix,sc}.npy)"""
import numpy as np, torch, sys, os, json
OUT = os.path.expanduser('~/dz/feat/')
tag, blk, pre = sys.argv[1], sys.argv[2], os.path.expanduser(sys.argv[3])
dev = 'cuda'
json.dump([blk + '_sc', blk + '_nsc', blk + '_rank'], open(OUT + tag + '_' + blk + '_features.json', 'w'))
for which in ['holdout', 'test']:
    CA = np.load(OUT + tag + '_' + which + '_cand.npy')
    IX = np.load(pre + '_' + which + '_ix.npy', mmap_mode='r')
    SC = np.load(pre + '_' + which + '_sc.npy', mmap_mode='r')
    Q, C = CA.shape
    M = IX.shape[1]
    X = np.lib.format.open_memmap(OUT + tag + '_' + which + '_' + blk + '.npy', 'w+', np.float16, (Q, C, 3))
    BIG = 1 << 24
    hit = 0
    for b0 in range(0, Q, 2000):
        c = torch.tensor(CA[b0:b0 + 2000].astype(np.int64), device=dev)
        ix = torch.tensor(np.asarray(IX[b0:b0 + 2000]).astype(np.int64), device=dev)
        sc = torch.tensor(np.asarray(SC[b0:b0 + 2000]).astype(np.float32), device=dev)
        B = c.shape[0]
        row = torch.arange(B, device=dev)[:, None]
        ck = (row * BIG + c.clamp_min(0)).reshape(-1)
        ck[c.reshape(-1) < 0] = -1
        cks, order = torch.sort(ck)
        sk = (row * BIG + ix.clamp_min(0)).reshape(-1)
        v = (ix.reshape(-1) >= 0)
        pos = torch.searchsorted(cks, sk).clamp_max(len(cks) - 1)
        ok = v & (cks[pos] == sk)
        x = torch.full((B * C, 3), float('nan'), device=dev)
        slot = order[pos[ok]]
        mx = sc.max(1, keepdim=True).values.clamp_min(1e-12)
        x[slot, 0] = sc.reshape(-1)[ok]
        x[slot, 1] = (sc / mx).reshape(-1)[ok]
        x[slot, 2] = torch.arange(M, device=dev).expand(B, M).reshape(-1)[ok].float()
        hit += int(ok.sum())
        X[b0:b0 + 2000] = x.view(B, C, 3).half().cpu().numpy()
    X.flush()
    print(which, 'done; source entries matched to candidates: %.3f' % (hit / max(1, int((np.asarray(IX[:, 0]) >= 0).sum()) * M)), flush=True)
