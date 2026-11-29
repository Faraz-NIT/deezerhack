"""Tail diagnostic: recall of hidden tracks by training-count band for existing sources and for retrieval in Deezer's
pretrained collaborative-embedding space (per-seed nearest neighbours, optionally restricted to rare tracks)."""
import numpy as np, torch, os
from common import *
F = os.path.expanduser('~/dz/feat/'); S = os.path.expanduser('~/dz/src/')
dev = 'cuda'
d = load(); h = d['h']; nv = 1500
cnt = np.load(F + 'item_stats.npz')['cnt']
hid = lists(h['hid_ptr'], h['hid_idx'], range(nv)); seeds = lists(h['seed_ptr'], h['seed_idx'], range(nv)); scen = h['scenario'][:nv]
CA = np.load(F + 'v3_holdout_cand.npy')[:nv]
art = np.load(O + 'track_artist.npy'); alb = np.load(O + 'track_album.npy')
bands = [(0, 1), (1, 10), (10, 100), (100, 1e9)]
def table(name, IX, new_only=False):
    tot = np.zeros(4); hit = np.zeros(4); new = np.zeros(4)
    for i in range(nv):
        if len(seeds[i]) == 0: continue
        c = cnt[hid[i]]; a = np.isin(hid[i], IX[i]); n = a & ~np.isin(hid[i], CA[i])
        for k, (lo, hi) in enumerate(bands):
            m = (c >= lo) & (c < hi); tot[k] += m.sum(); hit[k] += (m & a).sum(); new[k] += (m & n).sum()
    print('%-34s' % name, ' '.join('%s: %.3f (new %.3f)' % (['cold', '1-9', '10-99', '100+'][k], hit[k] / tot[k], new[k] / tot[k]) for k in range(4)), '| all %.3f new %.4f' % (hit.sum() / tot.sum(), new.sum() / tot.sum()), flush=True)
table('v3 candidates (600)', CA)
for n in ['nn2', 'knnA', 'dnn']:
    table(n + ' top500', np.load(S + n + '_holdout_ix.npy', mmap_mode='r')[:nv])
table('meta top300', np.load(os.path.expanduser('~/dz/seq/out/meta_holdout_ix.npy'), mmap_mode='r')[:nv])
table('artcf top300', np.load(os.path.expanduser('~/dz/seq/out/artcf_holdout_ix.npy'), mmap_mode='r')[:nv])
# embedding-space retrieval
E = torch.tensor(np.load(O + 'collab_i8.npy'), device=dev); ES = torch.tensor(np.load(O + 'collab_scale.npy'), device=dev)
has = ES > 0
ids = torch.nonzero(has).squeeze(1)
En = (E[ids].float() * ES[ids][:, None]); En = (En / En.norm(dim=1, keepdim=True)).half()
cntt = torch.tensor(cnt, device=dev)[ids]
pos = torch.full((len(ES),), -1, device=dev, dtype=torch.int64); pos[ids] = torch.arange(len(ids), device=dev)
print('tracks with embedding', len(ids), 'of which train count <10:', int((cntt < 10).sum()), 'cold:', int((cntt == 0).sum()))
hidcov = np.mean([has[torch.tensor(hid[i], device=dev)].float().mean().item() for i in range(300)]); print('share of hidden tracks with a Deezer embedding: %.3f' % hidcov)
@torch.no_grad()
def embknn(mode, M=300, rare_only=False, p=8.0, k_each=200):
    out = np.full((nv, M), -1, np.int64)
    for i in range(nv):
        sd = torch.tensor(seeds[i].astype(np.int64), device=dev)
        if len(sd) == 0: continue
        ps = pos[sd]; ps = ps[ps >= 0]
        if len(ps) == 0: continue
        sim = (En[ps] @ En.T).float()                       # [S, n]
        if mode == 'cent':
            sc = sim.mean(0)
        elif mode == 'max':
            sc = sim.max(0).values
        else:                                               # sum of sharpened sims
            sc = sim.clamp_min(0).pow(p).sum(0)
        sc[ps] = -1e9
        if rare_only: sc[cntt >= 10] = -1e9
        out[i] = ids[torch.topk(sc, M).indices].cpu().numpy()
    return out
for mode, kw in [('cent', {}), ('max', {}), ('pow', dict(p=8.0)), ('pow', dict(p=20.0)), ('pow', dict(p=8.0, rare_only=True)), ('max', dict(rare_only=True)), ('cent', dict(rare_only=True))]:
    IX = embknn(mode, **kw)
    table('emb-%s %s top300' % (mode, kw), IX)
    if kw.get('rare_only') and mode == 'pow':
        # precision among the top-20 / top-50 rare-only list: how concentrated are the hits?
        for K in [10, 30, 100]:
            print('    rare-only precision@%d: %.4f' % (K, np.mean([np.isin(IX[i][:K], hid[i]).mean() for i in range(nv) if len(seeds[i])])))
