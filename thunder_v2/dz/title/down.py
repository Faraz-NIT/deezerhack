"""Downstream check of title_emb: plug fuzzy title similarity into the playlist-neighbour CF of ~/dz/code/knn.py
(instead of exact title match) and score ALL scenarios on validation.  usage: python3 down.py <nv> <ft E> <zs E>"""
from tcommon import *
import knn as KM
import torch.nn.functional as F
nv = int(sys.argv[1]); d = get_data(); h = d['h']; t0 = time.time()
m = KM.KNN(d['ptr'], d['idx'], d['titles'], d['N'], exclude=h['pl']); print('knn built', time.time() - t0, flush=True)
seeds = lists(h['seed_ptr'], h['seed_idx'], range(nv)); hid = lists(h['hid_ptr'], h['hid_idx'], range(nv)); scen = h['scenario'][:nv]
titles = [d['titles'][p] if HAS_TITLE[s] else None for p, s in zip(h['pl'][:nv], scen)]; qtid = d['h_tid'][:nv]
kn2my = np.zeros(len(m.t2id), np.int64)
for t, i in m.t2id.items(): kn2my[i] = d['t2i'][t]
kn2my = torch.tensor(kn2my, device=dev)
ld = lambda f: F.normalize(torch.tensor(np.load(f).astype(np.float32), device=dev), dim=1)
EMB = dict(ft=ld(sys.argv[2]), zs=ld(sys.argv[3])); EK = {k: v[kn2my] for k, v in EMB.items()}
base = dict(K=1000, a=0.41, c=0.49, g=1.43, b=0.085, nb=10)


@torch.no_grad()
def recommend(sd, tl, qt, mode='exact', tw=0.91, ta=0.58, Kt=50, p=30.0, emb='ft', K=1000, a=0.41, c=0.49, g=1.43, b=0.085, nb=10, topn=50):
    B = len(sd)
    if mode == 'exact': S = m.sims(sd, tl, a, tw, ta)
    else:
        S = m.sims(sd, [None] * B, a, 0.0, ta)
        if mode == 'fuzzy' and (qt >= 0).any():
            qi = torch.tensor(np.where(qt >= 0)[0], device=dev); q = torch.tensor(qt[qt >= 0], device=dev)
            v, i = torch.topk(EMB[emb][q] @ EK[emb].t(), Kt, dim=1); w = v.clamp(min=0).pow(p)
            tb = qi.repeat_interleave(Kt); tt = i.reshape(-1); ww = w.reshape(-1)
            rep, pl = KM.expand(m.tptr, m.tidx, tt); tcnt = (m.tptr[tt + 1] - m.tptr[tt]).float()
            S.view(-1).index_add_(0, tb[rep] * m.P + pl, (tw * ww * tcnt.pow(-ta))[rep])
    S = S / (m.len + nb).pow(c)
    w, pp = torch.topk(S, K, dim=1); w = w.pow(g); del S
    out = torch.zeros(B, m.N, device=dev)
    fp = pp.reshape(-1); fw = w.reshape(-1); nz = fw > 0; fb = torch.arange(B, device=dev).repeat_interleave(K)[nz]; fp = fp[nz]; fw = fw[nz]
    rep, it = KM.expand(m.rptr, m.ridx, fp)
    out.view(-1).index_add_(0, fb[rep] * m.N + it, fw[rep]); del rep, it
    out /= (m.cnt + 5).pow(b)
    qb = torch.tensor(np.repeat(np.arange(B), [len(x) for x in sd]), device=dev); qtk = torch.tensor(np.concatenate(sd).astype(np.int64), device=dev)
    out[qb, qtk] = -1
    return torch.topk(out, topn, dim=1).indices.cpu().numpy()


def ev(name, bs=48, **kw):
    t1 = time.time(); I = []
    for i in range(0, nv, bs):
        I.append(recommend(seeds[i:i + bs], titles[i:i + bs], qtid[i:i + bs], **kw)); torch.cuda.empty_cache()
    sc, out, _, _ = evaluate(np.concatenate(I), hid, scen, name=f'{name} {kw} ({time.time() - t1:.0f}s)'); return {k: v[2] for k, v in out.items()}


res = {}
res['no title'] = ev('no title', mode='none')
res['exact'] = ev('exact title', mode='exact')
for emb, p in [('ft', 30.0), ('zs', 40.0)]:
    for kw in [dict(Kt=50, p=p), dict(Kt=50, p=p, tw=2.0), dict(Kt=200, p=p), dict(Kt=50, p=p / 2), dict(Kt=50, p=p, ta=0.3), dict(Kt=10, p=p)]:
        res[f'fuzzy {emb} {kw}'] = ev(f'fuzzy {emb}', mode='fuzzy', emb=emb, **kw)
    json.dump(res, open(C + 'down_res.json', 'w'), indent=1)
print('done', time.time() - t0, 'peak mem GB', torch.cuda.max_memory_allocated() / 1e9)
