"""Experiment: title -> playlist retrieval in the shared (title, content) space of the fine-tuned model, blended with title-kNN votes.
usage: python3 plret.py <model tag> [title cfg json]"""
from tcommon import *
import torch.nn as nn, torch.nn.functional as F
tag = sys.argv[1]
cfg = json.loads(sys.argv[2]) if len(sys.argv) > 2 else dict(K=500, p=30, lam=0.0, beta=0.5, shrink=3.0, kap=0.0)
Rec.MAXE = 15_000_000
t0 = time.time(); d = get_data(); rec = Rec(d, build_Mt(d, 0.0)); val = Val(d); P = len(d['ptr']) - 1; T = d['T']; ptr = d['ptr']; idx = d['idx']


def get_content():
    f = C + 'content.npy'
    if os.path.exists(f): return torch.tensor(np.load(f), device=dev).float()
    X = torch.tensor(np.load(O + 'collab_i8.npy'), device=dev); hasE = torch.tensor(np.load(O + 'collab_scale.npy') > 0, device=dev)
    content = torch.zeros(P, 128, device=dev); nemb = torch.zeros(P, device=dev)
    gidx = torch.tensor(idx, device=dev, dtype=torch.int64); gptr = torch.tensor(ptr, device=dev); keep_t = torch.tensor(d['keep'], device=dev)
    for s in range(0, P, 20000):
        e = min(P, s + 20000); it = gidx[gptr[s]:gptr[e]]
        row = torch.repeat_interleave(torch.arange(s, e, device=dev), gptr[s + 1:e + 1] - gptr[s:e])
        m = hasE[it] & keep_t[row]; it = it[m]; row = row[m]
        content.index_add_(0, row, F.normalize(X[it].float(), dim=1)); nemb.index_add_(0, row, torch.ones(len(row), device=dev))
    content = F.normalize(content, dim=1); content[~((nemb >= 3) & keep_t)] = 0  # holdout / too few embedded tracks -> zero row
    np.save(f, content.cpu().numpy().astype(np.float16)); return content


content = get_content(); valid = content.abs().sum(1) > 0; print('content', content.shape, int(valid.sum()), time.time() - t0, flush=True)
ctow = nn.Sequential(nn.Linear(128, 1024), nn.GELU(), nn.Linear(1024, 768)).to(dev); ctow.load_state_dict(torch.load(D + f'model_{tag}/content_tower.pt'))
with torch.no_grad(): Cn = F.normalize(ctow(content), dim=1); Cn[~valid] = 0; Cn = Cn.half()
del content
E = F.normalize(torch.tensor(np.load(C + f'ft_{tag}_E.npy').astype(np.float32), device=dev), dim=1); Eh = E.half()
# stack playlist rows under the title rows: row T+p = playlist p (binary)
plen = torch.tensor(np.diff(ptr), device=dev, dtype=torch.float32)
rowsum = torch.zeros(T, device=dev).index_add_(0, torch.repeat_interleave(torch.arange(T, device=dev), rec.tptr[1:] - rec.tptr[:-1]), rec.tval)
nt = len(rec.tcol)
rec.tptr = torch.cat([rec.tptr, nt + torch.tensor(ptr[1:], device=dev)]); rec.tcol = torch.cat([rec.tcol, torch.tensor(idx, device=dev)]); rec.tval = torch.cat([rec.tval, torch.ones(len(idx), device=dev)])
print('stacked', time.time() - t0, flush=True)


@torch.no_grad()
def wfn(q, alpha=1.0, Kp=1000, s=30.0, title=True):
    B = len(q); ar = torch.arange(B, device=dev); R = []; Cc = []; V = []
    if title:
        r, c, v = rec.weights(E, q, **cfg); tm = torch.zeros(B, device=dev).index_add_(0, r, v * rowsum[c]).clamp(min=1e-20)
        R.append(r); Cc.append(c); V.append(v / tm[r])
    if alpha > 0:
        S = (Eh[q] @ Cn.t()).float(); v, i = torch.topk(S, Kp, dim=1); w = torch.exp(s * (v - v[:, :1]))
        w = w / (w * plen[i]).sum(1, keepdim=True) * alpha
        R.append(ar.repeat_interleave(Kp)); Cc.append(T + i.reshape(-1)); V.append(w.reshape(-1))
    return torch.cat(R), torch.cat(Cc), torch.cat(V)


def ev(name, bs=32, **kw):
    I = []
    for i in range(0, len(val.qtid), bs):
        q = torch.tensor(val.qtid[i:i + bs], device=dev, dtype=torch.int64)
        ix, _ = rec.score(wfn(q, **kw), len(q), val.seeds[i:i + bs], b=0.0, topn=50); I.append(ix.cpu().numpy())
        del ix; torch.cuda.empty_cache()
    _, out, nd, rc = evaluate(np.concatenate(I), val.hid, val.scen, verbose=False)
    print(f"{name} {kw} | s0 hm {out['title_only'][2]:.4f} s1 hm {out['title_first_1'][2]:.4f} mean {(out['title_only'][2] + out['title_first_1'][2]) / 2:.4f}", flush=True)
    return (out['title_only'][2] + out['title_first_1'][2]) / 2


res = {}
res['title only'] = ev('title-kNN only', alpha=0.0)
for Kp, s in [(1000, 30.0), (1000, 60.0), (200, 30.0), (5000, 30.0), (5000, 15.0)]:
    res[f'pl only Kp{Kp} s{s}'] = ev('playlist-retrieval only', title=False, Kp=Kp, s=s)
bk = max([(v, k) for k, v in res.items() if k.startswith('pl only')])[1]; Kp = int(bk.split('Kp')[1].split()[0]); s = float(bk.split(' s')[1])
for alpha in [0.1, 0.3, 1.0]:
    res[f'blend a{alpha}'] = ev('blend', alpha=alpha, Kp=Kp, s=s)
json.dump(res, open(C + f'plret_{tag}.json', 'w'), indent=1); print('peak mem GB', torch.cuda.max_memory_allocated() / 1e9, time.time() - t0)
