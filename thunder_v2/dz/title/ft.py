"""Fine-tune a text encoder: title <-> playlist content (collab-embedding centroid) InfoNCE (GradCache, big batches),
optionally + title -> track sampled softmax. Trains only on non-holdout playlists."""
from tcommon import *
from transformers import AutoTokenizer, AutoModel
import argparse, math, torch.nn as nn, torch.nn.functional as F
ap = argparse.ArgumentParser()
ap.add_argument('--model', default='intfloat/multilingual-e5-base'); ap.add_argument('--prefix', default='query: ')
ap.add_argument('--tag', default='v1'); ap.add_argument('--bs', type=int, default=8192); ap.add_argument('--chunk', type=int, default=1024)
ap.add_argument('--steps', type=int, default=600); ap.add_argument('--lr', type=float, default=3e-5); ap.add_argument('--alpha', type=float, default=0.5)
ap.add_argument('--m', type=int, default=4); ap.add_argument('--eval_every', type=int, default=100); ap.add_argument('--tau', type=float, default=0.05)
ap.add_argument('--wtrk', type=float, default=0.0); ap.add_argument('--r', type=int, default=4); ap.add_argument('--freeze_emb', type=int, default=1)
ap.add_argument('--wtt', type=float, default=0.0)
a = ap.parse_args(); print(a, flush=True)
torch.manual_seed(0); np.random.seed(0)
t0 = time.time(); d = get_data(); Mt = build_Mt(d, 0.0); rec = Rec(d, Mt); val = Val(d); print('data', time.time() - t0, flush=True)
P = len(d['ptr']) - 1; ptr = d['ptr']; idx = d['idx']
# ---- playlist content = normalised mean of unit collab vectors (non-holdout playlists only)
X = torch.tensor(np.load(O + 'collab_i8.npy'), device=dev); hasE = torch.tensor(np.load(O + 'collab_scale.npy') > 0, device=dev)
content = torch.zeros(P, 128, device=dev); nemb = torch.zeros(P, device=dev)
gidx = torch.tensor(idx, device=dev, dtype=torch.int64); gptr = torch.tensor(ptr, device=dev)
keep_t = torch.tensor(d['keep'], device=dev)
for s in range(0, P, 20000):
    e = min(P, s + 20000); it = gidx[gptr[s]:gptr[e]]
    row = torch.repeat_interleave(torch.arange(s, e, device=dev), gptr[s + 1:e + 1] - gptr[s:e])
    m = hasE[it] & keep_t[row]; it = it[m]; row = row[m]
    content.index_add_(0, row, F.normalize(X[it].float(), dim=1)); nemb.index_add_(0, row, torch.ones(len(row), device=dev))
content = F.normalize(content, dim=1); valid = (nemb >= 3) & keep_t
print('valid playlists', int(valid.sum()), 'of keep', int(keep_t.sum()), time.time() - t0, flush=True)
if a.wtrk == 0: del X
del gidx; torch.cuda.empty_cache()
if a.wtt > 0:  # title<->title positives: two non-holdout playlists that share a track (random walk playlist -> track -> playlist)
    ln = np.diff(ptr); rows = np.repeat(np.arange(P, dtype=np.int32), ln); km = d['keep'][rows]; cols = idx[km]; rws = rows[km]
    oo = np.argsort(cols, kind='stable'); cc = np.bincount(cols, minlength=d['N']); cp = np.zeros(d['N'] + 1, np.int64); cp[1:] = np.cumsum(cc)
    cptr = torch.tensor(cp, device=dev); cidx = torch.tensor(rws[oo], device=dev); gidx = torch.tensor(idx, device=dev)  # int32
    del rows, km, cols, rws, oo; print('tt index', time.time() - t0, flush=True)
# ---- title -> playlists index
vp = torch.nonzero(valid).squeeze(1); ptid = torch.tensor(d['ptid'], device=dev)
o = torch.argsort(ptid[vp], stable=True); tidx = vp[o]; nt = torch.bincount(ptid[vp], minlength=d['T'])
tptr = torch.zeros(d['T'] + 1, dtype=torch.int64, device=dev); tptr[1:] = torch.cumsum(nt, 0)
wt = nt.float().pow(a.alpha); wt[nt == 0] = 0; print('train titles', int((nt > 0).sum()), flush=True)
# ---- model
tok = AutoTokenizer.from_pretrained(a.model); enc = AutoModel.from_pretrained(a.model).to(dev)
ids, am = tokenize(tok, d['allt'], a.prefix); ids = ids.to(dev); am = am.to(dev); tlen = am.sum(1)
if a.freeze_emb:
    for p in enc.embeddings.parameters(): p.requires_grad = False
dim = enc.config.hidden_size
ctow = nn.Sequential(nn.Linear(128, 1024), nn.GELU(), nn.Linear(1024, dim)).to(dev)
lscale = nn.Parameter(torch.tensor(math.log(1 / a.tau), device=dev)); lscale2 = nn.Parameter(torch.tensor(math.log(1 / a.tau), device=dev))
groups = [dict(params=[p for p in enc.parameters() if p.requires_grad], lr=a.lr), dict(params=list(ctow.parameters()) + [lscale, lscale2], lr=1e-3)]
opt = torch.optim.AdamW(groups, weight_decay=0.01)
warm = max(10, a.steps // 20)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps)))))
enc.eval()  # no dropout (GradCache needs deterministic forwards)


def fwd(i):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        return pool(enc, ids[i], am[i]).float()


def evaluate_now(step):
    E = embed_all(enc, ids, am); best = (0, None)
    for cfg in [dict(K=100, p=5, lam=0, beta=0.5), dict(K=100, p=5, lam=1, beta=0.5), dict(K=100, p=10, lam=1, beta=0.5), dict(K=100, p=20, lam=1, beta=0.5),
                dict(K=100, p=10, lam=1, beta=0.3), dict(K=100, p=10, lam=3, beta=0.5)]:
        r = val.ev(rec, E, bs=32, name=f'step {step} {cfg}', **cfg)
        if r['mean'] > best[0]: best = (r['mean'], cfg)
    enc.eval(); return best[0], E


best = 0; tl = 0; tl2 = 0; t1 = time.time(); B = a.bs; ar = torch.arange(B, device=dev); eye = torch.eye(B, device=dev, dtype=torch.bool)
for step in range(a.steps):
    t = torch.multinomial(wt, B, replacement=False)
    pl = tidx[(tptr[t][:, None] + (torch.rand(B, a.m, device=dev) * nt[t][:, None]).long())]  # [B,m]
    cin = F.normalize(content[pl].mean(1), dim=1)
    allq = t
    if a.wtt > 0:
        lnp = gptr[pl + 1] - gptr[pl]; tr = gidx[gptr[pl] + (torch.rand(B, a.m, device=dev) * lnp).long()].long()
        cn = cptr[tr + 1] - cptr[tr]; p2 = cidx[cptr[tr] + (torch.rand(B, a.m, device=dev) * cn).long()].long()
        t2 = ptid[p2]; ok = t2 != t[:, None]; t2 = t2[ar, ok.float().argmax(1)]; ok = ok.any(1); allq = torch.cat([t, t2])
    perm = torch.argsort(tlen[allq]); qs = allq[perm]  # sort by token length -> less padding per chunk
    with torch.no_grad():
        Zs = torch.cat([fwd(qs[i:i + a.chunk]) for i in range(0, len(qs), a.chunk)])
    Z = torch.empty_like(Zs); Z[perm] = Zs; Z.requires_grad_(True)
    Zn = F.normalize(Z, dim=1); Cn = F.normalize(ctow(cin), dim=1)
    lg = lscale.exp().clamp(max=100) * Zn[:B] @ Cn.t()
    loss = 0.5 * (F.cross_entropy(lg, ar) + F.cross_entropy(lg.t(), ar)); l2 = torch.zeros((), device=dev)
    if a.wtt > 0:
        lt = lscale2.exp().clamp(max=100) * Zn[:B] @ Zn[B:].t()
        lt = lt.masked_fill((t2[None, :] == t[:, None]) | ((t2[None, :] == t2[:, None]) & ~eye), -1e4)
        l2 = 0.5 * (F.cross_entropy(lt[ok], ar[ok]) + F.cross_entropy(lt.t()[ok], ar[ok]))
    opt.zero_grad(set_to_none=True); (loss + a.wtt * l2).backward(); g = Z.grad[perm]
    for i in range(0, len(qs), a.chunk):
        (fwd(qs[i:i + a.chunk]) * g[i:i + a.chunk]).sum().backward()
    torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
    opt.step(); sched.step(); tl += loss.item(); tl2 += l2.item()
    if (step + 1) % 20 == 0:
        print(f'step {step + 1} loss {tl / 20:.4f} tt {tl2 / 20:.4f} scale {lscale.exp().item():.1f} t/step {(time.time() - t1) / (step + 1):.2f}s mem {torch.cuda.max_memory_allocated() / 1e9:.1f}GB', flush=True); tl = 0; tl2 = 0
    if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
        sc, E = evaluate_now(step + 1)
        if sc > best:
            best = sc; np.save(C + f'ft_{a.tag}_E.npy', E.cpu().numpy().astype(np.float16))
            enc.save_pretrained(D + f'model_{a.tag}'); tok.save_pretrained(D + f'model_{a.tag}'); torch.save(ctow.state_dict(), D + f'model_{a.tag}/content_tower.pt')
            print('saved best', best, flush=True)
        del E; torch.cuda.empty_cache()
print('done best', best, 'time', time.time() - t0, 'peak mem GB', torch.cuda.max_memory_allocated() / 1e9)
