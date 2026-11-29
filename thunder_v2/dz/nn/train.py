"""Train the two-tower RTA model. Time-boxed (cosine schedule over wall-clock budget)."""
import argparse, json
from nnlib import *
torch.set_num_threads(4)
ap = argparse.ArgumentParser()
ap.add_argument('--name', default='run1'); ap.add_argument('--d', type=int, default=256); ap.add_argument('--layers', type=int, default=4)
ap.add_argument('--heads', type=int, default=8); ap.add_argument('--bs', type=int, default=1024); ap.add_argument('--T', type=int, default=32)
ap.add_argument('--ku', type=int, default=65536); ap.add_argument('--kp', type=int, default=65536)
ap.add_argument('--minutes', type=float, default=30); ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--elr', type=float, default=2e-3)
ap.add_argument('--warm', type=int, default=500); ap.add_argument('--id_drop', type=float, default=0.1); ap.add_argument('--dropout', type=float, default=0.1)
ap.add_argument('--eval_min', type=float, default=6); ap.add_argument('--bench', type=int, default=0); ap.add_argument('--idmin', type=int, default=3)
ap.add_argument('--qcorr', type=float, default=1.0); ap.add_argument('--init', default=''); ap.add_argument('--aug', type=int, default=0)
ap.add_argument('--entmin', type=int, default=3); ap.add_argument('--noeval', type=int, default=0); ap.add_argument('--threads', type=int, default=4); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--mm', type=int, default=0); ap.add_argument('--eval_bs', type=int, default=256); ap.add_argument('--lr_new', type=float, default=0.0)
ap.add_argument('--id_rare', type=float, default=0.5); ap.add_argument('--rare_thr', type=int, default=20); ap.add_argument('--col_drop', type=float, default=0.15)
ap.add_argument('--aud_drop', type=float, default=0.1); ap.add_argument('--txt_drop', type=float, default=0.1); ap.add_argument('--ent_drop', type=float, default=0.1)
a = ap.parse_args()
OUT = os.path.expanduser(f'~/dz/nn/{a.name}'); os.makedirs(OUT, exist_ok=True)
torch.manual_seed(a.seed)
torch.set_num_threads(a.threads)
D, model = build(vars(a), train=True); N = D['N']
model.md.update(id_rare=a.id_rare, rare_thr=a.rare_thr, col=a.col_drop, aud=a.aud_drop, txt=a.txt_drop, ent=a.ent_drop)
if a.init: print('init from', a.init, model.load_state_dict(load_ckpt(a.init)['model'], strict=False))
print('params dense', sum(p.numel() for p in model.dense_params()) / 1e6, 'M  sparse', sum(tb.w.numel() for tb in model.tables()) / 1e6, 'M', flush=True)
# warm start: freshly initialised branches (audio / text) can get their own, higher LR (--lr_new); pretrained weights use --lr
new_p = [p for n, p in model.named_parameters() if n.split('.')[0] in ('aud', 'txt', 'aud_missing')] if (a.init and a.lr_new > 0) else []
old_p = [p for p in model.parameters() if all(p is not q for q in new_p)]
opt = torch.optim.AdamW([{'params': old_p, 'base': a.lr}] + ([{'params': new_p, 'base': a.lr_new}] if new_p else []), lr=a.lr, weight_decay=0.02, betas=(0.9, 0.98))
print('param groups', [(len(g['params']), g['base']) for g in opt.param_groups], flush=True)
tables = model.tables()
B, T = a.bs, a.T
# pool inclusion probability for the logQ / Horvitz-Thompson correction of negatives
lam = a.ku / N + a.kp * D['p75'] + B * T * D['pcnt']
logQ = torch.as_tensor(a.qcorr * np.log(-np.expm1(-lam)), device=dev, dtype=torch.float32)
# training scenarios (k seeds, title visible, mode 0=true prefix / 1=random contiguous window / 2=random subset, prob); k=-1: random length
if a.aug:   # run2: prefix scenarios are mixed with random-window versions so the exact (first-k -> rest) mapping cannot be memorised
    SCEN = [(0, 1, 0, .09), (1, 1, 0, .05), (1, 1, 1, .04), (5, 0, 0, .05), (5, 0, 1, .04), (10, 0, 0, .05), (10, 0, 1, .04),
            (10, 1, 0, .18), (10, 1, 1, .14), (25, 1, 2, .12), (-1, 0, 0, .20)]
else:       # run1
    SCEN = [(0, 1, 0, .10), (1, 1, 0, .10), (5, 0, 0, .10), (10, 0, 0, .10), (10, 1, 0, .38), (25, 1, 2, .12), (-1, 0, 0, .10)]
scen_k = torch.tensor([s[0] for s in SCEN], device=dev); scen_t = torch.tensor([s[1] for s in SCEN], device=dev, dtype=torch.bool)
scen_m = torch.tensor([s[2] for s in SCEN], device=dev); scen_p = torch.tensor([s[3] for s in SCEN], device=dev)


def make_batch():
    p = D['train_pl'][torch.randint(len(D['train_pl']), (B,), device=dev)]
    st = D['ptr'][p]; L = D['ptr'][p + 1] - st
    sc = torch.multinomial(scen_p, B, replacement=True)
    isr = scen_k[sc] < 0
    k = torch.where(isr, torch.randint(1, S_MAX + 1, (B,), device=dev), scen_k[sc])
    k = torch.where(L <= k, L // 2, k)
    r1 = torch.rand(B, device=dev); r2 = torch.rand(B, device=dev)
    has_title = torch.where(isr, r1 < 0.5, scen_t[sc])
    if a.aug: rmode = torch.where(r2 < 0.4, 0, torch.where(r2 < 0.7, 1, 2))
    else: rmode = torch.where(r2 < 0.3, 2, 0)
    mode = torch.where(isr, rmode, scen_m[sc])
    is_rand = mode == 2
    Lmax = int(L.max()); ar = torch.arange(Lmax, device=dev).unsqueeze(0)
    valid = ar < L.unsqueeze(1)
    s0 = torch.where(mode == 1, torch.minimum((torch.rand(B, device=dev) * (L - k + 1)).long(), L - k), torch.zeros_like(L))
    key = torch.where(is_rand.unsqueeze(1), torch.rand(B, Lmax, device=dev), ((ar - s0.unsqueeze(1)) % L.unsqueeze(1)).float() / Lmax * 0.999)
    key = key.masked_fill(~valid, 2.0)
    perm = key.argsort(1)
    S = min(S_MAX, Lmax)
    smask = ar[:, :S] < k.unsqueeze(1)
    sp = perm[:, :S].masked_fill(~smask, Lmax).sort(1).values
    seeds = D['idx'][(st.unsqueeze(1) + sp).clamp(max=D['nnz'] - 1)].long().masked_fill(~smask, 0)
    H = L - k
    r = k.unsqueeze(1) + torch.minimum((torch.rand(B, T, device=dev) * H.unsqueeze(1)).long(), (H - 1).unsqueeze(1))
    targets = D['idx'][st.unsqueeze(1) + perm.gather(1, r)].long()
    allt = D['idx'][(st.unsqueeze(1) + ar).clamp(max=D['nnz'] - 1)].long()
    tfeat = D['title_ng'][D['pl_tid'][p]]
    return seeds, smask, tfeat, has_title, is_rand, targets, allt, valid


def step_loss():
    seeds, smask, tfeat, has_title, is_rand, targets, allt, valid = make_batch()
    neg_u = torch.randint(N, (a.ku,), device=dev)
    neg_p = torch.searchsorted(D['cdf'], torch.rand(a.kp, device=dev, dtype=torch.float64) * D['cdf'][-1]).clamp(max=N - 1)
    uniq, inv = torch.unique(torch.cat([targets.reshape(-1), neg_u, neg_p]), return_inverse=True)
    U = len(uniq)
    with AC():
        q = model.encode(seeds, smask, tfeat, has_title, is_rand, a.id_drop)
        v, b = model.item_vec(uniq, a.id_drop)
    lq = logQ[uniq]
    neg = torch.addmm((b.float() - lq).unsqueeze(0), q.float(), v.float().T)      # logits - logQ
    tix = inv[:B * T].view(B, T)
    pos = torch.einsum('bd,btd->bt', q.float(), F.embedding(tix, v.float())) + F.embedding(tix, b.float().unsqueeze(1)).squeeze(-1)                                             # uncorrected positive logits
    lk = D['lookup']; lk[uniq] = torch.arange(U, device=dev)
    own = lk[allt].masked_fill(~valid, -1)                      # mask the playlist's own tracks (seeds + all hidden)
    rr, cc = torch.nonzero(own >= 0, as_tuple=True)
    neg[rr, own[rr, cc]] = float('-inf')
    lk[uniq] = -1
    lse = torch.logsumexp(neg, 1)
    return (torch.logaddexp(pos, lse.unsqueeze(1)) - pos).mean(), U


def run_eval(nq, tag):
    """Never kills the training: a CUDA OOM (GPU shared with other jobs) is caught, cache freed, retried with smaller chunks."""
    model.eval(); t = time.time(); res = (None, None)
    seeds, tt, hid, scen = holdout_queries(D, range(nq))
    for attempt in range(3):
        E = bias = Q = None
        try:
            E, bias = all_items(model, N); Q = encode_queries(model, seeds, tt)
            ix, _ = retrieve(Q, E, bias, seeds, 50, bs=max(8, a.eval_bs >> (2 * attempt)))
            sc, out, _, _ = evaluate(ix, hid, scen, name=tag); res = (sc, out)
        except torch.OutOfMemoryError:
            print(f'  eval: CUDA OOM (attempt {attempt}) - skipped/retrying', flush=True)
        E = bias = Q = None; torch.cuda.empty_cache()
        if res[0] is not None: break
        time.sleep(10)
    model.train()
    print(f'  eval time {time.time()-t:.1f}s  gpu mem {torch.cuda.max_memory_allocated()/2**30:.1f}G', flush=True)
    return res


def save_ckpt(is_best, sc=None):
    torch.save({'model': model.state_dict(), 'args': vars(a), 'step': step, 'val3k': None if sc is None else float(sc)}, OUT + '/last.tmp'); os.replace(OUT + '/last.tmp', OUT + '/last.pt')
    if is_best:
        if os.path.exists(OUT + '/best.pt'): os.remove(OUT + '/best.pt')
        os.link(OUT + '/last.pt', OUT + '/best.pt')      # hard link: no extra disk until last.pt is replaced


step = 0
if a.init and not a.bench: run_eval(3000, '[val3k init]')
model.train(); t0 = time.time(); step = 0; ooms = 0; budget = a.minutes * 60; la = 0.0; ln_ = 0; last_eval = t0; tl = t0; best = -1; hist = []
dense = model.dense_params()
while True:
    el = time.time() - t0; frac = el / budget
    if frac >= 1 or (a.bench and step >= a.bench): break
    mult = min(1.0, (step + 1) / a.warm) * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * frac)))
    for g in opt.param_groups: g['lr'] = g['base'] * mult
    try:
        loss, U = step_loss()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dense, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        step += 1
        for tb in tables: tb.step(a.elr * mult, step)
    except torch.OutOfMemoryError:
        ooms += 1; loss = None; opt.zero_grad(set_to_none=True)
        for tb in tables: tb.calls = []
        torch.cuda.empty_cache(); D['lookup'].fill_(-1); time.sleep(5)
        print(f'  train step: CUDA OOM #{ooms} - step skipped', flush=True)
        if ooms > 200: break
        continue
    if step % 50 == 0: la += loss.item(); ln_ += 1
    if step % 500 == 0 or (a.bench and step % 20 == 0):
        now = time.time()
        print(f'step {step} el {el/60:.1f}m frac {frac:.2f} loss {la/max(ln_,1):.4f} U {U} lr {mult:.3f} it/s {(500 if not a.bench else 20)/(now-tl):.1f} mem {torch.cuda.max_memory_allocated()/2**30:.1f}G', flush=True)
        tl = now; la = 0.0; ln_ = 0
    if not a.bench and not a.noeval and time.time() - last_eval > a.eval_min * 60 and frac < 0.93:
        sc, out = run_eval(3000, f'[val3k step {step}]'); hist.append((step, el, sc))
        isb = sc is not None and sc > best
        if isb: best = sc
        save_ckpt(isb, sc)
        last_eval = time.time(); tl = last_eval
if a.bench:
    run_eval(1000, '[bench eval]'); sys.exit()
print('training done', step, 'steps', (time.time() - t0) / 60, 'min', flush=True)
if a.noeval: save_ckpt(False); sys.exit()
sc3, _ = run_eval(3000, f'[val3k final step {step}]'); hist.append((step, budget, sc3))
print('best val3k before final', best, 'final', sc3, flush=True)
save_ckpt(sc3 is not None and sc3 >= best, sc3)       # last.pt = final weights; best.pt = best val3k checkpoint
sc, out = run_eval(10000, f'[val10k final step {step}]')
json.dump({'step': step, 'train_min': (time.time() - t0) / 60, 'val10k': None if out is None else {k: list(map(float, v)) for k, v in out.items()}, 'hist': hist, 'args': vars(a)}, open(OUT + '/train_metrics.json', 'w'), indent=1)
