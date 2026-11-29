import sys; sys.argv=['x','--name','bench','--bench','1']
src=open('train.py').read().split("model.train(); t0 = time.time()")[0]
exec(src)
model.train()
def sync(): torch.cuda.synchronize(); return time.time()
dense=model.dense_params()
T_={}
def add(k,t): T_[k]=T_.get(k,0)+t
for it in range(25):
    t=sync(); batch=make_batch(); t1=sync(); add('batch',t1-t)
    seeds, smask, tfeat, has_title, is_rand, targets, allt, valid = batch
    neg_u = torch.randint(N, (a.ku,), device=dev)
    neg_p = torch.searchsorted(D['cdf'], torch.rand(a.kp, device=dev, dtype=torch.float64) * D['cdf'][-1]).clamp(max=N - 1)
    uniq, inv = torch.unique(torch.cat([targets.reshape(-1), neg_u, neg_p]), return_inverse=True)
    U = len(uniq); t2=sync(); add('neg+unique',t2-t1)
    with AC():
        q = model.encode(seeds, smask, tfeat, has_title, is_rand, a.id_drop); t3=sync(); add('encode',t3-t2)
        v, b = model.item_vec(uniq, a.id_drop); t4=sync(); add('itemvec',t4-t3)
    lq = logQ[uniq]
    neg = torch.addmm((b.float() - lq).unsqueeze(0), q.float(), v.float().T)
    tix = inv[:B * T].view(B, T)
    pos = torch.einsum('bd,btd->bt', q.float(), F.embedding(tix, v.float())) + F.embedding(tix, b.float().unsqueeze(1)).squeeze(-1)
    lk = D['lookup']; lk[uniq] = torch.arange(U, device=dev)
    own = lk[allt].masked_fill(~valid, -1)
    rr, cc = torch.nonzero(own >= 0, as_tuple=True)
    neg[rr, own[rr, cc]] = float('-inf')
    lk[uniq] = -1
    lse = torch.logsumexp(neg, 1)
    loss=(torch.logaddexp(pos, lse.unsqueeze(1)) - pos).mean(); t5=sync(); add('loss',t5-t4)
    loss.backward(); t6=sync(); add('backward',t6-t5)
    torch.nn.utils.clip_grad_norm_(dense, 1.0); opt.step(); t7=sync(); add('adamw',t7-t6)
    opt.zero_grad(set_to_none=True)
    for tb in tables: tb.step(a.elr*0.1, it+1)
    t8=sync(); add('sparse',t8-t7)
    if it==4: T_={}
print({k:round(v/20*1000,1) for k,v in T_.items()})
