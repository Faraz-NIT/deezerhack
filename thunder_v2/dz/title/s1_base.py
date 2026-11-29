"""Step 1: caches, exact-match baseline, zero-shot encoders."""
from tcommon import *
from transformers import AutoTokenizer, AutoModel
t0 = time.time(); d = get_data(); print('data', time.time() - t0, 'T', d['T'], flush=True)
Mt = build_Mt(d, 0.0); print('Mt', Mt.shape, Mt.nnz, time.time() - t0, flush=True)
rec = Rec(d, Mt); val = Val(d); print('val n', len(val.sel), np.bincount(val.scen), time.time() - t0, flush=True)
res = {}
t1 = time.time(); r = val.ev(rec, None, K=0, lam=1.0, beta=0.0, b=0.0, topn=500, name='exact b=0 top500'); print('time/1984q', time.time() - t1)
for b in [0.0, 0.1, 0.2, 0.3, 0.4]:
    res[f'exact_b{b}'] = val.ev(rec, None, K=0, lam=1.0, beta=0.0, b=b, name=f'exact b={b}')
MODELS = {'e5s': ('intfloat/multilingual-e5-small', 'query: '), 'e5b': ('intfloat/multilingual-e5-base', 'query: '),
          'mpnet': ('sentence-transformers/paraphrase-multilingual-mpnet-base-v2', '')}
for k in sys.argv[1:]:
    name, prefix = MODELS[k]
    tok = AutoTokenizer.from_pretrained(name); model = AutoModel.from_pretrained(name).to(dev)
    ids, am = tokenize(tok, d['allt'], prefix); print(k, 'tok len q', np.quantile(am.sum(1).numpy(), [.5, .9, .99, 1]), flush=True)
    t1 = time.time(); E = embed_all(model, ids, am); print('embed time', time.time() - t1, flush=True)
    np.save(C + f'zs_{k}.npy', E.cpu().numpy().astype(np.float16))
    for cfg in [dict(K=50, p=10, lam=0, beta=0.5, b=0.2), dict(K=50, p=10, lam=1, beta=0.5, b=0.2), dict(K=50, p=20, lam=1, beta=0.5, b=0.2),
                dict(K=50, p=40, lam=1, beta=0.5, b=0.2), dict(K=50, p=20, lam=1, beta=0.0, b=0.2), dict(K=50, p=20, lam=1, beta=1.0, b=0.2),
                dict(K=200, p=20, lam=1, beta=0.5, b=0.2), dict(K=10, p=20, lam=1, beta=0.5, b=0.2), dict(K=50, p=20, lam=3, beta=0.5, b=0.2),
                dict(K=50, p=20, lam=1, beta=0.7, b=0.2), dict(K=50, p=80, lam=1, beta=0.7, b=0.2)]:
        res[f'{k}_{cfg}'] = val.ev(rec, E, name=f'{k} {cfg}', **cfg)
    del model; torch.cuda.empty_cache()
json.dump(res, open(C + 's1_res.json', 'w'), indent=1)
print('peak mem GB', torch.cuda.max_memory_allocated() / 1e9)
