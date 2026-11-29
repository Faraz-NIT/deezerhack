"""Produce deliverables from a checkpoint: top-M candidates for holdout + test, embeddings, metrics."""
import argparse, json, shutil, pyarrow.parquet as pq
from nnlib import *
torch.set_num_threads(4)
ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', nargs='+', required=True); ap.add_argument('--out', default='~/dz/nn/out'); ap.add_argument('--M', type=int, default=500)
ap.add_argument('--nh', type=int, default=110000); ap.add_argument('--bs', type=int, default=256); ap.add_argument('--no_emb', type=int, default=0)
a = ap.parse_args()
OUT = os.path.expanduser(a.out); os.makedirs(OUT, exist_ok=True)
tp = np.load(O + 'test_indptr.npy'); ti = np.load(O + 'test_indices.npy')
tseeds = lists(tp, ti); ttl = pq.read_table(O + 'test_meta.parquet', columns=['title'])['title'].to_pylist()
assert len(tseeds) == len(ttl) == 7000
cas = [load_ckpt(c)['args'] for c in a.ckpt]; ca = cas[0]; cks = a.ckpt   # one checkpoint in RAM at a time
dtot = sum(c['d'] for c in cas); t0 = time.time(); E = None; off = 0; Qh = []; Qt = []; biases = []; single = []
for ckp, c in zip(cks, cas):
    ck = load_ckpt(ckp)
    D = prep(idmin=c['idmin'], entmin=c.get('entmin', 3), train=False); N = D['N']; h = D['h']
    if off == 0:
        seeds, tt, hid, scen = holdout_queries(D, range(a.nh))
        if len(cks) > 1: E = torch.empty(N, dtot + 1, dtype=torch.float16, device=dev)
    model = Model(D, c['d'], c['layers'], c['heads'], c['dropout']).to(dev)
    print(model.load_state_dict(ck['model']), 'step', ck['step'], flush=True); model.eval()
    Ei, bi = all_items(model, N); biases.append(bi)
    if len(cks) == 1: E = Ei
    else: E[:, off:off + c['d']] = Ei[:, :c['d']]
    off += c['d']
    Qh.append(encode_queries(model, seeds, tt)); Qt.append(encode_queries(model, tseeds, ttl))
    if len(cks) > 1:   # validation score of each member alone
        nq = min(10000, a.nh); ix1, _ = retrieve(Qh[-1][:nq], Ei, bi, seeds[:nq], 50, bs=a.bs)
        single.append(float(evaluate(ix1, hid[:nq], scen[:nq], name=f'[val10k single {c["name"]}]')[0]))
    del model, Ei, ck; torch.cuda.empty_cache()
bias = sum(biases); E[:, dtot] = bias.half(); Qh = torch.cat(Qh, 1); Qt = torch.cat(Qt, 1); d = dtot
print('items+queries', time.time() - t0, 'd', d, flush=True)
# ---- holdout
ix, sc = retrieve(Qh, E, bias, seeds, a.M, bs=a.bs)
print('holdout retrieval', time.time() - t0, flush=True)
nv = min(10000, a.nh)
score, out, nd, rc = evaluate(ix[:nv, :50], hid[:nv], scen[:nv], name='[val10k top50]')
met = {'val_overall_score': float(score), 'val_overall_ndcg': float(out['overall'][0]), 'val_overall_recall50': float(out['overall'][1]),
       'val_per_scenario(ndcg,recall,score)': {k: list(map(float, v)) for k, v in out.items()}, 'ckpt': a.ckpt, 'train_args': cas, 'M': a.M, 'val_single_models': single, 'd': d}
for m_ in (50, 100, 200, a.M):
    r = np.array([np.isin(hid[i], ix[i, :m_]).mean() for i in range(nv)])
    per = {SC[s]: float(r[scen[:nv] == s].mean()) for s in range(6)}
    per['overall_test_weighted'] = float(sum(W[s] * per[SC[s]] for s in range(6)))
    met[f'cand_recall@{m_}'] = per
    print(f'cand recall@{m_}', per, flush=True)
# ---- recall / hit share on hidden tracks split by training frequency (occurrences in the 890k training playlists)
cnt = D['cnt']; BK = [('0', 0, 0), ('1-9', 1, 9), ('10-99', 10, 99), ('100+', 100, 1 << 60)]
hv = np.concatenate(hid[:nv]); qv = np.repeat(np.arange(nv), [len(x) for x in hid[:nv]]); cv = cnt[hv]; tail = {}
for m_ in (50, a.M):
    hit = np.zeros(len(hv), bool); p0 = 0
    for i in range(nv):
        n_ = len(hid[i]); hit[p0:p0 + n_] = np.isin(hid[i], ix[i, :m_]); p0 += n_
    for nm, lo, hi in BK:
        mk = (cv >= lo) & (cv <= hi)
        tail.setdefault(nm, {'share_of_hidden': float(mk.mean())})[f'recall@{m_}'] = float(hit[mk].mean()); tail[nm][f'hit_share@{m_}'] = float(hit[mk].sum() / max(hit.sum(), 1))
for nm, v in tail.items(): print('tail', nm, {k: round(x, 4) for k, x in v.items()}, flush=True)
met['by_train_frequency(micro over hidden tracks)'] = tail
# sanity: seeds excluded, sorted scores
for i in range(0, nv, 97):
    assert not np.isin(ix[i], seeds[i]).any(); assert (np.diff(sc[i]) <= 1e-4).all()
np.save(OUT + '/holdout_ix.npy', ix.astype(np.int32)); np.save(OUT + '/holdout_sc.npy', sc.astype(np.float32))
np.save(OUT + '/q_holdout.npy', Qh.cpu().numpy().astype(np.float32))
# ---- test
tix, tsc = retrieve(Qt, E, bias, tseeds, a.M, bs=a.bs)
np.save(OUT + '/test_ix.npy', tix.astype(np.int32)); np.save(OUT + '/test_sc.npy', tsc.astype(np.float32)); np.save(OUT + '/q_test.npy', Qt.cpu().numpy().astype(np.float32))
print('test retrieval', time.time() - t0, 'test scenario counts', np.unique([len(x) * 2 + (t is None) for x, t in zip(tseeds, ttl)], return_counts=True), flush=True)
if not a.no_emb:
    ie = np.lib.format.open_memmap(OUT + '/item_emb.npy', mode='w+', dtype=np.float16, shape=(N, d))   # chunked write: low RAM
    for j in range(0, N, 1 << 20): ie[j:j + (1 << 20)] = E[j:j + (1 << 20), :d].cpu().numpy()
    ie.flush(); np.save(OUT + '/item_bias.npy', bias.cpu().numpy().astype(np.float32))
    # consistency check of the published scoring rule: score = q @ item_emb.T + bias
    q = Qt[:3].cpu().numpy(); chk = np.einsum('qd,qkd->qk', q, ie[tix[:3, :20]].astype(np.float32)) + bias.cpu().numpy()[tix[:3, :20]]
    print('score consistency max abs diff', float(np.abs(chk - tsc[:3, :20]).max()), flush=True)
    del ie
for j, c in enumerate(a.ckpt):
    dst = OUT + ('/model.pt' if len(a.ckpt) == 1 else f'/model_{j}.pt')
    if os.path.exists(dst): os.remove(dst)
    try: os.link(os.path.expanduser(c), dst)            # hard link: no extra disk
    except OSError: shutil.copy(os.path.expanduser(c), dst)
    if len(a.ckpt) > 1 and not a.no_emb: np.save(OUT + f'/item_bias_{j}.npy', biases[j].cpu().numpy().astype(np.float32))
for f in ('nnlib.py', 'train.py', 'infer.py'): shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), f), OUT + '/' + f)
json.dump(met, open(OUT + '/metrics.json', 'w'), indent=1)
print('done', time.time() - t0, flush=True)
