"""Produce deliverables from a checkpoint: top-M candidates for holdout + test, embeddings, metrics."""
import argparse, json, shutil, pyarrow.parquet as pq
from nnlib import *
torch.set_num_threads(4)
ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', required=True); ap.add_argument('--out', default='~/dz/nn/out'); ap.add_argument('--M', type=int, default=500)
ap.add_argument('--nh', type=int, default=110000); ap.add_argument('--no_emb', type=int, default=0)
a = ap.parse_args()
OUT = os.path.expanduser(a.out); os.makedirs(OUT, exist_ok=True)
ck = torch.load(os.path.expanduser(a.ckpt), map_location=dev); ca = ck['args']
D = prep(idmin=ca['idmin'], train=False); N = D['N']; h = D['h']
model = Model(D, ca['d'], ca['layers'], ca['heads'], ca['dropout']).to(dev)
print(model.load_state_dict(ck['model']), 'step', ck['step'], flush=True)
model.eval(); t0 = time.time()
E, bias = all_items(model, N); d = model.d
print('items', time.time() - t0, flush=True)
# ---- holdout
seeds, tt, hid, scen = holdout_queries(D, range(a.nh))
Qh = encode_queries(model, seeds, tt)
ix, sc = retrieve(Qh, E, bias, seeds, a.M, bs=256)
print('holdout retrieval', time.time() - t0, flush=True)
nv = min(10000, a.nh)
score, out, nd, rc = evaluate(ix[:nv, :50], hid[:nv], scen[:nv], name='[val10k top50]')
met = {'val_overall_score': float(score), 'val_overall_ndcg': float(out['overall'][0]), 'val_overall_recall50': float(out['overall'][1]),
       'val_per_scenario(ndcg,recall,score)': {k: list(map(float, v)) for k, v in out.items()}, 'ckpt': a.ckpt, 'step': ck['step'], 'train_args': ca, 'M': a.M}
for m_ in (50, 100, 200, a.M):
    r = np.array([np.isin(hid[i], ix[i, :m_]).mean() for i in range(nv)])
    per = {SC[s]: float(r[scen[:nv] == s].mean()) for s in range(6)}
    per['overall_test_weighted'] = float(sum(W[s] * per[SC[s]] for s in range(6)))
    met[f'cand_recall@{m_}'] = per
    print(f'cand recall@{m_}', per, flush=True)
cnt = D['cnt']
for m_ in (50, a.M):
    for thr, nm in ((1, 'zero'), (ca['idmin'], f'<{ca["idmin"]}')):
        num = den = 0
        for i in range(nv):
            c = hid[i][cnt[hid[i]] < thr]; den += len(c); num += int(np.isin(c, ix[i, :m_]).sum())
        met[f'cold_recall@{m_}_hidden_tracks_with_{nm}_train_occurrences(micro)'] = num / max(den, 1)
        print(f'cold recall@{m_} train-cnt {nm}: {num}/{den} = {num/max(den,1):.4f}', flush=True)
# sanity: seeds excluded, sorted scores
for i in range(0, nv, 97):
    assert not np.isin(ix[i], seeds[i]).any(); assert (np.diff(sc[i]) <= 1e-4).all()
np.save(OUT + '/holdout_ix.npy', ix.astype(np.int32)); np.save(OUT + '/holdout_sc.npy', sc.astype(np.float32))
np.save(OUT + '/q_holdout.npy', Qh.cpu().numpy().astype(np.float32))
# ---- test
tp = np.load(O + 'test_indptr.npy'); ti = np.load(O + 'test_indices.npy')
tseeds = lists(tp, ti); ttl = pq.read_table(O + 'test_meta.parquet', columns=['title'])['title'].to_pylist()
assert len(tseeds) == len(ttl) == 7000
Qt = encode_queries(model, tseeds, ttl)
tix, tsc = retrieve(Qt, E, bias, tseeds, a.M, bs=256)
np.save(OUT + '/test_ix.npy', tix.astype(np.int32)); np.save(OUT + '/test_sc.npy', tsc.astype(np.float32)); np.save(OUT + '/q_test.npy', Qt.cpu().numpy().astype(np.float32))
print('test retrieval', time.time() - t0, 'test scenario counts', np.unique([len(x) * 2 + (t is None) for x, t in zip(tseeds, ttl)], return_counts=True), flush=True)
if not a.no_emb:
    ie = E[:, :d].cpu().numpy(); np.save(OUT + '/item_emb.npy', ie); np.save(OUT + '/item_bias.npy', bias.cpu().numpy().astype(np.float32))
    # consistency check of the published scoring rule: score = q @ item_emb.T + bias
    q = Qt[:3].cpu().numpy(); chk = np.einsum('qd,qkd->qk', q, ie[tix[:3, :20]].astype(np.float32)) + bias.cpu().numpy()[tix[:3, :20]]
    print('score consistency max abs diff', float(np.abs(chk - tsc[:3, :20]).max()), flush=True)
    del ie
shutil.copy(os.path.expanduser(a.ckpt), OUT + '/model.pt')
for f in ('nnlib.py', 'train.py', 'infer.py'): shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), f), OUT + '/' + f)
json.dump(met, open(OUT + '/metrics.json', 'w'), indent=1)
print('done', time.time() - t0, flush=True)
