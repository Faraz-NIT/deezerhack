"""Embed ALL 1,000,000 training playlists with the playlist tower (same space as q_holdout.npy / q_test.npy).
p_train_full.npy   : title + all tracks; the tower takes at most 25 tracks in the 'random subset' mode it was trained on, so playlists
                     longer than 25 tracks are represented by 25 EVENLY SPACED tracks (floor(j*len/25), playlist order, is_rand flag = 1);
                     playlists with <= 25 tracks use all their tracks in order (prefix mode).
p_train_pref10.npy : title + first min(10, len) tracks (prefix mode) = the dominant test scenario.
Several checkpoints -> vectors are concatenated in the given order (same layout as item_emb.npy / q_*.npy of an ensemble deliverable).
Rows of holdout playlists are filled too (they use tracks that are hidden in the holdout queries -> must be masked by the consumer)."""
import argparse
from nnlib import *
torch.set_num_threads(4)
ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', nargs='+', required=True); ap.add_argument('--out', default='~/dz/nn/out'); ap.add_argument('--bs', type=int, default=4096)
a = ap.parse_args(); OUT = os.path.expanduser(a.out); os.makedirs(OUT, exist_ok=True)
cas = [load_ckpt(c)['args'] for c in a.ckpt]
dtot = sum(c['d'] for c in cas); P = 1000000
full = np.zeros((P, dtot), np.float16); pref = np.zeros((P, dtot), np.float16); off = 0; t0 = time.time()
for path, c in zip(a.ckpt, cas):
    D, model = build(c); d = D['d']; assert D['P'] == P
    print(model.load_state_dict(load_ckpt(path)['model']), flush=True); model.eval()
    ptr = torch.as_tensor(d['ptr'], device=dev); idx = torch.as_tensor(d['idx'], device=dev); nnz = len(d['idx'])
    TM, has = title_matrix(d['titles']); assert has.all()
    ar10 = torch.arange(10, device=dev).unsqueeze(0); ar25 = torch.arange(25, device=dev).unsqueeze(0)
    with torch.no_grad():
        for i in range(0, P, a.bs):
            p = torch.arange(i, min(P, i + a.bs), device=dev); st = ptr[p]; L = ptr[p + 1] - st; B = len(p)
            tf = torch.as_tensor(TM[i:i + B], device=dev); ht = torch.ones(B, dtype=torch.bool, device=dev)
            m10 = ar10 < L.unsqueeze(1); s10 = idx[(st.unsqueeze(1) + ar10).clamp(max=nnz - 1)].long().masked_fill(~m10, 0)
            lng = L > 25; m25 = ar25 < L.clamp(max=25).unsqueeze(1)
            pos = torch.where(lng.unsqueeze(1), (ar25 * L.unsqueeze(1)) // 25, ar25.expand(B, -1))
            s25 = idx[(st.unsqueeze(1) + pos).clamp(max=nnz - 1)].long().masked_fill(~m25, 0)
            with AC():
                q10 = model.encode(s10, m10, tf, ht, torch.zeros(B, dtype=torch.bool, device=dev))
                q25 = model.encode(s25, m25, tf, ht, lng)
            pref[i:i + B, off:off + c['d']] = q10.float().cpu().numpy(); full[i:i + B, off:off + c['d']] = q25.float().cpu().numpy()
    off += c['d']; del model, ptr, idx, D; torch.cuda.empty_cache()
    print('embedded with', path, time.time() - t0, flush=True)
assert np.isfinite(full).all() and np.isfinite(pref).all()
for nm, x in (('p_train_full', full), ('p_train_pref10', pref)):
    np.save(OUT + f'/.tmp_{nm}.npy', x); os.replace(OUT + f'/.tmp_{nm}.npy', OUT + f'/{nm}.npy')
print('saved', full.shape, full.dtype, 'norm full mean', float(np.linalg.norm(full[:20000].astype(np.float32), axis=1).mean()),
      'norm pref10 mean', float(np.linalg.norm(pref[:20000].astype(np.float32), axis=1).mean()), time.time() - t0, flush=True)
