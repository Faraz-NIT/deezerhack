"""Optional extra candidates for the long tail: top-M of a published model restricted to RARE tracks
(< --thr occurrences in the 890k training playlists), so the stacker can reach tracks the popularity prior keeps out of the top-500.
Reads <dir>/item_emb.npy, item_bias.npy, q_holdout.npy, q_test.npy ; writes <dir>/tail_{holdout,test}_{ix,sc}.npy + tail_metrics.json."""
import argparse, json
from nnlib import *
torch.set_num_threads(4)
ap = argparse.ArgumentParser(); ap.add_argument('--dir', default='~/dz/nn/out_mm'); ap.add_argument('--M', type=int, default=300); ap.add_argument('--thr', type=int, default=10)
a = ap.parse_args(); DIR = os.path.expanduser(a.dir)
d = load(); h = d['h']; N = d['N']; ptr = d['ptr']; idx = d['idx']; P = len(ptr) - 1
keep = np.ones(P, bool); keep[h['pl']] = False; ln = np.diff(ptr); cnt = np.bincount(idx[keep[np.repeat(np.arange(P), ln)]], minlength=N)
rare = torch.as_tensor(cnt < a.thr, device=dev)
ie = np.load(DIR + '/item_emb.npy', mmap_mode='r'); dd = ie.shape[1]
E = torch.empty(N, dd + 1, dtype=torch.float16, device=dev)
for j in range(0, N, 1 << 20): E[j:j + (1 << 20), :dd] = torch.as_tensor(np.asarray(ie[j:j + (1 << 20)]), device=dev)
bias = torch.as_tensor(np.load(DIR + '/item_bias.npy'), device=dev)
bias = torch.where(rare, bias, torch.full_like(bias, -30000.0)); E[:, dd] = bias.half()          # head tracks can never enter the list
nh = len(h['pl']); seeds = lists(h['seed_ptr'], h['seed_idx'], range(nh)); hid = lists(h['hid_ptr'], h['hid_idx'], range(10000)); scen = h['scenario']
Qh = torch.as_tensor(np.load(DIR + '/q_holdout.npy'), device=dev); ix, sc = retrieve(Qh, E, bias, seeds, a.M, bs=256)
np.save(DIR + '/tail_holdout_ix.npy', ix); np.save(DIR + '/tail_holdout_sc.npy', sc)
main = np.load(DIR + '/holdout_ix.npy', mmap_mode='r'); met = {'thr': a.thr, 'M': a.M, 'n_rare_tracks': int(rare.sum())}
for nm, lo, hi in (('0', 0, 0), ('1-9', 1, a.thr - 1)):
    num = {k: 0 for k in ('main500', 'tail100', f'tail{a.M}', f'main500+tail{a.M}')}; den = 0
    for i in range(10000):
        c = hid[i][(cnt[hid[i]] >= lo) & (cnt[hid[i]] <= hi)]; den += len(c)
        m5 = np.isin(c, main[i]); t1 = np.isin(c, ix[i, :100]); t3 = np.isin(c, ix[i])
        num['main500'] += int(m5.sum()); num['tail100'] += int(t1.sum()); num[f'tail{a.M}'] += int(t3.sum()); num[f'main500+tail{a.M}'] += int((m5 | t3).sum())
    met[f'recall_hidden_cnt_{nm}'] = {k: v / max(den, 1) for k, v in num.items()}
    print('rare-track recall, train count', nm, {k: round(v / max(den, 1), 4) for k, v in num.items()}, 'n', den, flush=True)
tp = np.load(O + 'test_indptr.npy'); ti = np.load(O + 'test_indices.npy'); tseeds = lists(tp, ti)
Qt = torch.as_tensor(np.load(DIR + '/q_test.npy'), device=dev); tix, tsc = retrieve(Qt, E, bias, tseeds, a.M, bs=256)
np.save(DIR + '/tail_test_ix.npy', tix); np.save(DIR + '/tail_test_sc.npy', tsc)
json.dump(met, open(DIR + '/tail_metrics.json', 'w'), indent=1); print('done', flush=True)
