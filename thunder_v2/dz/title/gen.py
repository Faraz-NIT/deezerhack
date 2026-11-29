"""Tune the title-only recommender on validation (holdout 0..9999, scenarios 0/1 scored title-only) and write deliverables.
usage: python3 gen.py <fine-tuned E .npy> <out dir> [zero-shot E .npy] [--nogen]"""
from tcommon import *
ft_path, outd = sys.argv[1], sys.argv[2]; zs_path = sys.argv[3] if len(sys.argv) > 3 and not sys.argv[3].startswith('--') else None
nogen = '--nogen' in sys.argv; os.makedirs(outd, exist_ok=True)
opt = lambda k, dflt=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else dflt
CFG = json.loads(opt('--cfg')) if opt('--cfg') else None; ENS = float(opt('--ens', 0)); CL = float(opt('--c', 0.0)); Rec.MAXE = 15_000_000
t0 = time.time(); d = get_data(); h = d['h']; rec = Rec(d, build_Mt(d, CL), tag=f'c{CL}'); val = Val(d); t1 = time.time(); val.ev(rec, None, K=0, lam=1.0, beta=0.0, name='exact b=0'); print('eval time', time.time() - t1); print('data', time.time() - t0, flush=True)
ld = lambda f: torch.nn.functional.normalize(torch.tensor(np.load(f).astype(np.float32), device=dev), dim=1)


def tune(E, start, grid, rounds=2, name=''):
    best = dict(start); bs = val.ev(rec, E, verbose=False, **best)['mean']; n = 1
    for r in range(rounds):
        ch = False
        for k, vs in grid.items():
            for v in vs:
                if v == best[k]: continue
                c = dict(best); c[k] = v; s = val.ev(rec, E, verbose=False, **c)['mean']; n += 1
                if s > bs + 1e-5: bs = s; best = c; ch = True
            print(f'  [{name}] round {r} after {k}: {bs:.4f} {best}', flush=True)
        if not ch: break
    print(f'[{name}] best {bs:.4f} {best} ({n} evals, {time.time() - t0:.0f}s)', flush=True)
    return best


def final(E, cfg, name):
    r = val.ev(rec, E, topn=500, name='FINAL ' + name, **cfg); nd, rc, _ = val.last
    nq = d['ntrain'][val.qtid]; s0 = val.scen == 0; bk = {}
    for lo, hi in [(0, 0), (1, 5), (6, 50), (51, 500), (501, 10 ** 9)]:
        m = s0 & (nq >= lo) & (nq <= hi); n_, r_ = nd[m].mean(), rc[m].mean(); bk[f'n_train_title_{lo}-{hi}'] = dict(n=int(m.sum()), ndcg=float(n_), recall=float(r_), hm=float(2 * n_ * r_ / (n_ + r_ + 1e-12)))
    t = r['title_only']
    return dict(config=cfg, title_only=dict(ndcg50=t[0], recall50=t[1], hm=t[2], recall500=r['recall@500']['title_only']),
                title_first_1_scored_title_only=dict(ndcg50=r['title_first_1'][0], recall50=r['title_first_1'][1], hm=r['title_first_1'][2], recall500=r['recall@500']['title_first_1']),
                mean_hm_s0_s1=r['mean'], title_only_by_title_frequency=bk)


M = {}
st = dict(K=200, p=20, lam=0.0, beta=0.5, b=0.0, shrink=3.0, kap=0.0)
if '--full' in sys.argv:  # full coordinate search for the baselines (slow); results of the full run are hard-coded below
    ex = tune(None, dict(K=0, lam=1.0, beta=0.0, b=0.0), dict(b=[-0.2, -0.1, -0.05, 0.05]), name='exact')
    zc = tune(ld(zs_path), st, dict(p=[3, 5, 10, 20, 40], K=[20, 50, 100, 200, 500], beta=[0.0, 0.3, 0.5, 0.7], b=[-0.1, 0.0, 0.1], shrink=[0.0, 3.0, 10.0]), name='zero-shot fuzzy')
else:
    ex = dict(K=0, lam=1.0, beta=0.0, b=-0.1); zc = dict(K=500, p=40, lam=0.0, beta=0.5, b=0.0, shrink=3.0, kap=0.0)
M['exact_match_baseline'] = final(None, ex, 'exact')
if zs_path:
    Ez = ld(zs_path); M['zero_shot_encoder_fuzzy_only'] = final(Ez, zc, 'zs fuzzy'); M['zero_shot_encoder_blend_exact'] = final(Ez, dict(zc, lam=0.3), 'zs blend lam=0.3'); del Ez
E = ld(ft_path); Eft = E
if ENS > 0: E = torch.nn.functional.normalize(torch.cat([ENS ** 0.5 * E, (1 - ENS) ** 0.5 * ld(zs_path)], 1), dim=1)  # cos = ENS*cos_ft + (1-ENS)*cos_zeroshot
if CFG: M['finetuned_encoder_fuzzy_only'] = final(Eft, dict(CFG, lam=0.0, kap=0.0), 'ft fuzzy'); best = CFG; M['best_blend_finetuned_plus_exact'] = final(E, best, 'deliverable')
else: c = tune(E, st, dict(p=[10, 30, 40, 60], K=[50, 100, 500], beta=[0.3, 0.7], shrink=[0.0, 10.0], b=[-0.1, 0.1]), rounds=2, name='ft fuzzy'); M['finetuned_encoder_fuzzy_only'] = final(E, c, 'ft fuzzy')
if not CFG: best = tune(E, c, dict(lam=[0.5, 2.0], kap=[30.0, 300.0]), rounds=1, name='ft blend'); M['best_blend_finetuned_plus_exact'] = final(E, best, 'ft blend')
M['deliverable_sim'] = f'cos = {ENS}*cos_finetuned + {1 - ENS}*cos_zeroshot_e5_base' if ENS > 0 else 'cos of fine-tuned embeddings'; M['len_norm_c'] = CL
M['deliverable_config'] = best; M['note'] = 'validation = holdout queries 0..9999; title_only = scenario 0 (1045 queries); hyper-parameters tuned on mean HM of scenarios 0 and 1 (both scored with the title only)'
json.dump(M, open(outd + '/metrics.json', 'w'), indent=1)
if nogen: sys.exit()
np.save(outd + '/title_emb.npy', Eft.cpu().numpy().astype(np.float16))
if ENS > 0: np.save(outd + '/title_emb_ens.npy', E.cpu().numpy().astype(np.float16))
for nm, tid, sp_, si in [('holdout', d['h_tid'], h['seed_ptr'], h['seed_idx']), ('test', d['t_tid'], np.load(O + 'test_indptr.npy'), np.load(O + 'test_indices.npy'))]:
    sel = np.where(tid >= 0)[0]; seeds = lists(sp_, si, sel); t1 = time.time()
    ix, sc = rec.run(E, tid[sel], seeds, topn=500, **best)
    IX = np.full((len(tid), 500), -1, np.int32); S = np.zeros((len(tid), 500), np.float32); IX[sel] = ix; S[sel] = sc
    np.save(outd + f'/{nm}_ix.npy', IX); np.save(outd + f'/{nm}_sc.npy', S); print(nm, IX.shape, 'rows scored', len(sel), time.time() - t1, flush=True)
    if nm == 'holdout':  # sanity: re-score validation from the saved file
        v = np.arange(10000); hid = lists(h['hid_ptr'], h['hid_idx'], v); m = tid[:10000] >= 0
        evaluate(IX[:10000, :50][m], [hid[i] for i in np.where(m)[0]], h['scenario'][:10000][m], name='saved-file check (title-only, all titled scenarios)')
        assert all(not np.isin(IX[i], h['seed_idx'][h['seed_ptr'][i]:h['seed_ptr'][i + 1]]).any() for i in sel[:3000])
print('done', time.time() - t0, 'peak mem GB', torch.cuda.max_memory_allocated() / 1e9)
