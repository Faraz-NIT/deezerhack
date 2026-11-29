import sys; sys.argv=['x','--name','bench','--bench','1','--aug','1','--T','64','--kp','40000']
src=open('train.py').read().split("if a.init and not a.bench")[0]
exec(src)
torch.manual_seed(1)
for trial in range(3):
    seeds, smask, tfeat, has_title, is_rand, targets, allt, valid = make_batch()
    Bn=seeds.shape[0]; bad=0; win=0
    seeds_c=seeds.cpu().numpy(); sm=smask.cpu().numpy(); tg=targets.cpu().numpy(); al=allt.cpu().numpy(); va=valid.cpu().numpy()
    for b in range(Bn):
        full=al[b][va[b]]; s=seeds_c[b][sm[b]]; pos=np.array([np.where(full==x)[0][0] for x in s],dtype=int)
        assert np.isin(s,full).all() and np.isin(tg[b],full).all() and not np.isin(tg[b],s).any(), 'target/seed mismatch'
        assert (np.diff(pos)>0).all(), 'seed order'
        if len(pos)>1 and not is_rand[b] and (np.diff(pos)!=1).any(): bad+=1
        if len(pos) and pos[0]>0 and not is_rand[b]: win+=1
    print('ok batch', trial, 'non-contiguous non-random rows', bad, 'window rows', win, 'rand rows', int(is_rand.sum()), 'title', int(has_title.sum()), 'mean k', sm.sum(1).mean(), 'uniq targets frac', np.mean([len(np.unique(x))/len(x) for x in tg]))
