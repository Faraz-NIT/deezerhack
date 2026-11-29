import numpy as np, torch, xgboost as xgb, os, json, time
print(torch.__version__, torch.version.cuda)
try:
    import cupy; print('cupy', cupy.__version__)
except Exception as e: print('no cupy', e)
F=os.path.expanduser('~/dz/feat/')
Y=np.load(F+'v2_holdout_y.npy'); CA=np.load(F+'v2_holdout_cand.npy',mmap_mode='r')
h=np.load(os.path.expanduser('~/dz/proc/holdout.npz')); sc=h['scenario']
print('pos per query mean',Y.sum(1).mean(),'by scen',[round(float(Y[sc==s].sum(1).mean()),2) for s in range(6)])
print('scen counts',np.bincount(sc[:10000]),np.bincount(sc[100000:]),np.bincount(sc))
nh=np.diff(h['hid_ptr']); print('hidden mean by scen',[round(float(nh[sc==s].mean()),1) for s in range(6)])
# where are positives by slot
cs=Y[10000:30000].mean(0); print('pos rate slots 0-50,50-100,100-200,200-400,400-600',[round(float(cs[a:b].mean()),4) for a,b in [(0,50),(50,100),(100,200),(200,400),(400,600)]])
X=np.load(F+'v2_holdout_X.npy',mmap_mode='r'); x=np.asarray(X[100000:100500]).astype(np.float32)
fn=json.load(open(F+'v2_features.json'))
print('nan frac', {n:round(float(np.isnan(x[:,:,i]).mean()),2) for i,n in enumerate(fn) if np.isnan(x[:,:,i]).mean()>0.01})
r=x[:,:,fn.index('rrf')]; print('rrf sorted desc?', np.nanmean(np.diff(r,axis=1)<=1e-6))
# torch cuda into xgboost
try:
    t=torch.from_numpy(x.reshape(-1,x.shape[2])).cuda()
    class It(xgb.DataIter):
        def __init__(s): s.i=0; super().__init__()
        def next(s, inp):
            if s.i>=1: return False
            inp(data=t,label=torch.from_numpy(Y[100000:100500].reshape(-1).astype(np.float32)).cuda()); s.i+=1; return True
        def reset(s): s.i=0
    t0=time.time(); d=xgb.QuantileDMatrix(It(),max_bin=128); print('torch cuda QDM ok',d.num_row(),time.time()-t0)
except Exception as e:
    import traceback; traceback.print_exc()
