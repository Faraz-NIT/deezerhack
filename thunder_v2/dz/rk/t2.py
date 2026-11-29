import numpy as np, os, json, time, sys, types, torch
import xgboost as xgb
from xgboost import data as xd
import inspect
print(inspect.getsource(xd._is_cupy_alike))
if 'cupy' not in sys.modules:
    try:
        import cupy
    except Exception:
        st = types.ModuleType('cupy'); st.bool_ = np.bool_; st.float32 = np.float32; sys.modules['cupy'] = st
F=os.path.expanduser('~/dz/feat/')
Y=np.load(F+'v3_holdout_y.npy',mmap_mode='r'); X=np.load(F+'v3_holdout_X.npy',mmap_mode='r')
class It(xgb.DataIter):
    def __init__(s, a0, n): s.i=0; s.a0=a0; s.n=n; super().__init__()
    def next(s, inp):
        if s.i>=s.n: return False
        a=s.a0+s.i*1000; s.t=torch.from_numpy(np.asarray(X[a:a+1000])).cuda().float().reshape(-1,X.shape[2]).contiguous()
        inp(data=s.t,label=np.asarray(Y[a:a+1000]).reshape(-1).astype(np.float32),qid=np.repeat(np.arange(a,a+1000),600)); s.i+=1; return True
    def reset(s): s.i=0
t0=time.time(); d=xgb.QuantileDMatrix(It(100000,4),max_bin=128,nthread=3); print('torch-cuda QDM ok',d.num_row(),d.num_col(),time.time()-t0)
dv=xgb.QuantileDMatrix(It(104000,2),max_bin=128,nthread=3,ref=d)
t0=time.time()
b=xgb.train(dict(objective='rank:ndcg',device='cuda',tree_method='hist',max_bin=128,max_depth=8,lambdarank_pair_method='topk',lambdarank_num_pair_per_sample=50,eval_metric='ndcg@50',nthread=3),d,40,evals=[(d,'t'),(dv,'v')],verbose_eval=10)
print('train 40 rounds',time.time()-t0)
print(' '.join(l.strip().replace('\t','') for l in open('/proc/self/status') if l.startswith(('RssAnon','RssFile'))))
os.system('nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | grep "^%d,"'%os.getpid())
p=b.predict(dv); print(type(p),p.shape,p[:5])
# cross-check against the CPU path
x=np.asarray(X[104000:104001]).astype(np.float32).reshape(-1,X.shape[2])
p2=b.predict(xgb.DMatrix(x)); print('max abs diff vs CPU DMatrix', np.abs(p2-p[:600]).max())
