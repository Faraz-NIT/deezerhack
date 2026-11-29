import numpy as np, xgboost as xgb, os, json, time, resource
F=os.path.expanduser('~/dz/feat/')
Y=np.load(F+'v2_holdout_y.npy'); X=np.load(F+'v2_holdout_X.npy',mmap_mode='r')
NQ=4000
class It(xgb.DataIter):
    def __init__(s): s.i=0; super().__init__()
    def next(s, inp):
        if s.i>=4: return False
        a=100000+s.i*1000; x=np.asarray(X[a:a+1000]).astype(np.float32).reshape(-1,X.shape[2])
        inp(data=x,label=Y[a:a+1000].reshape(-1).astype(np.float32),qid=np.repeat(np.arange(a,a+1000),600)); s.i+=1; return True
    def reset(s): s.i=0
t0=time.time(); d=xgb.QuantileDMatrix(It(),max_bin=128,nthread=4); print('numpy QDM ok',d.num_row(),time.time()-t0, 'maxrss GB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6)
t0=time.time()
b=xgb.train(dict(objective='rank:ndcg',device='cuda',tree_method='hist',max_bin=128,max_depth=8,lambdarank_pair_method='topk',lambdarank_num_pair_per_sample=50,eval_metric='ndcg@50',nthread=4),d,30,evals=[(d,'t')],verbose_eval=10)
print('train 30 rounds',time.time()-t0,'maxrss GB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6)
os.system('nvidia-smi --query-compute-apps=pid,used_memory --format=csv | grep %d'%os.getpid())
x=np.asarray(X[0:500]).astype(np.float32).reshape(-1,X.shape[2])
t0=time.time(); b.set_param({'device':'cuda'}); p=b.inplace_predict(x); print(type(p),p.shape,time.time()-t0)
