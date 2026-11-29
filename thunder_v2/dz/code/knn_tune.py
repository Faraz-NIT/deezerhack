import numpy as np, torch, time, sys, json
from common import *; from knn import *
d=load(); h=d['h']; m=KNN(d['ptr'],d['idx'],d['titles'],d['N'],exclude=h['pl'])
nv=5000; seeds=lists(h['seed_ptr'],h['seed_idx'],range(nv)); hid=lists(h['hid_ptr'],h['hid_idx'],range(nv)); scen=h['scenario'][:nv]
titles=[d['titles'][p] if HAS_TITLE[s] else None for p,s in zip(h['pl'][:nv],scen)]
rng=np.random.default_rng(0); res=[]
for it in range(int(sys.argv[1])):
    kw=dict(K=int(rng.choice([500,1000,2000,5000,10000])),a=rng.uniform(0,0.5),c=rng.uniform(0,0.5),g=rng.uniform(0.5,1.6),b=rng.uniform(0,0.2),tw=float(np.exp(rng.uniform(np.log(0.01),np.log(1)))),ta=rng.uniform(0,0.6),nb=10)
    ix,_=run(m,seeds,titles,topn=50,**kw); sc,out,_,_=evaluate(ix,hid,scen,verbose=False)
    res.append((kw,{k:v[2] for k,v in out.items()})); print(it,round(sc,4),{k:round(v,3) if isinstance(v,float) else v for k,v in kw.items()},flush=True)
    json.dump(res,open('../knn_tune.json','w'))
for k in SC+['overall']:
    b=max(res,key=lambda r:r[1][k]); print(k,round(b[1][k],4),b[0])
