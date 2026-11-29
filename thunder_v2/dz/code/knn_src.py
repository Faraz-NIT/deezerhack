"""Write several playlist-neighbour 'sources' (top-M ids + scores) for all holdout and test queries."""
import numpy as np, torch, time, sys, os, pyarrow.parquet as pq
from common import *; from knn import KNN, expand, dev
OUT=os.path.expanduser('~/dz/src/'); os.makedirs(OUT,exist_ok=True)
class KNN2(KNN):
    @torch.no_grad()
    def recommend(s,seeds,titles,K=1000,a=0.5,c=0.4,g=1.5,b=0.2,tw=1.0,ta=0.0,topn=1000,nb=10,pw=1.0,use_seeds=True):
        B=len(seeds); S=torch.zeros(B,s.P,device=dev)
        nl=[len(x) for x in seeds]
        qb=torch.tensor(np.repeat(np.arange(B),nl),device=dev); qt=torch.tensor(np.concatenate(seeds).astype(np.int64),device=dev)
        if len(qt) and use_seeds:
            w=(s.cnt[qt]+1).pow(-a)
            if pw!=1.0:
                rpos=torch.tensor(np.concatenate([np.arange(n)[::-1] for n in nl]).copy(),device=dev,dtype=torch.float32); w=w*(pw**rpos)
            rep,pl=expand(s.cptr,s.cidx,qt)
            S.view(-1).index_add_(0,qb[rep]*s.P+pl,w[rep])
        tb=[(i,s.t2id[t]) for i,t in enumerate(titles) if t and t in s.t2id]
        if tb and tw>0:
            tb=torch.tensor(tb,device=dev); rep,pl=expand(s.tptr,s.tidx,tb[:,1])
            tcnt=(s.tptr[tb[:,1]+1]-s.tptr[tb[:,1]]).float()
            S.view(-1).index_add_(0,tb[rep,0]*s.P+pl,tw*tcnt.pow(-ta)[rep])
        S=S/(s.len+nb).pow(c)
        K=min(K,s.P); w,p=torch.topk(S,K,dim=1); w=w.pow(g)
        out=torch.zeros(B,s.N,device=dev)
        fp=p.reshape(-1); fw=w.reshape(-1); nz=fw>0; fb=torch.arange(B,device=dev).repeat_interleave(K)[nz]; fp=fp[nz]; fw=fw[nz]
        rep,it=expand(s.rptr,s.ridx,fp)
        out.view(-1).index_add_(0,fb[rep]*s.N+it,fw[rep])
        out=out/(s.cnt+5).pow(b)
        if len(qt): out[qb,qt]=0
        sc,ix=torch.topk(out,topn,dim=1); ix[sc<=0]=-1
        return ix.int().cpu().numpy(),sc.cpu().numpy()
CFG={
 'knnA':dict(K=1000,a=.41,c=.49,g=1.43,b=.085,tw=.91,ta=.58),
 'knnB':dict(K=10000,a=.45,c=.47,g=1.38,b=.02,tw=.02,ta=.37),
 'knnC':dict(K=300,a=.08,c=.5,g=1.5,b=.06,tw=.43,ta=.05),
 'knnS':dict(K=2000,a=.3,c=.3,g=1.0,b=0.0,tw=0.0),
 'knnL':dict(K=1000,a=.41,c=.49,g=1.43,b=.085,tw=.3,ta=.58,pw=0.75),
 'knnT':dict(K=20000,c=0.0,g=1.0,b=0.0,tw=1.0,ta=0.0,use_seeds=False),
 'knnT2':dict(K=20000,c=0.3,g=1.0,b=0.25,tw=1.0,ta=0.0,use_seeds=False),
}
def queries(d,which):
    h=d['h']
    if which=='holdout':
        seeds=lists(h['seed_ptr'],h['seed_idx']); titles=[d['titles'][p] if HAS_TITLE[s] else None for p,s in zip(h['pl'],h['scenario'])]
    else:
        seeds=lists(np.load(O+'test_indptr.npy'),np.load(O+'test_indices.npy')); titles=pq.read_table(O+'test_meta.parquet')['title'].to_pylist()
    return seeds,titles
if __name__=='__main__':
    d=load(); h=d['h']; m=KNN2(d['ptr'],d['idx'],d['titles'],d['N'],exclude=h['pl'])
    names=sys.argv[1].split(','); M=int(sys.argv[2]) if len(sys.argv)>2 else 500; bs=100
    for which in ['holdout','test']:
        seeds,titles=queries(d,which); Q=len(seeds)
        for nm in names:
            t0=time.time(); IX=np.zeros((Q,M),np.int32); SCO=np.zeros((Q,M),np.float32)
            for i in range(0,Q,bs):
                IX[i:i+bs],SCO[i:i+bs]=m.recommend(seeds[i:i+bs],titles[i:i+bs],topn=M,**CFG[nm])
            np.save(OUT+f'{nm}_{which}_ix.npy',IX); np.save(OUT+f'{nm}_{which}_sc.npy',SCO)
            if which=='holdout':
                hid=lists(h['hid_ptr'],h['hid_idx'],range(NVAL))
                evaluate(IX[:NVAL,:50],hid,h['scenario'][:NVAL],name=f'{nm} {time.time()-t0:.0f}s recall@{M} {np.mean([np.isin(hid[i],IX[i]).mean() for i in range(NVAL)]):.4f} |')
