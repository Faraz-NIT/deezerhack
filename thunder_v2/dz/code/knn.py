"""Playlist-neighbour CF on GPU. Produces top-K candidates + scores for holdout or test queries."""
import numpy as np, torch, time, sys, argparse
from common import *
dev='cuda'
class KNN:
    def __init__(s,ptr,idx,titles,N,exclude=None):
        P=len(ptr)-1; keep=np.ones(P,bool)
        if exclude is not None: keep[exclude]=False
        ln=np.diff(ptr); rows=np.repeat(np.arange(P),ln); m=keep[rows]
        rows=rows[m]; cols=idx[m]; s.P=P; s.N=N
        s.len=torch.tensor(np.where(keep,ln,0),device=dev,dtype=torch.float32)
        ln2=np.where(keep,ln,0); p2=np.zeros(P+1,np.int64); p2[1:]=np.cumsum(ln2)
        s.rptr=torch.tensor(p2,device=dev); s.ridx=torch.tensor(cols,device=dev,dtype=torch.int64)
        o=np.argsort(cols,kind='stable'); cnt=np.bincount(cols,minlength=N)
        cp=np.zeros(N+1,np.int64); cp[1:]=np.cumsum(cnt)
        s.cptr=torch.tensor(cp,device=dev); s.cidx=torch.tensor(rows[o],device=dev,dtype=torch.int64)
        s.cnt=torch.tensor(cnt,device=dev,dtype=torch.float32)
        # position of each interaction inside its playlist (for CSC order)
        pos=np.arange(len(idx))-np.repeat(ptr[:-1],ln); s.cpos=torch.tensor(pos[m][o],device=dev,dtype=torch.int32)
        s.t2id={}; tid=np.full(P,-1,np.int64)
        for i,t in enumerate(titles):
            if keep[i] and t: tid[i]=s.t2id.setdefault(t,len(s.t2id))
        o=np.argsort(tid,kind='stable'); o=o[tid[o]>=0]; tc=np.bincount(tid[o],minlength=len(s.t2id))
        tp=np.zeros(len(s.t2id)+1,np.int64); tp[1:]=np.cumsum(tc)
        s.tptr=torch.tensor(tp,device=dev); s.tidx=torch.tensor(o,device=dev,dtype=torch.int64)
    @torch.no_grad()
    def sims(s,seeds,titles,a=0.5,tw=1.0,ta=0.5):
        """dense [B,P] playlist similarity numerator"""
        B=len(seeds); S=torch.zeros(B,s.P,device=dev)
        qb=torch.tensor(np.repeat(np.arange(B),[len(x) for x in seeds]),device=dev); qt=torch.tensor(np.concatenate(seeds).astype(np.int64),device=dev)
        if len(qt):
            rep,pl=expand(s.cptr,s.cidx,qt)
            S.view(-1).index_add_(0,qb[rep]*s.P+pl,(s.cnt[qt]+1).pow(-a)[rep])
        tb=[(i,s.t2id[t]) for i,t in enumerate(titles) if t and t in s.t2id]
        if tb and tw>0:
            tb=torch.tensor(tb,device=dev); rep,pl=expand(s.tptr,s.tidx,tb[:,1])
            tcnt=(s.tptr[tb[:,1]+1]-s.tptr[tb[:,1]]).float()
            S.view(-1).index_add_(0,tb[rep,0]*s.P+pl,tw*tcnt.pow(-ta)[rep] if ta else torch.full((len(rep),),tw,device=dev))
        return S
    @torch.no_grad()
    def recommend(s,seeds,titles,K=1000,a=0.5,c=0.4,g=1.5,b=0.2,tw=1.0,ta=0.0,topn=1000,nb=10):
        S=s.sims(seeds,titles,a,tw,ta)
        S=S/(s.len+nb).pow(c)
        w,p=torch.topk(S,K,dim=1); w=w.pow(g); B=len(seeds)
        out=torch.zeros(B,s.N,device=dev)
        fp=p.reshape(-1); fw=w.reshape(-1); nz=fw>0; fb=torch.arange(B,device=dev).repeat_interleave(K)[nz]; fp=fp[nz]; fw=fw[nz]
        rep,it=expand(s.rptr,s.ridx,fp)
        out.view(-1).index_add_(0,fb[rep]*s.N+it,fw[rep])
        out=out/(s.cnt+5).pow(b)
        qb=torch.tensor(np.repeat(np.arange(B),[len(x) for x in seeds]),device=dev); qt=torch.tensor(np.concatenate(seeds).astype(np.int64),device=dev)
        out[qb,qt]=-1
        sc,ix=torch.topk(out,topn,dim=1)
        return ix.cpu().numpy(),sc.cpu().numpy()
def run(model,seeds,titles,bs=200,**kw):
    I=[];S=[]
    for i in range(0,len(seeds),bs):
        ix,sc=model.recommend(seeds[i:i+bs],titles[i:i+bs],**kw); I.append(ix); S.append(sc)
    return np.concatenate(I),np.concatenate(S)
if __name__=='__main__':
    d=load(); h=d['h']; t0=time.time()
    m=KNN(d['ptr'],d['idx'],d['titles'],d['N'],exclude=h['pl']); print('built',time.time()-t0,flush=True)
    nv=int(sys.argv[1]) if len(sys.argv)>1 else 2000
    seeds=lists(h['seed_ptr'],h['seed_idx'],range(nv)); hid=lists(h['hid_ptr'],h['hid_idx'],range(nv)); scen=h['scenario'][:nv]
    titles=[d['titles'][p] if HAS_TITLE[s] else None for p,s in zip(h['pl'][:nv],scen)]
    base=dict(K=1000,a=0.5,c=0.4,g=1.5,b=0.2,tw=1.0,ta=0.0)
    t0=time.time(); ix,sc=run(m,seeds,titles,topn=1000,**base); print('time',time.time()-t0)
    evaluate(ix[:,:50],hid,scen,name='base')
    print('cand recall@1000',np.mean([np.isin(hid[i],ix[i]).mean() for i in range(nv)]),'@300',np.mean([np.isin(hid[i],ix[i,:300]).mean() for i in range(nv)]))
    for k,vs in [('a',[0.25,0.75,1.0]),('c',[0.0,0.2,0.6,0.8]),('g',[1.0,2.0,3.0]),('b',[0.0,0.1,0.3,0.4]),('K',[200,500,3000]),('tw',[0.3,3.0,10.0]),('nb',[0,30])]:
        for v in vs:
            kw=dict(base); kw[k]=v; ix,_=run(m,seeds,titles,topn=50,**kw); evaluate(ix,hid,scen,name=f'{k}={v}')
