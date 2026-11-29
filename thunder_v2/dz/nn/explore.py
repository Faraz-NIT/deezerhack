import numpy as np, os, sys, torch
torch.set_num_threads(4)
sys.path.insert(0, os.path.expanduser('~/dz/code'))
from common import *
d=load(); h=d['h']; ptr=d['ptr']; idx=d['idx']; N=d['N']
print('N',N,'P',len(ptr)-1,'nnz',len(idx))
ln=np.diff(ptr); print('len min/med/max',ln.min(),np.median(ln),ln.max())
print('holdout keys',{k:(v.shape,v.dtype) for k,v in h.items()})
pl=h['pl']; sc=h['scenario']; print('unique pl',len(np.unique(pl)), 'scen counts',np.bincount(sc), 'first10k',np.bincount(sc[:10000]))
sl=np.diff(h['seed_ptr']); hl=np.diff(h['hid_ptr'])
for s in range(6):
    m=sc==s
    print(SC[s],'seed len',np.unique(sl[m])[:5],'hid len min/mean/max',hl[m].min(),hl[m].mean(),hl[m].max(),'pl len min',ln[pl[m]].min(),'seed+hid==len',np.mean(sl[m]+hl[m]==ln[pl[m]]))
# is seed prefix?
for s in [1,4,5]:
    i=np.where(sc==s)[0][0]; p=pl[i]; full=idx[ptr[p]:ptr[p+1]]; seed=h['seed_idx'][h['seed_ptr'][i]:h['seed_ptr'][i+1]]
    pos=[int(np.where(full==t)[0][0]) for t in seed]; print(SC[s],'seed positions',pos[:30],'len',len(full))
keep=np.ones(len(ptr)-1,bool); keep[pl]=False
rows=np.repeat(np.arange(len(ptr)-1),ln); m=keep[rows]
cnt=np.bincount(idx[m],minlength=N)
for t in [1,2,3,4,5,10]: print('tracks cnt>=',t,(cnt>=t).sum(),'interaction share',cnt[cnt>=t].sum()/cnt.sum())
art=np.load(O+'track_artist.npy'); alb=np.load(O+'track_album.npy'); pr=np.load(O+'track_poprank.npy')
print('art max',art.max(),'unk',(art<0).mean(),'alb max',alb.max(),'unk',(alb<0).mean())
ac=np.bincount(art[idx[m]]+1,minlength=art.max()+2); bc=np.bincount(alb[idx[m]]+1,minlength=alb.max()+2)
for t in [1,2,3,5]: print('artists cnt>=',t,(ac[1:]>=t).sum(),'albums cnt>=',t,(bc[1:]>=t).sum())
print('poprank: zero frac',(pr==0).mean(),'max',pr.max(),'quantiles',np.quantile(pr[pr>0],[0.01,0.25,0.5,0.75,0.99]))
print('poprank vs cnt: mean cnt for pr==0',cnt[pr==0].mean(),' pr 1..1000',cnt[(pr>0)&(pr<=1000)].mean(),' pr>5e5',cnt[pr>5e5].mean())
scale=np.load(O+'collab_scale.npy'); print('scale zero frac',(scale==0).mean(),'quant',np.quantile(scale[scale>0],[0.01,0.5,0.99]))
c=np.load(O+'collab_i8.npy',mmap_mode='r'); sub=np.where(scale>0)[0][::500]; x=c[sub].astype(np.float32)*scale[sub,None]
nr=np.linalg.norm(x,axis=1); print('collab norm quant',np.quantile(nr,[0.01,0.25,0.5,0.75,0.99]),'i8 absmax mean',np.abs(c[sub]).max(1).mean(),'per-dim std',x.std(0)[:8],'mean',x.mean(0)[:8])
print('norm vs cnt corr',np.corrcoef(nr,np.log1p(cnt[sub]))[0,1])
print('cnt==0 tracks have collab',(scale[cnt==0]>0).mean(),'cnt>=3 have collab',(scale[cnt>=3]>0).mean())
# hidden tracks of val: share with cnt==0, <3
hv=h['hid_idx'][:h['hid_ptr'][10000]]; print('val hidden: cnt==0',(cnt[hv]==0).mean(),'cnt<3',(cnt[hv]<3).mean(),'has collab',(scale[hv]>0).mean(), 'cnt0 with collab',(scale[hv[cnt[hv]==0]]>0).mean())
sv=h['seed_idx'][:h['seed_ptr'][10000]]; print('val seeds: cnt==0',(cnt[sv]==0).mean(),'cnt<3',(cnt[sv]<3).mean())
import pyarrow.parquet as pq
tm=pq.read_table(O+'test_meta.parquet').to_pandas(); print(tm.head(8)); tl=np.diff(np.load(O+'test_indptr.npy')); print('test seed lens',np.unique(tl,return_counts=True),'null title',tm.title.isnull().sum())
import collections
print('title examples',d['titles'][:30]); L=np.array([len(t) for t in d['titles'][:200000]]); print('title len quant',np.quantile(L,[0.5,0.9,0.99,1.0]))
print('test indices max',np.load(O+'test_indices.npy').max(), 'test seeds cnt==0',(cnt[np.load(O+'test_indices.npy')]==0).mean())
