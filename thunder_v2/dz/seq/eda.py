import numpy as np, sys, os
sys.path.insert(0, os.path.expanduser('~/dz/code'))
from common import *
d=load(); h=d['h']; N=d['N']
ptr,idx=d['ptr'],d['idx']
print({k:(v.shape,v.dtype) for k,v in h.items()})
print('scen counts all',np.bincount(h['scenario']), 'val',np.bincount(h['scenario'][:10000]))
ns=np.diff(h['seed_ptr']); nh=np.diff(h['hid_ptr'])
for s in range(6):
    m=h['scenario']==s; print(s,'nseeds',np.unique(ns[m])[:10],'hid mean',nh[m].mean(),'min',nh[m].min())
keep=np.ones(len(ptr)-1,bool); keep[h['pl']]=False
ln=np.diff(ptr); rows=np.repeat(np.arange(len(ptr)-1),ln); cnt=np.bincount(idx[keep[rows]],minlength=N)
print('tracks cnt>=1',(cnt>=1).sum(),'>=2',(cnt>=2).sum(),'>=5',(cnt>=5).sum(),'max',cnt.max())
srt=np.sort(cnt)[::-1]; cs=np.cumsum(srt)/srt.sum()
for v in [20000,40000,60000,100000,300000]: print('top',v,'coverage',cs[v-1],'min cnt',srt[v-1])
pr=np.load(O+'track_poprank.npy'); print('poprank',pr.dtype,pr.min(),pr.max(),(pr>0).sum())
for lo,hi in [(1,100),(100,1000),(1000,10000),(10000,100000),(100000,300000),(300000,1000001)]:
    m=(pr>=lo)&(pr<hi); print('rank',lo,hi,'n',m.sum(),'mean cnt',cnt[m].mean(),'median',np.median(cnt[m]))
m=pr==0; print('rank0 n',m.sum(),'mean cnt',cnt[m].mean())
al=np.load(O+'track_album.npy'); ar=np.load(O+'track_artist.npy')
print('albums',al.max()+1,'unknown',(al<0).sum(),'artists',ar.max()+1,'unknown',(ar<0).sum())
ac=np.bincount(ar[ar>=0]); print('artist size max',ac.max(),'top10',np.sort(ac)[-10:])
bc=np.bincount(al[al>=0]); print('album size max',bc.max(),'top10',np.sort(bc)[-10:], 'mean',bc.mean())
# seed count distribution
sc=cnt[h['seed_idx']]; print('seed cnt quantiles',np.quantile(sc,[.1,.25,.5,.75,.9,.99]),'mean',sc.mean(),'zero frac',(sc==0).mean())
hc=cnt[h['hid_idx'][:h['hid_ptr'][10000]]]; print('hid cnt quantiles',np.quantile(hc,[.1,.25,.5,.75,.9,.99]),'zero frac',(hc==0).mean(),'<10',(hc<10).mean())
# test
tp=np.load(O+'test_indptr.npy'); import pyarrow.parquet as pq
tt=pq.read_table(O+'test_meta.parquet')['title'].to_pylist(); nt=np.diff(tp)
import collections; print(collections.Counter(zip(nt.tolist(),[t is None for t in tt])))
# album run stats in val: frac of hidden tracks sharing album/artist with any seed / last seed
v=range(10000); 
sp,si,hp,hi=h['seed_ptr'],h['seed_idx'],h['hid_ptr'],h['hid_idx']
res=collections.defaultdict(list)
for i in v:
    s=si[sp[i]:sp[i+1]]; hh=hi[hp[i]:hp[i+1]]
    if len(s)==0: continue
    res[(h['scenario'][i],'alb')].append(np.isin(al[hh],al[s][al[s]>=0]).mean()); res[(h['scenario'][i],'art')].append(np.isin(ar[hh],ar[s][ar[s]>=0]).mean())
    res[(h['scenario'][i],'nexthid_same_album_as_last')].append(al[hh[0]]==al[s[-1]])
for k in sorted(res): print(k,np.mean(res[k]))
