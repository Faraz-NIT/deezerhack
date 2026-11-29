"""Hold out playlists and mask them like the six official scenarios."""
import numpy as np, pyarrow.parquet as pq
O='/home/ubuntu/dz/proc/'
ptr=np.load(O+'train_indptr.npy'); idx=np.load(O+'train_indices.npy'); n=len(ptr)-1; ln=np.diff(ptr)
rng=np.random.default_rng(20261128)
SC=[('title_only',0,702),('title_first_1',1,682),('first_5',5,710),('first_10',10,722),('title_first_10',10,3500),('title_random_25',25,684)]
p=np.array([s[2] for s in SC])/7000
NH=110000                      # 10k val + 100k ranker-train
hold=rng.choice(np.flatnonzero(ln>=6),NH,replace=False)   # every playlist keeps >=1 hidden track
sc=rng.choice(6,NH,p=p)
seeds=[];hid=[];keep=[]
for h,s in zip(hold,sc):
    t=idx[ptr[h]:ptr[h+1]]; k=SC[s][1]
    if len(t)<=k:            # fall back to a scenario this playlist can support
        s=4 if len(t)>10 else 2 if len(t)>5 else 1; k=SC[s][1]
    if SC[s][0]=='title_random_25':
        m=np.zeros(len(t),bool); m[rng.choice(len(t),25,replace=False)]=True
    else:
        m=np.arange(len(t))<k
    sd=t[m]; hd=np.setdiff1d(t[~m],sd)
    if len(hd)==0: continue
    seeds.append(sd); hid.append(hd); keep.append((h,s))
keep=np.array(keep)
def pack(l):
    pt=np.zeros(len(l)+1,np.int64); pt[1:]=np.cumsum([len(x) for x in l]); return pt,np.concatenate(l).astype(np.int32)
sp,si=pack(seeds); hp,hi=pack(hid)
np.savez(O+'holdout.npz',pl=keep[:,0],scenario=keep[:,1],seed_ptr=sp,seed_idx=si,hid_ptr=hp,hid_idx=hi,names=np.array([s[0] for s in SC]))
print(len(keep),np.bincount(keep[:,1])/len(keep),'mean hidden',np.mean([len(x) for x in hid]),'median',np.median([len(x) for x in hid]))
