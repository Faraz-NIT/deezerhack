import numpy as np, torch, pyarrow.parquet as pq, os
O=os.path.expanduser('~/dz/proc/')
SC=['title_only','title_first_1','first_5','first_10','title_first_10','title_random_25']
W=np.array([702,682,710,722,3500,684])/7000
HAS_TITLE=np.array([1,1,0,0,1,1],bool)
NVAL=10000
def load():
    d={}
    d['ptr']=np.load(O+'train_indptr.npy'); d['idx']=np.load(O+'train_indices.npy')
    h=np.load(O+'holdout.npz'); d['h']={k:h[k] for k in h.files}
    d['titles']=pq.read_table(O+'train_meta.parquet',columns=['title'])['title'].to_pylist()
    d['N']=len(np.load(O+'track_artist.npy',mmap_mode='r'))
    return d
def lists(ptr,idx,sel=None):
    r=range(len(ptr)-1) if sel is None else sel
    return [idx[ptr[i]:ptr[i+1]] for i in r]
def evaluate(recs,hid,scen,verbose=True,name=''):
    """recs: [B,50] int array; hid: list of arrays; scen: [B] ints. Returns test-weighted score."""
    B=len(hid); disc=1/np.log2(np.arange(2,52)); cd=np.concatenate([[0],np.cumsum(disc)])
    nd=np.zeros(B); rc=np.zeros(B)
    for i in range(B):
        r=np.isin(recs[i],hid[i]); nd[i]=(r*disc).sum()/cd[min(50,len(hid[i]))]; rc[i]=r.sum()/len(hid[i])
    out={}
    N=R=0
    for s in range(6):
        m=scen==s
        if m.sum()==0: continue
        n,r=nd[m].mean(),rc[m].mean(); out[SC[s]]=(n,r,2*n*r/(n+r+1e-12)); N+=W[s]*n; R+=W[s]*r
    sc=2*N*R/(N+R+1e-12); out['overall']=(N,R,sc)
    if verbose: print(name,' | '.join(f'{k}:{v[2]:.4f}' for k,v in out.items()),f'| ndcg {N:.4f} rec {R:.4f}',flush=True)
    return sc,out,nd,rc
def expand(ptr,idx,keys):
    """keys: [M] row ids -> (rep [T] index into keys, items [T])"""
    st=ptr[keys]; cnt=ptr[keys+1]-st
    rep=torch.repeat_interleave(torch.arange(len(keys),device=keys.device),cnt)
    cs=torch.cumsum(cnt,0)-cnt
    off=torch.arange(int(cnt.sum()),device=keys.device)-cs[rep]
    return rep,idx[st[rep]+off]
