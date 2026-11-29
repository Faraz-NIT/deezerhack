"""Integer-encode the whole dataset into compact numpy arrays under ~/dz/proc."""
import pyarrow.parquet as pq, pyarrow as pa, pyarrow.compute as pc, numpy as np, glob, os, time, sys
D='/home/ubuntu/dz/dataset/'; O='/home/ubuntu/dz/proc/'; os.makedirs(O,exist_ok=True)
t0=time.time()
def log(*a): print(f'[{time.time()-t0:7.1f}s]',*a,flush=True)
# ---- tracks
parts=sorted(glob.glob(D+'tracks/*.parquet'))
meta=pa.concat_tables([pq.read_table(p,columns=['song_id','album_id','artist_id','song_title','album_title','artist_name','popularity_rank','lyrics_id']) for p in parts])
NM=meta.num_rows; log('meta tracks',NM)
tr=pa.concat_tables([pq.read_table(p) for p in sorted(glob.glob(D+'playlists/train/*part*.parquet'))])
def lflat(col):
    return pa.concat_arrays([c.flatten().cast(pa.large_string()) for c in (col.chunks if isinstance(col,pa.ChunkedArray) else [col])])
te=pq.read_table(D+'playlists/test-input/playlists_test_input-000000000000.parquet').combine_chunks()
flat=lflat(tr['tracks']); tflat=lflat(te['tracks'])
sid=pa.concat_arrays([c.cast(pa.large_string()) for c in meta['song_id'].chunks])
allpl=pc.unique(pa.concat_arrays([flat,tflat]))
extra=allpl.filter(pc.invert(pc.is_in(allpl,value_set=sid)))
log('playlist tracks missing from metadata',len(extra))
ids=pa.concat_arrays([sid,extra]); N=len(ids)
pq.write_table(pa.table({'song_id':ids}),O+'track_ids.parquet')
def enc(col):
    d=pc.dictionary_encode(col.combine_chunks() if isinstance(col,pa.ChunkedArray) else col)
    return d.indices.fill_null(-1).to_numpy(zero_copy_only=False).astype(np.int32), d.dictionary
art,artd=enc(meta['artist_id']); alb,albd=enc(meta['album_id'])
a=np.full(N,-1,np.int32); a[:NM]=art; np.save(O+'track_artist.npy',a)
a=np.full(N,-1,np.int32); a[:NM]=alb; np.save(O+'track_album.npy',a)
a=np.zeros(N,np.int32); a[:NM]=meta['popularity_rank'].to_numpy(zero_copy_only=False); np.save(O+'track_poprank.npy',a)
a=np.zeros(N,bool); a[:NM]=~np.asarray(meta['lyrics_id'].is_null()); np.save(O+'track_haslyrics.npy',a)
pq.write_table(meta.select(['song_title','album_title','artist_name']),O+'track_text.parquet')
# artist names per artist idx
first=np.zeros(len(artd),np.int64); _v=np.flatnonzero(art>=0)[::-1]; first[art[_v]]=_v
pq.write_table(pa.table({'artist_name':meta['artist_name'].take(pa.array(first))}),O+'artist_names.parquet')
log('tracks N',N,'artists',len(artd),'albums',len(albd)); del meta
# ---- playlists
def csr(tab,name):
    f=lflat(tab['tracks'])
    idx=pc.index_in(f,value_set=ids).to_numpy(zero_copy_only=False)
    assert not np.isnan(idx.astype(float)).any()
    ln=pc.list_value_length(tab['tracks']).fill_null(0).to_numpy()
    ptr=np.zeros(len(ln)+1,np.int64); ptr[1:]=np.cumsum(ln)
    np.save(O+name+'_indptr.npy',ptr); np.save(O+name+'_indices.npy',idx.astype(np.int32))
    cols={'playlist_id':tab['playlist_id'],'title':tab['title']}
    for c in ['nb_favorites','nb_tracks','nb_distinct_artists','nb_distinct_albums']:
        if c in tab.schema.names: cols[c]=tab[c]
    pq.write_table(pa.table(cols),O+name+'_meta.parquet'); log(name,len(ln),len(idx))
csr(tr,'train'); csr(te,'test'); del tr,flat
# ---- collab embeddings
E=np.lib.format.open_memmap(O+'collab_i8.npy','w+',np.int8,(N,128)); S=np.zeros(N,np.float32); o=0
for p in parts:
    f=pq.ParquetFile(p)
    for rg in range(f.num_row_groups):
        t=f.read_row_group(rg,columns=['collaborative_embedding','collaborative_embedding_scale'])
        e=t['collaborative_embedding'].combine_chunks(); n=len(e); ln=pc.list_value_length(e).fill_null(0).to_numpy(zero_copy_only=False)
        v=e.flatten().to_numpy(zero_copy_only=False); ok=ln==128
        assert v.size==ok.sum()*128, (v.size,ok.sum())
        E[o:o+n][ok]=v.reshape(-1,128); S[o:o+n]=np.nan_to_num(t['collaborative_embedding_scale'].to_numpy(zero_copy_only=False)); o+=n
assert o==NM; E.flush(); np.save(O+'collab_scale.npy',S); log('collab done, nonzero',(S>0).sum())
if '--audio' in sys.argv:
    A=np.lib.format.open_memmap(O+'audio_i8.npy','w+',np.int8,(N,1024)); AS=np.zeros(N,np.float32)
    for p in sorted(glob.glob(D+'embeddings-audio/*.parquet')):
        f=pq.ParquetFile(p)
        for rg in range(f.num_row_groups):
            t=f.read_row_group(rg); ix=pc.index_in(t['song_id'].cast(pa.large_string()),value_set=ids).to_numpy(zero_copy_only=False)
            e=t['audio_embedding'].combine_chunks(); ln=pc.list_value_length(e).fill_null(0).to_numpy(zero_copy_only=False); ok=(ln==1024)&~np.isnan(ix.astype(float))
            okl=ln==1024; v=e.flatten().to_numpy(zero_copy_only=False).reshape(-1,1024)
            sel=ok[okl]; tgt=ix[ok].astype(np.int64); order=np.argsort(tgt)
            A[tgt[order]]=v[sel][order]; AS[tgt]=np.nan_to_num(t['audio_embedding_scale'].to_numpy(zero_copy_only=False))[ok]
        log('audio',p[-12:])
    A.flush(); np.save(O+'audio_scale.npy',AS); log('audio nonzero',(AS>0).sum())
log('done')
