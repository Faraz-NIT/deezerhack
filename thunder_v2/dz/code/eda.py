import pyarrow.parquet as pq, pyarrow as pa, pyarrow.compute as pc, numpy as np, glob, collections
D='/home/ubuntu/dz/dataset/'
for pat in ['playlists/train/playlists_train-part-0001.parquet','playlists/train/playlists_train-controls-v1.parquet','playlists/test-input/playlists_test_input-000000000000.parquet','playlists/test-input/playlists_test_input-controls-v1.parquet','tracks/tracks_metadata-part-0001.parquet','embeddings-audio/tracks_audio_embeddings-part-0001.parquet']:
    f=pq.ParquetFile(D+pat); print(pat, f.metadata.num_rows); print(f.schema_arrow)
    print(f.read_row_group(0).slice(0,2).to_pylist() if 'emb' not in pat and 'tracks_meta' not in pat else {k:(str(v)[:150]) for k,v in f.read_row_group(0).slice(0,1).to_pylist()[0].items()})
# playlists
tr=pa.concat_tables([pq.read_table(p) for p in sorted(glob.glob(D+'playlists/train/*part*.parquet'))])
print('train playlists',tr.num_rows)
ln=pc.list_value_length(tr['tracks']).to_numpy()
print('len pct',np.percentile(ln,[0,1,5,25,50,75,95,99,100]),ln.mean(), 'nb_tracks pct',np.percentile(tr['nb_tracks'].to_numpy(),[0,1,5,25,50,75,95,99,100]))
print('nb_tracks==len',(tr['nb_tracks'].to_numpy()==ln).mean())
flat=pc.list_flatten(tr['tracks'])
vc=pc.value_counts(flat); cnt=vc.field('counts').to_numpy(); print('interactions',len(flat),'distinct tracks',len(cnt))
for k in [1,2,3,5,10,20,50,100]: print('tracks with count>=',k,(cnt>=k).sum(),'cover',cnt[cnt>=k].sum()/cnt.sum())
tt=tr['title'].to_pylist(); print('title null',sum(t is None or t=='' for t in tt)/len(tt)); print(collections.Counter(tt).most_common(40)); print(tt[:40])
print('favorites pct',np.percentile(tr['nb_favorites'].to_numpy(),[50,90,99,100]))
te=pq.read_table(D+'playlists/test-input/playlists_test_input-000000000000.parquet')
print('test',te.num_rows, te.schema.names)
tl=pc.list_value_length(te['tracks']).fill_null(0).to_numpy(); ht=np.array([t is not None and t!='' for t in te['title'].to_pylist()])
print(collections.Counter(zip(tl.tolist(),ht.tolist())))
for c in te.schema.names:
    if c not in('playlist_id','title','tracks'): print(c, np.percentile(te[c].to_numpy(),[0,5,25,50,75,95,100]))
tflat=pc.list_flatten(te['tracks']); trs=set(vc.field('values').to_pylist()); tf=tflat.to_pylist()
print('test seed tracks',len(tf),'in train',np.mean([t in trs for t in tf]))
cd=dict(zip(vc.field('values').to_pylist(),cnt.tolist())); c=np.array([cd.get(t,0) for t in tf]); print('seed track train count pct',np.percentile(c,[5,25,50,75,95]))
print('test titles sample',[t for t in te['title'].to_pylist() if t][:40])
print('test ids in train', len(set(te['playlist_id'].to_pylist())&set(tr['playlist_id'].to_pylist())))
# duplicates within playlists
s=tr.slice(0,20000)['tracks'].to_pylist(); print('dup frac',np.mean([len(set(x))<len(x) for x in s]))
# random-25 order check: positions sorted? can't know. controls
print(pq.read_table(D+'playlists/test-input/playlists_test_input-controls-v1.parquet').slice(0,3).to_pylist())
# tracks meta
n=0;hasemb=0;dim=None;lyr=0;pr=[]
for p in sorted(glob.glob(D+'tracks/*.parquet')):
    f=pq.ParquetFile(p); n+=f.metadata.num_rows
    t=f.read(columns=['song_id','popularity_rank','lyrics_id','collaborative_embedding_scale'])
    hasemb+=t.num_rows-t['collaborative_embedding_scale'].null_count; lyr+=t.num_rows-t['lyrics_id'].null_count; pr.append(t['popularity_rank'].to_numpy(zero_copy_only=False))
    if dim is None:
        e=f.read_row_group(0,columns=['collaborative_embedding']); dim=collections.Counter(pc.list_value_length(e['collaborative_embedding']).to_pylist()).most_common(3)
pr=np.concatenate(pr); print('tracks',n,'has collab emb',hasemb,'dim',dim,'lyrics',lyr,'pop pct',np.nanpercentile(pr.astype(float),[0,10,50,90,100]),'pop==0',(pr==0).mean())
f=pq.ParquetFile(sorted(glob.glob(D+'embeddings-audio/*.parquet'))[0]); e=f.read_row_group(0); print('audio dim',collections.Counter(pc.list_value_length(e['audio_embedding']).to_pylist()).most_common(3), f.metadata.num_rows)
