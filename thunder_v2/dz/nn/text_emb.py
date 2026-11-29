"""Text features for the multimodal item tower: multilingual-e5-small embeddings of artist names, album titles and song titles,
reduced to 64-d with PCA, cached as float16 in ~/dz/nn/feat/ :
  artist_txt64.npy [774352, 64]   (row = artist id)      album_txt64.npy [n_album, 64] (row = album id)
  song_txt64.npy   [N, 64]        (row = track index; zeros where there is no metadata)
Zero rows = missing text."""
import numpy as np, torch, pyarrow.parquet as pq, pyarrow as pa, pyarrow.compute as pc, os, time, sys
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'true'); os.environ.setdefault('RAYON_NUM_THREADS', '4')
from transformers import AutoTokenizer, AutoModel
torch.set_num_threads(4)
O = os.path.expanduser('~/dz/proc/'); FD = os.path.expanduser('~/dz/nn/feat/'); os.makedirs(FD, exist_ok=True)
dev = 'cuda'; NAME = 'intfloat/multilingual-e5-small'; K = 64
tok = AutoTokenizer.from_pretrained(NAME); enc = AutoModel.from_pretrained(NAME, torch_dtype=torch.float16).to(dev).eval()
t0 = time.time()


@torch.no_grad()
def encode(strs, bs=4096, maxlen=24):
    n = len(strs); out = np.zeros((n, 384), np.float16)
    order = np.argsort(np.fromiter((len(s) for s in strs), dtype=np.int32, count=n), kind='stable')
    for i in range(0, n, bs * 16):
        ids = order[i:i + bs * 16]
        t = tok(['query: ' + strs[j] for j in ids], padding=True, truncation=True, max_length=maxlen, return_tensors='pt')
        for k in range(0, len(ids), bs):
            ii = t['input_ids'][k:k + bs].to(dev); am = t['attention_mask'][k:k + bs].to(dev)
            L = int(am.sum(1).max()); ii = ii[:, :L]; am = am[:, :L]
            h = enc(input_ids=ii, attention_mask=am).last_hidden_state.float()
            e = (h * am.unsqueeze(-1)).sum(1) / am.sum(1, keepdim=True)
            out[ids[k:k + bs]] = torch.nn.functional.normalize(e, dim=-1).half().cpu().numpy()
        if (i // (bs * 16)) % 10 == 0: print(f'  encoded {min(n, i + bs * 16)}/{n}  {time.time()-t0:.0f}s', flush=True)
    return out


def embed_unique(strings, name):
    """strings: list (None/'' = missing). Returns float16 [len, K] (PCA of the e5 vectors, global unit RMS), zeros where missing."""
    arr = pa.array(strings, type=pa.string()); de = pc.dictionary_encode(arr)
    uniq = de.dictionary.to_pylist(); code = de.indices.to_numpy(zero_copy_only=False)
    code = np.where(np.isnan(code.astype(np.float64)), -1, code).astype(np.int64) if code.dtype.kind == 'f' else np.asarray(code, np.int64)
    valid = np.array([bool(u and u.strip()) for u in uniq])
    print(name, 'items', len(strings), 'unique', len(uniq), 'valid unique', int(valid.sum()), flush=True)
    X = encode([u if v else '' for u, v in zip(uniq, valid)])
    Xs = torch.as_tensor(X[valid][::max(1, int(valid.sum()) // 500000)], device=dev).float()
    mu = Xs.mean(0); C = (Xs - mu).T @ (Xs - mu) / len(Xs); w, V = torch.linalg.eigh(C); V = V[:, -K:].flip(1)
    s = ((Xs - mu) @ V).std()
    print(name, 'PCA explained variance', float(w[-K:].sum() / w.sum()), flush=True)
    Y = np.zeros((len(uniq), K), np.float16)
    for i in range(0, len(uniq), 1 << 19):
        Y[i:i + (1 << 19)] = (((torch.as_tensor(X[i:i + (1 << 19)], device=dev).float() - mu) @ V) / s).half().cpu().numpy()
    Y[~valid] = 0
    out = np.zeros((len(strings), K), np.float16); ok = code >= 0; out[ok] = Y[code[ok]]
    return out


tt = pq.read_table(O + 'track_text.parquet'); nT = tt.num_rows
art = np.load(O + 'track_artist.npy'); alb = np.load(O + 'track_album.npy'); N = len(art)
# artists (row = artist id)
an = pq.read_table(O + 'artist_names.parquet')['artist_name'].to_pylist()
np.save(FD + 'artist_txt64.npy', embed_unique(an, 'artist')); del an
# albums (row = album id): title taken from the first track of the album
at = tt['album_title'].to_pylist(); n_alb = int(alb.max()) + 1
ua, first = np.unique(alb[:nT], return_index=True); titles = [None] * n_alb
for a_, f_ in zip(ua, first):
    if a_ >= 0: titles[a_] = at[f_]
del at
np.save(FD + 'album_txt64.npy', embed_unique(titles, 'album')); del titles
# songs (row = track index)
st = tt['song_title'].to_pylist() + [None] * (N - nT)
np.save(FD + 'song_txt64.npy', embed_unique(st, 'song'))
print('done', time.time() - t0, flush=True)
