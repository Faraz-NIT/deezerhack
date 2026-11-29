"""Compare lexical playlist encoders with a trainable song tower on a shared donor corpus."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import re
from time import monotonic
import unicodedata
from zlib import crc32

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F


ARMS = ("words", "subwords", "gated_conv", "permuted_titles")
BUCKETS = 65536
MAX_WORDS = 10
SUBWORDS = 4
PATTERN = re.compile(r"[^\W_]+|[^\w\s]", re.UNICODE)


@lru_cache(maxsize=150_000)
def encode_word(word):
    def bucket(s):
        return 1 + crc32(s.encode("utf-8")) % (BUCKETS-1)
    bounded = "<" + word[:64] + ">"
    grams = [bounded[i:i+3] for i in range(max(1, len(bounded)-2))]
    if len(grams) > SUBWORDS:
        grams = [grams[int(i)] for i in np.linspace(0,len(grams)-1,SUBWORDS)]
    return [bucket(word), *(bucket(g) for g in grams)]


def encode_title(text):
    matrix = np.zeros((MAX_WORDS, SUBWORDS+1), np.int32)
    words = PATTERN.findall(unicodedata.normalize("NFKC",text or "").casefold())
    for i, word in enumerate(words[:MAX_WORDS]):
        codes = encode_word(word)
        matrix[i,:len(codes)] = codes
    return matrix


def title_table(root):
    tables = [pq.read_table(root/"proc"/(s+"_meta.parquet"), columns=["title"])["title"].combine_chunks()
              for s in ("train","test")]
    names = pa.concat_arrays(tables).dictionary_encode()
    codes = names.indices.fill_null(len(names.dictionary)).to_numpy().astype(np.int32)
    features = np.zeros((len(names.dictionary)+1,MAX_WORDS,SUBWORDS+1), np.int32)
    for i, name in enumerate(names.dictionary.to_pylist()):
        features[i] = encode_title(name)
    train, test = codes[:len(tables[0])], codes[len(tables[0]):]
    return features,train,test


class TitleSongModel(nn.Module):
    def __init__(self, arm, spectral_dim, vocabulary, dim=64):
        super().__init__()
        self.arm = arm
        self.word = nn.Embedding(BUCKETS, dim, padding_idx=0)
        self.subword = nn.Embedding(BUCKETS, dim, padding_idx=0)
        self.conv = nn.Conv1d(dim, 2*dim, 3, padding=1)
        self.attention = nn.Linear(dim,1)
        self.query = nn.Sequential(nn.Linear(dim,96), nn.GELU(), nn.Linear(96,dim))
        self.song = nn.Linear(spectral_dim,dim,bias=False)
        self.residual = nn.Embedding(vocabulary,dim,sparse=True)
        nn.init.normal_(self.residual.weight,std=.005)

    def text(self, token):
        mask = token[:,:,0] != 0
        words = self.word(token[:,:,0])
        if self.arm != "words":
            grams = token[:,:,1:]
            words = words + self.subword(grams).sum(2) / (grams!=0).sum(2,keepdim=True).clamp_min(1)
        if self.arm == "gated_conv":
            context = F.glu(self.conv(words.transpose(1,2)),dim=1).transpose(1,2)
            words = words + context
            att = self.attention(words).squeeze(-1).masked_fill(~mask,-1e4).softmax(1)
            pooled = (words * (att*mask)[:,:,None]).sum(1)
        else:
            pooled = (words*mask[:,:,None]).sum(1) / mask.sum(1,keepdim=True).clamp_min(1)
        return F.normalize(self.query(pooled),dim=-1)

    def items(self, ids, graph):
        return F.normalize(self.song(graph[ids])+self.residual(ids),dim=-1)


def graph_inputs(root,basis):
    with np.load(basis) as z:
        vocab = z["track_ids"].astype(np.int32)
        features = z["basis"].astype(np.float32)
    if vocab.max() >= 8_249_131 or len(np.unique(vocab))!=len(vocab):
        raise ValueError("Invalid shared song vocabulary")
    ids=np.load(root/"proc/train_indices.npy",mmap_mode="r")
    ptr=np.load(root/"proc/train_indptr.npy",mmap_mode="r")
    mapping=np.full(len(np.load(root/"proc/track_artist.npy",mmap_mode="r")),-1,np.int32)
    mapping[vocab]=np.arange(len(vocab))
    local=mapping[ids]
    keep=np.ones(len(ptr)-1,bool)
    with np.load(root/"proc/holdout.npz") as masks:
        keep[masks["pl"]]=False
    if keep.sum()!=890000:
        raise ValueError("Expected all 110,000 evaluated donor playlists excluded")
    valid=(local>=0)&np.repeat(keep,np.diff(ptr))
    offsets=np.r_[np.int32(0),np.cumsum(valid,dtype=np.int32)][ptr]
    return vocab,features,local[valid],offsets


def train(args):
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    start=monotonic()
    feats, train_title, test_title=title_table(args.root)
    vocab,graph_np,idx,offsets=graph_inputs(args.root,args.basis)
    eligible=np.flatnonzero((np.diff(offsets)>0)&(feats[train_title,0,0]!=0))
    print(f"{len(eligible):,} eligible donor playlists, {len(vocab):,} songs, {len(feats)-1:,} distinct title strings",flush=True)
    freq=np.bincount(idx,minlength=len(vocab))
    device=torch.device("cuda")
    def tensor(x):
        return torch.as_tensor(x,device=device)
    # The noise distribution contains only eligible training interactions.
    noise=freq.astype(np.float64)**.75
    probability=noise/noise.sum()
    cdf=tensor(probability.cumsum())
    cdf[-1]=1.
    log_q=tensor(np.log(probability).astype(np.float32))
    graph=F.normalize(tensor(graph_np),dim=1)
    tokens=tensor(feats)
    title=tensor(train_title)
    offset=tensor(offsets)
    songs=tensor(idx)
    donors=tensor(eligible)
    permuted=tensor(np.random.default_rng(7129).permutation(eligible))
    report={"donor_playlists":len(eligible),"training_interactions":len(idx),"vocabulary":len(vocab),
            "epochs_in_draws":args.steps*args.batch/len(eligible),"steps":args.steps,
            "batch":args.batch,"positive_draws":8,"noise_draws":384,"dimension":64,"arms":{}}
    for arm in ARMS:
        torch.manual_seed(32987)
        generator=torch.Generator(device=device).manual_seed(65749)
        model=TitleSongModel(arm,graph.shape[1],len(vocab)).to(device)
        dense_params=[p for name,p in model.named_parameters() if name!="residual.weight"]
        dense=torch.optim.AdamW(dense_params,lr=.0015)
        sparse=torch.optim.SparseAdam(model.residual.parameters(),lr=.002)
        avg=torch.zeros((),device=device)
        history=[]
        for step in range(args.steps):
            loc=torch.randint(len(donors),(args.batch,),device=device,generator=generator)
            rows=donors[loc]
            source=permuted[loc] if arm=="permuted_titles" else rows
            q=model.text(tokens[title[source].long()].long())
            lo,hi=offset[rows],offset[rows+1]
            positions=lo[:,None]+(torch.rand((len(rows),8),device=device,generator=generator)*(hi-lo)[:,None]).long()
            pos=songs[positions.long()].long()
            neg=torch.searchsorted(cdf,torch.rand(384,device=device,generator=generator,dtype=torch.float64))
            logits=12.*(q@model.items(neg,graph).T)-log_q[neg]
            logits=logits.masked_fill((neg[None,:,None]==pos[:,None,:]).any(2),-1e4)
            positive=12.*(q[:,None,:]*model.items(pos,graph)).sum(2)-log_q[pos]
            loss=F.softplus(logits.logsumexp(1)[:,None]-positive).mean()
            dense.zero_grad(set_to_none=True)
            sparse.zero_grad(set_to_none=True)
            loss.backward()
            dense.step()
            sparse.step()
            avg+=loss.detach()
            if (step+1)%300==0 or step+1==args.steps:
                steps_since=(step+1)%300 or 300
                value=float(avg/steps_since)
                if not np.isfinite(value):
                    raise ValueError("Nonfinite objective")
                history.append(value)
                avg.zero_()
                print(arm,step+1,round(value,4),round(monotonic()-start,1),flush=True)
        torch.save({"arm":arm,"state":model.state_dict(),"spectral_dim":graph.shape[1],"vocabulary":len(vocab)},args.out/(arm+".pt"))
        report["arms"][arm]={"loss":history}
        (args.out/"training.json").write_text(json.dumps(report,indent=2))
        del model,dense,sparse
    np.savez_compressed(args.out/"inputs.npz",tokens=feats,train_title=train_title,test_title=test_title,vocab=vocab)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--basis",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=1800)
    p.add_argument("--batch",type=int,default=512)
    train(p.parse_args())
