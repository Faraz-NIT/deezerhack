"""Fit latent lyric features on catalog metadata and export only shortlist vectors."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pyarrow.parquet as pq
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def batches(parts, columns):
    offset = 0
    for path in parts:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=columns):
            yield offset, batch
            offset += batch.num_rows


def main(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    parts = sorted((args.dataset / "tracks").glob("*.parquet"))
    with np.load(args.scope, allow_pickle=False) as data:
        wanted = data["ids"]
        expected, limit = data["catalog_hash"].item(), data["cap"].item()
    if not parts or np.any(np.diff(wanted) <= 0) or wanted[0] < 0 or wanted[-1] >= limit:
        raise ValueError("Invalid catalog or shortlist")
    digest = hashlib.sha256()
    documents = []
    rng = np.random.default_rng(88611)
    for offset, batch in batches(parts, ["song_id", "lyrics_extract"]):
        identifiers = batch.column(0).to_pylist()
        digest.update(("\n".join(identifiers) + "\n").encode())
        chosen = np.flatnonzero(rng.random(len(batch)) < .030)
        for text in batch.column(1).take(chosen).to_pylist():
            if text and len(text.strip()) > 35:
                documents.append(text[:1536])
    if offset + len(batch) != limit or digest.hexdigest() != expected:
        raise ValueError("Raw track order differs from Thunder's metadata catalog")
    vectorizer = TfidfVectorizer(min_df=5, max_features=32_768, sublinear_tf=True, dtype=np.float32)
    x = vectorizer.fit_transform(documents)
    svd = TruncatedSVD(n_components=48, n_iter=6, random_state=88612)
    svd.fit(x)
    print(f"Fit {len(documents):,} catalog lyric excerpts and {x.shape[1]:,} unigram features", flush=True)
    joblib.dump((vectorizer, svd), out / "text_encoder.joblib", compress=3)
    # Whitening tempers the most frequent directions. Each vector has unit norm before quantization.
    gain = np.maximum(svd.singular_values_, 1e-6) ** -.5
    emb = np.zeros((len(wanted), len(gain)), np.int8)
    for start, batch in batches(parts, ["lyrics_extract"]):
        lo, hi = np.searchsorted(wanted, [start, start+len(batch)])
        if lo == hi:
            continue
        text = batch.column(0).take(wanted[lo:hi]-start).to_pylist()
        valid = [i for i, doc in enumerate(text) if doc and len(doc.strip()) > 35]
        if valid:
            v = svd.transform(vectorizer.transform([text[i][:1536] for i in valid]))
            norm = normalize(v * gain)
            emb[lo+np.asarray(valid)] = np.rint(127*norm).astype(np.int8)
    nz = np.any(emb, axis=1)
    np.savez_compressed(out/"lyric_topics.npz", ids=wanted[nz], vectors=emb[nz], catalog_hash=expected, cap=limit)
    metrics = dict(catalog_hash=expected, metadata_rows=limit, source_shards=len(parts),
                   shortlisted=len(wanted), embedded=int(nz.sum()), sampled_documents=len(documents),
                   vocabulary=x.shape[1], dimensions=len(gain), explained_variance=float(svd.explained_variance_ratio_.sum()))
    (out/"extraction.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--scope", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
