"""Learn text-language associations from donor titles and their songs."""

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse

from lid import Detector


CAP = 8249131
HASH = "73c8fa8ba8cfd2b080e9c9afee24714d40550aaf38e379b0993795becf4e69e3"


def main(args):
    proc = args.root / "proc"
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    # Verify catalog order from the metadata segment of the canonical track dictionary.
    digest = hashlib.sha256()
    n = 0
    for batch in pq.ParquetFile(proc / "track_ids.parquet").iter_batches(
        columns=["song_id"], batch_size=32768
    ):
        v = batch.column(0).slice(0, min(len(batch), CAP - n)).to_pylist()
        digest.update(("\n".join(v) + "\n").encode())
        n += len(v)
        if n == CAP:
            break
    assert n == CAP and digest.hexdigest() == HASH, (n, digest.hexdigest())
    with np.load(proc / "holdout.npz") as z:
        aliases = z["pl"]
    titles = pq.read_table(proc / "train_meta.parquet", columns=["title"])[
        "title"
    ].to_pylist()
    valid = np.ones(len(titles), bool)
    valid[aliases] = False
    detector = Detector()
    classify = lru_cache(maxsize=60000)(lambda s: detector.classify(s, title=True))
    donor = []
    langs = []
    weight = []
    vocab = {"": 0}
    tcount = Counter()
    for j in np.flatnonzero(valid):
        name = titles[j]
        lang, c = classify(name)
        if not lang:
            continue
        donor.append(int(j))
        langs.append(vocab.setdefault(lang, len(vocab)))
        weight.append(c * 0.01)
        tcount[name] += 1
    donor = np.asarray(donor)
    langs = np.asarray(langs)
    if len(donor) < 500:
        raise ValueError(f"Insufficient language-tagged donors: {len(donor)}")
    assert not np.intersect1d(donor, aliases).size
    # Limit the impact of a single frequent literal title.
    weight = np.asarray(
        [
            w / (1 + 0.15 * np.log1p(tcount[titles[j]]))
            for w, j in zip(weight, donor, strict=True)
        ],
        np.float32,
    )
    ptr = np.load(proc / "train_indptr.npy", mmap_mode="r")
    idx = np.load(proc / "train_indices.npy", mmap_mode="r")
    x = sparse.csr_matrix(
        (np.ones(len(idx), np.uint8), idx, ptr), shape=(len(titles), int(idx.max()) + 1)
    )[donor, :CAP]
    x.sum_duplicates()
    x.data.fill(1)
    K = len(vocab)
    anchor = sparse.coo_matrix(
        (weight, (langs, np.arange(len(donor)))), shape=(K, len(donor))
    ).tocsr()
    score = (anchor @ x).tocoo()
    total = np.bincount(score.col, weights=score.data, minlength=CAP)
    support = np.bincount(x.indices, minlength=CAP)
    best = np.zeros(CAP, np.float32)
    np.maximum.at(best, score.col, score.data)
    ratio = np.zeros(CAP, np.float32)
    good = total > 0
    ratio[good] = best[good] / total[good]
    tag = np.zeros(CAP, np.uint8)
    confidence = np.zeros(CAP, np.uint8)
    accept = (
        (support[score.col] >= 3)
        & (ratio[score.col] >= 0.75)
        & (score.data == best[score.col])
    )
    tracks = score.col[accept]
    tag[tracks] = score.row[accept]
    confidence[tracks] = np.rint(
        100 * ratio[tracks] * support[tracks] / (support[tracks] + 1)
    ).astype(np.uint8)
    labs = list(vocab)
    np.savez_compressed(
        out / "donor_language.npz",
        tag=tag,
        confidence=confidence,
        codes=np.array(labs, dtype="U48"),
        catalog_hash=HASH,
        origin="donor_playlist_title_language",
    )
    report = dict(
        detector=detector.name,
        origin="donor_playlist_title_language",
        holdout_excluded=len(aliases),
        donor_pool=int(valid.sum()),
        tagged_donors=len(donor),
        distinct_tagged_titles=len(tcount),
        labeled_catalog=int((tag > 0).sum()),
        catalog_hash=HASH,
        donor_languages={code: int((langs == vocab[code]).sum()) for code in labs[1:]},
        track_languages={code: int((tag == vocab[code]).sum()) for code in labs[1:]},
    )
    (out / "donor_extraction.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())
