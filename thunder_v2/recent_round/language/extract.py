"""Export compact text language tags from catalog shards and verify their ordering."""

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq

from lid import Detector


EXPECTED = "73c8fa8ba8cfd2b080e9c9afee24714d40550aaf38e379b0993795becf4e69e3"
CAP = 8249131


def extract(args):
    parts = sorted(args.tracks.glob("*.parquet"))
    if not parts:
        raise FileNotFoundError(args.tracks)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    lid = Detector()
    checked = lru_cache(maxsize=20000)(lid.classify)
    examples = {
        "en": "I will be there when you come back because I want to be with you.",
        "fr": "Je suis dans la rue avec toi et je sais que nous avons encore du temps.",
        "es": "Quiero estar contigo porque tengo todo lo que quiero cuando estás aquí.",
        "pt": "Eu não sei se você ainda está aqui porque meu coração quer você.",
        "de": "Ich weiß dass du heute nicht bei mir bist und ich will dich wieder sehen.",
    }
    smoke = {lang: checked(doc)[0] for lang, doc in examples.items()}
    assert all(k == v for k, v in smoke.items()), smoke
    codes = {"": 0}
    ident = np.zeros(CAP, np.uint8)
    trust = np.zeros(CAP, np.uint8)
    h = hashlib.sha256()
    counts = Counter()
    offset = total = 0
    start = monotonic()
    for part in parts:
        for batch in pq.ParquetFile(part).iter_batches(
            batch_size=8192, columns=["song_id", "lyrics_extract"]
        ):
            ids, text = batch.column(0).to_pylist(), batch.column(1).to_pylist()
            h.update(("\n".join(ids) + "\n").encode())
            for j, src in enumerate(text):
                if src:
                    total += 1
                    lang, conf = checked(src)
                    if lang:
                        c = codes.setdefault(lang, len(codes))
                        if c >= 255:
                            raise ValueError("Language vocabulary exceeds one byte")
                        ident[offset + j] = c
                        trust[offset + j] = conf
                        counts[lang] += 1
            offset += len(batch)
        print(
            part.name,
            offset,
            sum(counts.values()),
            round(monotonic() - start, 1),
            flush=True,
        )
    assert offset == CAP and h.hexdigest() == EXPECTED, (offset, h.hexdigest())
    codebook = np.array(list(codes), dtype="U48")
    np.savez_compressed(
        out / "lyric_language.npz",
        tag=ident,
        confidence=trust,
        codes=codebook,
        catalog_hash=EXPECTED,
    )
    meta = dict(
        rows=offset,
        nonempty=total,
        labeled=int((ident > 0).sum()),
        counts=counts,
        detector=lid.name,
        catalog_hash=h.hexdigest(),
        examples=smoke,
        seconds=monotonic() - start,
    )
    (out / "extraction.json").write_text(json.dumps(meta, indent=2))
    print(meta, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tracks", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    extract(p.parse_args())
