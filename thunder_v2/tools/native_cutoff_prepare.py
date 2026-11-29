"""Extend the 24k OOF candidate store with 12k distinct training playlists."""

import json
from pathlib import Path

import numpy as np

from select_ranker_library import CatalogJoinedStore
from train_harmonic_lambdamart import FIT_WINDOWS
from train_tabm_interest import Anchor, training_slates


BASE = Path("/dev/shm/deezer_arch_numemb_train")
WORK = Path("/dev/shm/deezer_native_cutoff_pairs")
EXTRA = WORK / "extra"
ROOT = Path.home() / "dz"
WIDTH = 160
LIMIT = 8_249_131


def main():
    seen = np.load(BASE / "rows.npy")
    pool = np.concatenate([np.arange(a, b) for a, b in FIT_WINDOWS])
    available = np.setdiff1d(pool, seen)
    rows = np.sort(
        np.random.default_rng(845107).choice(available, 12_000, replace=False)
    )
    if len(np.unique(np.r_[seen, rows])) != 36_000:
        raise ValueError("Repeated or missing training query")
    EXTRA.mkdir(exist_ok=True, parents=True)
    store = CatalogJoinedStore(ROOT, LIMIT)
    data, _ = training_slates(store, Anchor(ROOT, 2), rows, WIDTH)
    for name, values in zip(
        ("numeric", "labels", "anchor", "weights"), data, strict=True
    ):
        np.save(EXTRA / (name + ".npy"), values)
    np.save(EXTRA / "rows.npy", rows)
    (EXTRA / "ready.json").write_text(
        json.dumps({"distinct": 36_000, "new": len(rows), "seed": 845107})
    )


if __name__ == "__main__":
    main()
