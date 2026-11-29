"""Measure how many disjoint donor playlists contain each candidate and multiple seeds."""

import numpy as np
from scipy import sparse


class PlaylistSupport:
    def __init__(self, ptr, songs, excluded):
        n = len(ptr) - 1
        keep = np.ones(n, dtype=bool)
        keep[excluded] = False
        rows = sparse.csr_matrix(
            (np.ones(len(songs), np.int8), songs, ptr),
            shape=(n, int(songs.max()) + 1),
        )[keep]
        rows.sum_duplicates()
        tables = rows.tocsc()
        tables.sort_indices()
        self.ptr = tables.indptr
        self.pl = tables.indices
        count = keep.sum()
        self.matches = np.zeros(count, np.int16)
        self.weight = np.zeros(count, np.float32)

    def get(self, seed, tracks):
        return support_features(
            self.ptr, self.pl, self.matches, self.weight, np.unique(seed), tracks
        )


def support_features(ptr, pl, counts, weight, seeds, items):
    donors_at_depth = np.zeros(5, np.int32)
    for s in seeds:
        if s < 0 or s + 1 >= len(ptr):
            continue
        lo, hi = ptr[s], ptr[s + 1]
        seed_weight = 1.0 / np.sqrt(hi - lo + 3.0)
        ds = pl[lo:hi]
        counts[ds] += 1
        donors_at_depth += np.bincount(counts[ds], minlength=5)[:5].astype(np.int32)
        weight[ds] += seed_weight
    out = np.zeros((len(items), 12), np.float32)
    total = len(counts)
    for j, item in enumerate(items):
        if item < 0 or item + 1 >= len(ptr):
            continue
        lo, hi = ptr[item], ptr[item + 1]
        freq = hi - lo
        ds = pl[lo:hi]
        overlap = counts[ds]
        at_depth = np.cumsum(np.bincount(overlap, minlength=5)[::-1])[::-1]
        max_hits = overlap.max(initial=0)
        weighted_votes = weight[ds].sum(dtype=np.float64)
        out[j, 0] = np.log1p(freq)
        out[j, 1] = max_hits
        out[j, 2] = np.log1p(weighted_votes)
        out[j, 3] = weighted_votes / np.sqrt(freq + 4)
        for k in range(1, 5):
            out[j, 2 + 2 * k] = np.log1p(at_depth[k])
            # Empirical co-membership probability shrunk toward the frequency
            # for this track in the donor population, then expressed as lift.
            marginal = (freq + 1) / (total + 2)
            posterior = (at_depth[k] + 20 * marginal) / (donors_at_depth[k] + 20)
            out[j, 3 + 2 * k] = np.log(posterior / marginal)
    for s in seeds:
        if 0 <= s and s + 1 < len(ptr):
            ds = pl[ptr[s] : ptr[s + 1]]
            counts[ds] = 0
            weight[ds] = 0
    return out
