import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits


CONFIDENCE = 18.0


class LatentPlaylists:
    def __init__(self, matrix, frequency, threads, factors, iterations, seed):
        from implicit.cpu.als import AlternatingLeastSquares

        self.track_ids = np.flatnonzero(frequency).astype(np.int32)
        self.lookup = np.full(matrix.shape[1], -1, dtype=np.int32)
        self.lookup[self.track_ids] = np.arange(len(self.track_ids), dtype=np.int32)
        feedback = sparse.csr_matrix((np.full(matrix.nnz, CONFIDENCE, dtype=np.float32),
                                      self.lookup[matrix.indices], matrix.indptr),
                                     shape=(matrix.shape[0], len(self.track_ids)))
        print(f"Fitting weighted matrix factorization with {len(self.track_ids):,} tracks and {factors} factors", flush=True)

        def progress(iteration, elapsed, _loss):
            print(f"Matrix factorization iteration {iteration + 1}/{iterations} ({elapsed:.1f}s)", flush=True)

        with threadpool_limits(limits=1, user_api="blas"):
            self.model = AlternatingLeastSquares(factors=factors, regularization=0.12,
                                                 iterations=iterations, num_threads=threads, random_state=seed)
            self.model.fit(feedback, show_progress=False, callback=progress)

    def seed_profiles(self, queries):
        rows = [self.lookup[query.seeds] for query in queries]
        rows = [row[row >= 0] for row in rows]
        items = np.concatenate(rows)
        offsets = np.r_[0, np.cumsum([len(row) for row in rows], dtype=np.int32)]
        feedback = sparse.csr_matrix((np.full(len(items), CONFIDENCE, np.float32), items, offsets),
                                     shape=(len(queries), len(self.track_ids)))
        with threadpool_limits(limits=1, user_api="blas"):
            return self.model.recalculate_user(np.arange(len(queries)), feedback)

    def title_profiles(self, queries, title_index, matches):
        profiles = {}
        for title, neighbors in matches.items():
            vector = np.zeros(self.model.factors, np.float32)
            total = 0.0
            for index, similarity in neighbors:
                playlists = title_index.postings(index)
                limit = min(len(playlists), 180 if similarity > 1 else 24)
                if not limit:
                    continue
                sample = playlists[np.arange(limit, dtype=np.int64) * len(playlists) // limit]
                weight = similarity ** 4 / (limit + 5) ** 0.55
                vector += weight * self.model.user_factors[sample].sum(axis=0)
                total += limit * weight
            if total:
                profiles[title] = vector / total
        empty = np.zeros(self.model.factors, np.float32)
        return np.stack([profiles.get(query.title, empty) for query in queries])

    def scores(self, ids, playlist_factors):
        rows = self.lookup[ids]
        features = np.zeros((len(ids), len(playlist_factors)), dtype=np.float32)
        valid = rows >= 0
        features[valid] = self.model.item_factors[rows[valid]] @ playlist_factors.T
        return features
