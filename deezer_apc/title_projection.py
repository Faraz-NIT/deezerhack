"""Learn collaborative retrieval vectors from words and character fragments in playlist titles."""

import time

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.utils.sparsefuncs_fast import inplace_csr_row_normalize_l2

from .data import canonical_title
from .retrieval import highest
from .title_ensemble import FILLER, multilingual_title


FEATURE_NAMES = ("title_projected_cosine", "title_projected_joint_cosine", "title_projection_strength")


def terms(title):
    original = canonical_title(title[:160]).split()[:16]
    mapped = multilingual_title(" ".join(original)).split()
    features = {}
    for word, alias in zip(original, mapped):
        if len(word) > 1 and word not in FILLER:
            features[f"word:{word}"] = 2.2
            if alias != word:
                features[f"word:{alias}"] = 1.45
            wrapped = f"^{word}$"
            for length in (3, 4):
                for start in range(len(wrapped) - length + 1):
                    features[f"char:{wrapped[start:start + length]}"] = 0.48
    for left, right in zip(original, original[1:]):
        if not (left in FILLER and right in FILLER):
            features[f"phrase:{left} {right}"] = 2.4
    return features


def unit(vector):
    return vector / max(float(np.linalg.norm(vector)), 1e-8)


def ridge_fit(design, targets, ridge, iterations):
    transposed = design.T.tocsr()
    inverse_diagonal = 1 / (np.asarray(design.power(2).sum(axis=0)).ravel() + ridge)
    residual = transposed @ targets
    coefficients = np.zeros_like(residual)
    direction = residual * inverse_diagonal[:, None]
    energy = np.einsum("ij,ij->j", residual, direction)
    for _ in range(iterations):
        moved = transposed @ (design @ direction)
        moved += ridge * direction
        scale = energy / np.maximum(np.einsum("ij,ij->j", direction, moved), 1e-12)
        coefficients += scale * direction
        residual -= scale * moved
        preconditioned = residual * inverse_diagonal[:, None]
        next_energy = np.einsum("ij,ij->j", residual, preconditioned)
        direction *= next_energy / np.maximum(energy, 1e-12)
        direction += preconditioned
        energy = next_energy
    return coefficients


class TitleProjection:
    feature_names = FEATURE_NAMES

    def __init__(self, retriever, max_playlists=200_000, iterations=8, ridge=1.8):
        if min(max_playlists, iterations, ridge) <= 0:
            raise ValueError("Title projection needs positive training sizes and ridge regularization.")
        self.retriever = retriever
        self.embedding = retriever.catalog.collaborative
        if self.embedding is None or retriever.ann is None:
            raise ValueError("Title projection needs the collaborative track vectors and ANN index.")
        self.dimensions = self.embedding.vectors.shape[1]
        self.hasher = FeatureHasher(n_features=65_536, input_type="dict", dtype=np.float32)
        self.idf = np.ones(self.hasher.n_features, np.float32)
        self.center = np.zeros(self.dimensions, np.float32)
        self.coefficients = None
        self.prepared = {}
        self.fit(max_playlists, iterations, ridge)

    def centroids(self, rows):
        matrix = self.retriever.matrix
        output = np.zeros((len(rows), self.dimensions), np.float32)
        for start in range(0, len(rows), 1024):
            stop = min(len(rows), start + 1024)
            sampled = np.full((stop - start, 48), -1, dtype=np.int32)
            for i, row in enumerate(rows[start:stop]):
                lo, hi = matrix.indptr[row:row + 2]
                ids = matrix.indices[lo:hi]
                ids = ids[self.embedding.magnitude[ids] > 0]
                if len(ids) > sampled.shape[1]:
                    ids = ids[np.arange(sampled.shape[1], dtype=np.int64) * len(ids) // sampled.shape[1]]
                sampled[i, :len(ids)] = ids
            indices = sampled.clip(min=0)
            weights = (self.retriever.frequency[indices] + 10).astype(np.float32) ** -0.13
            weights[sampled < 0] = 0
            vector = np.einsum("ijk,ij->ik", self.embedding.vectors[indices], weights)
            vector /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
            norm = np.linalg.norm(vector, axis=1, keepdims=True)
            output[start:stop] = vector * (np.clip(2.5 * norm, 0.55, 1.0) / np.maximum(norm, 1e-8))
        return output

    def fit(self, max_playlists, iterations, ridge):
        started = time.monotonic()
        title_index = self.retriever.title_index
        names = tuple(title_index.ids)
        titled = title_index.offsets[len(names)]
        if not titled:
            return
        rng = np.random.default_rng(2033)
        positions = np.sort(rng.choice(titled, min(titled, max_playlists), replace=False))
        groups = np.searchsorted(title_index.offsets, positions, side="right") - 1
        targets = self.centroids(title_index.rows[positions])
        eligible = targets.any(axis=1)
        if not eligible.any():
            return
        groups, targets = groups[eligible], targets[eligible]
        design = self.hasher.transform(terms(names[group]) for group in groups)
        design.eliminate_zeros()
        eligible = np.diff(design.indptr) > 0
        if not eligible.any():
            return
        groups, targets, design = groups[eligible], targets[eligible], design[eligible]
        document_frequency = np.bincount(design.indices, minlength=design.shape[1])
        self.idf = np.clip((np.log1p(len(groups) / np.maximum(document_frequency, 1)) / 3) ** 0.40,
                           0.50, 1.65).astype(np.float32)
        design.data *= self.idf[design.indices]
        inplace_csr_row_normalize_l2(design)
        counts = title_index.offsets[groups + 1] - title_index.offsets[groups]
        scale = np.clip((1.0 + counts / 20.0) ** -0.14, 0.38, 1.0).astype(np.float32)
        self.center = np.average(targets, axis=0, weights=scale ** 2)
        targets -= self.center
        targets *= scale[:, None]
        design.data *= np.repeat(scale, np.diff(design.indptr))
        print(f"Fitting title projection on {len(groups):,} titled background playlists", flush=True)
        self.coefficients = ridge_fit(design, targets, np.float32(ridge), iterations)
        print(f"Title projection fitted in {time.monotonic() - started:.1f}s", flush=True)

    def representations(self, queries):
        names = list(dict.fromkeys(query.title for query in queries if query.title))
        if self.coefficients is None or not names:
            return {}
        design = self.hasher.transform(map(terms, names))
        design.data *= self.idf[design.indices]
        inplace_csr_row_normalize_l2(design)
        estimates = dict(zip(names, design @ self.coefficients, strict=True))
        results = {}
        for query in queries:
            if not query.title:
                continue
            projected = estimates[query.title]
            strength = float(np.linalg.norm(projected))
            if strength < 0.012:
                continue
            title = unit(projected + np.float32(0.20 * min(strength, 0.4)) * self.center)
            joint = np.zeros_like(title)
            seeds = query.seeds[self.embedding.magnitude[query.seeds] > 0]
            if len(seeds):
                profile = unit(self.embedding.vectors[seeds].sum(axis=0))
                agreement = max(0.0, float(profile @ title))
                influence = (0.48 if len(seeds) == 1 else 0.34) * (0.65 + 0.35 * agreement)
                influence *= min(strength / 0.20, 1.0)
                joint = unit((1 - influence) * profile + influence * title)
            results[query.id] = (title, joint, strength)
        return results

    def search(self, profiles, limit):
        if not len(profiles):
            return np.empty((0, limit), dtype=np.int32)
        blocks = []
        for start in range(0, len(profiles), 256):
            _, ids = self.retriever.ann.search(np.asarray(profiles[start:start + 256], dtype=np.float32), limit)
            blocks.append(ids.astype(np.int32, copy=False))
        return np.concatenate(blocks)

    def prepare(self, queries):
        queries = tuple(queries)
        self.prepared = dict.fromkeys(query.id for query in queries)
        self.prepared.update(self.search_queries(queries))

    def search_queries(self, queries):
        profiles = self.representations(queries)
        title_ids = self.search([title for title, _, _ in profiles.values()], 430)
        joint_ids = self.search([joint for _, joint, _ in profiles.values() if joint.any()], 480)
        results, joint_row = {}, 0
        for row, (key, (title, joint, strength)) in enumerate(profiles.items()):
            ids = title_ids[row]
            if joint.any():
                ids = np.union1d(ids, joint_ids[joint_row])
                joint_row += 1
            results[key] = (ids[ids >= 0], title, joint, strength)
        return results

    def score(self, query, title_matches=None):
        state = self.prepared.get(query.id)
        if query.title and query.id not in self.prepared:
            state = self.search_queries([query]).get(query.id)
        if state is None:
            empty = np.zeros(self.dimensions, dtype=np.float32)
            return np.empty(0, dtype=np.int32), empty, empty, 0.0
        ids, title, joint, strength = state
        return ids[~np.isin(ids, query.seeds)], title, joint, strength

    def proposals(self, tracks, title, joint, strength, limit=500):
        if not len(tracks):
            return tracks
        values = self.features(tracks, tracks, title, joint, strength)
        scores = np.maximum(values[:, 0], values[:, 1]) if joint.any() else values[:, 0]
        active = scores > 0
        return highest(tracks[active], scores[active], limit)[0]

    def features(self, ids, tracks, title, joint, strength):
        result = np.zeros((len(ids), len(FEATURE_NAMES)), dtype=np.float32)
        if strength:
            vectors = self.embedding.vectors[ids]
            result[:, 0] = np.einsum("ij,j->i", vectors, title)
            if joint.any():
                result[:, 1] = np.einsum("ij,j->i", vectors, joint)
            result[:, 2] = strength
        return result
