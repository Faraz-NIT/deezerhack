"""Use exact seed covariance and bounded local cross-cooccurrences for continuation."""

import numpy as np
from scipy.sparse import csc_matrix

from .boosted_retrieval import PatternKNN
from .retrieval import highest, spaced_sample


class LocalGramNeighbors(PatternKNN):
    feature_names = ("gram_ridge_vote", "gram_ridge_forward", "gram_context_consensus")
    symmetric_fanout = 96
    forward_fanout = 40

    def __init__(self, retriever, max_rows=2304, ridge=0.40):
        if max_rows < 1 or ridge <= 0:
            raise ValueError("Local Gram retrieval requires positive neighborhood and ridge sizes.")
        self.retriever = retriever
        self.max_rows = max_rows
        self.ridge = ridge
        self.row_weight = (retriever.lengths + 12).astype(np.float32) ** -0.42

    def covariance(self, seeds):
        """Compute the exact seed Gram from uncapped weighted playlist postings."""
        transpose = self.retriever.transposed
        starts = transpose.indptr[seeds]
        ends = transpose.indptr[seeds + 1]
        sizes = ends - starts
        present = sizes > 0
        if not present.any():
            return None

        postings = [transpose.indices[lo:hi] for lo, hi in zip(starts[present], ends[present], strict=True)]
        positions = [transpose.data[lo:hi] for lo, hi in zip(starts[present], ends[present], strict=True)]
        rows, inverse = np.unique(np.concatenate(postings), return_inverse=True)
        weight = np.sqrt(self.row_weight[rows])
        pointers = np.r_[0, np.cumsum(sizes[present], dtype=np.int64)]
        columns = csc_matrix((weight[inverse], inverse, pointers), shape=(len(rows), int(present.sum())))
        gram = (columns.T @ columns).toarray()
        return rows, inverse, np.concatenate(positions), present, weight, columns, gram

    def sample_rows(self, evidence, overlap):
        candidates = np.arange(len(evidence), dtype=np.int32)
        if len(candidates) <= self.max_rows:
            return candidates, np.ones(len(candidates), dtype=np.float32)

        leading = 2 * self.max_rows // 3
        priority = np.abs(evidence) * (1 + 0.22 * (overlap - 1))
        best = highest(candidates, priority, leading)[0] if leading else candidates[:0]
        remaining = np.setdiff1d(candidates, best, assume_unique=True)
        sample = spaced_sample(remaining, self.max_rows - leading)
        correction = min(8.0, len(remaining) / len(sample))
        return np.r_[best, sample], np.r_[np.ones(len(best), np.float32), np.full(len(sample), correction, np.float32)]

    def track_positions(self, rows, fanout, anchor=None):
        graph = self.retriever.matrix
        lengths = self.retriever.lengths[rows]
        if anchor is None:
            widths = np.minimum(fanout, lengths)
        else:
            widths = np.clip(lengths - anchor, 0, fanout)
        owner = np.repeat(np.arange(len(rows), dtype=np.int32), widths)
        within = np.arange(widths.sum()) - np.repeat(np.cumsum(widths) - widths, widths)
        if anchor is None:
            position = 1 + within * lengths[owner] // widths[owner]
        else:
            position = 1 + anchor[owner] + within

        base = graph.indptr[rows]
        offset = base[owner] + position - 1
        if not np.array_equal(graph.data[offset], position):
            # The CSR data records original positions even if a sparse operation reordered indices.
            bounds = np.r_[0, np.cumsum(widths)]
            for local in np.flatnonzero(widths):
                lo, hi = base[local], graph.indptr[rows[local] + 1]
                requested = slice(bounds[local], bounds[local + 1])
                order = np.argsort(graph.data[lo:hi], kind="stable")
                offset[requested] = lo + order[position[requested] - 1]
            if not np.array_equal(graph.data[offset], position):
                raise ValueError("Local Gram retrieval requires a positional playlist graph.")

        return graph.indices[offset], owner, position, widths

    def score(self, query, title_matches=None):
        empty = np.empty(0, np.int32), np.empty((0, len(self.feature_names)), np.float32)
        if not len(query.seeds):
            return empty
        ordered = query.scenario != "title_random_25"
        unique = np.unique(query.seeds, return_index=True)[1]
        seeds = query.seeds[np.sort(unique)] if ordered else np.sort(query.seeds[unique])
        context = self.covariance(seeds)
        if context is None:
            return empty
        rows, inverse, positions, present, row_scale, columns, gram = context
        marginal = np.sqrt(np.maximum(gram.diagonal(), 1e-8))
        gram /= marginal[:, None] * marginal
        gram.flat[::len(gram) + 1] += self.ridge

        frequency = self.retriever.frequency[seeds[present]]
        rarity = np.log1p(len(self.retriever.lengths) / (frequency + 16))
        prompt = 0.80 + 0.20 * rarity / max(float(rarity.max()), 1e-8)
        if ordered:
            prompt *= np.linspace(0.90, 1.10, len(seeds))[present]
        beta = np.linalg.solve(gram, prompt).astype(np.float32) / marginal
        evidence = (columns @ beta) * row_scale
        overlap = np.bincount(inverse, minlength=len(rows))
        chosen, correction = self.sample_rows(evidence, overlap)
        weights = evidence[chosen] * correction
        selected = rows[chosen]
        ids, owner, _, widths = self.track_positions(selected, self.symmetric_fanout)
        expanded = np.minimum(self.retriever.lengths[selected] / widths, 4.0)
        symmetric = weights[owner] * expanded[owner]
        consensus = np.maximum(symmetric, 0) * np.maximum(0, overlap[chosen][owner] - 1)

        forward_ids, forward = ids[:0], symmetric[:0]
        if ordered:
            anchor = np.zeros(len(rows), dtype=np.int32)
            np.maximum.at(anchor, inverse, positions.astype(np.int32, copy=False))
            anchor = anchor[chosen]
            forward_ids, owner, position, _ = self.track_positions(selected, self.forward_fanout, anchor)
            forward = weights[owner] / (1 + (position - anchor[owner]) / 10) ** 0.75

        tracks, groups = np.unique(np.r_[ids, forward_ids], return_inverse=True)
        symmetric_groups, forward_groups = np.split(groups, [len(ids)])
        sums = (
            np.bincount(symmetric_groups, weights=symmetric, minlength=len(tracks)),
            np.bincount(forward_groups, weights=forward, minlength=len(tracks)),
            np.bincount(symmetric_groups, weights=consensus, minlength=len(tracks)),
        )
        scores = np.column_stack(sums)
        scores /= (self.retriever.frequency[tracks, None] + 8) ** np.array([0.29, 0.17, 0.23])
        novel = ~np.isin(tracks, seeds)
        return tracks[novel], scores[novel].astype(np.float32)

    @staticmethod
    def proposals(track_ids, scores, limit=650):
        if not len(track_ids):
            return track_ids
        positive = np.maximum(scores, 0.0)
        normalized = positive / np.maximum(positive.max(axis=0), 1e-9)
        weights = np.array([1.0, 0.78, 0.48], dtype=np.float32)
        ranked = normalized @ weights + 0.30 * normalized.max(axis=1)
        eligible = ranked > 0
        return highest(track_ids[eligible], ranked[eligible], limit)[0]
