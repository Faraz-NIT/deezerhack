"""Add leave-one-out collaborative features from a ranker's leading candidates."""

import numpy as np


FEATURE_NAMES = (
    "feedback_top5_cosine", "feedback_top20_cosine", "feedback_nearest_cosine",
    "feedback_distinct_artist_cosine", "feedback_top5_cohesion", "feedback_top20_cohesion",
)


def feedback_contexts(ids, reference, supported, seeds):
    eligible = np.flatnonzero(np.isfinite(reference) & ~np.isin(ids, seeds))
    order = eligible[np.lexsort((ids[eligible], -reference[eligible]))]
    _, first = np.unique(ids[order], return_index=True)
    order = order[np.sort(first)][:50]
    if len(order) < 2:
        return np.empty(0, np.intp), np.empty(0, np.float32)
    span = float(reference[order[0]] - reference[order[-1]])
    if span <= 1e-8:
        return np.empty(0, np.intp), np.empty(0, np.float32)

    available = np.flatnonzero(supported[order])[:20]
    positions = order[available]
    confidence = (reference[positions] - reference[order[-1]]) / span
    weights = (0.40 + 0.60 * confidence) / np.sqrt(available + 1)
    return positions, weights.astype(np.float32)


def centroid_features(candidates, context, similarities, excluded, weights):
    center = weights @ context
    candidate_norm2 = np.einsum("ij,ij->i", candidates, candidates)
    dot = similarities @ weights
    own_weight = excluded @ weights
    remaining_weight = weights.sum() - own_weight
    center_norm2 = (center @ center) - 2 * own_weight * dot + own_weight ** 2 * candidate_norm2
    center_norm = np.sqrt(np.maximum(center_norm2, 0))
    denominator = center_norm * np.sqrt(candidate_norm2)
    valid = (remaining_weight > 1e-8) & (denominator > 1e-8)
    cosine = np.divide(dot - own_weight * candidate_norm2, denominator,
                       out=np.zeros_like(dot), where=valid)
    coherent = valid & ((len(weights) - excluded.sum(axis=1)) > 1)
    cohesion = np.divide(center_norm, remaining_weight, out=np.zeros_like(dot), where=coherent)
    return np.clip(cosine, -1, 1), np.clip(cohesion, 0, 1)


def nearest(similarities, excluded):
    values = np.where(excluded, -np.inf, similarities).max(axis=1)
    return np.where(np.isfinite(values), values, 0)


def feedback_features(retriever, query, ids, reference):
    """Return per-candidate feedback using seed IDs and prior scores only."""
    results = np.zeros((len(ids), len(FEATURE_NAMES)), dtype=np.float32)
    embedding = retriever.catalog.collaborative
    if embedding is None or not len(ids):
        return results
    reference = np.asarray(reference)
    if reference.shape != (len(ids),):
        raise ValueError("Feedback scores must align with candidate IDs.")

    supported = (ids >= 0) & (ids < len(embedding.magnitude))
    supported[supported] = embedding.magnitude[ids[supported]] > 0
    positions, weights = feedback_contexts(ids, reference, supported, query.seeds)
    if not len(positions):
        return results

    active_ids, context_ids = ids[supported], ids[positions]
    candidates, context = embedding.vectors[active_ids], embedding.vectors[context_ids]
    similarities = candidates @ context.T
    own_track = active_ids[:, None] == context_ids
    candidate_artists = retriever.catalog.artist[active_ids, None]
    shared_artist = (candidate_artists != 0) & (candidate_artists == retriever.catalog.artist[context_ids])
    top5, cohesion5 = centroid_features(candidates, context[:5], similarities[:, :5], own_track[:, :5], weights[:5])
    top20, cohesion20 = centroid_features(candidates, context, similarities, own_track, weights)
    results[supported] = np.column_stack((top5, top20, nearest(similarities, own_track),
                                          nearest(similarities, own_track | shared_artist), cohesion5, cohesion20))
    return results
