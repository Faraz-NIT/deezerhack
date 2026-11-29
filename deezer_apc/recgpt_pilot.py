"""Compare pretrained RecGPT and text similarity on a fixed holdout sample."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import torch

from .__main__ import evaluate, model_scores, normalize
from .data import batches, load_catalog, load_training, paths
from .ensemble import WorkflowRows
from .fm_transformer import TransformerSource, train
from .retrieval import Retriever
from .transformer_ensemble import build_transformer


def sample_validation(validation, size, seed):
    groups = defaultdict(list)
    for idx, query in enumerate(validation):
        groups[query.scenario].append(idx)
    rng = np.random.default_rng(seed)
    desired = np.array([len(group) for group in groups.values()]) * (size / len(validation))
    quotas = desired.astype(int)
    quotas[np.argsort(quotas - desired)[:size - quotas.sum()]] += 1
    chosen = [idx for indices, quota in zip(groups.values(), quotas, strict=True)
              for idx in rng.choice(indices, quota, replace=False)]
    return [validation[idx] for idx in sorted(chosen)]


def read_track_texts(dataset, catalog_ids, wanted):
    fields = ("song_id", "song_title", "artist_name", "album_title")
    remaining = {catalog_ids[idx]: idx for idx in wanted}
    texts = {}
    for batch in batches(paths(dataset, "tracks"), fields):
        matches = [(row, remaining.pop(song)) for row, song in enumerate(batch[fields[0]].to_pylist())
                   if song in remaining]
        for row, idx in matches:
            parts = [f"{label}: {batch[field][row].as_py()}" for label, field in
                     zip(("Title", "Artist", "Album"), fields[1:], strict=True) if batch[field][row].is_valid]
            if parts:
                texts[idx] = ". ".join(parts)
        if not remaining:
            break
    return texts


def order_scores(length, head, tail, values):
    order = np.lexsort((np.arange(len(head)), -values))
    scores = np.empty(length, dtype=np.float32)
    scores[np.r_[head[order], tail]] = np.arange(length, 0, -1)
    return scores


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str((args.assets / "deps").resolve()))
    from .recgpt import RecGPT

    torch.set_num_threads(args.threads)
    source = RecGPT(args.assets, args.device)
    print(f"Loaded pretrained RecGPT, MPNet, and FSQ on {args.device}", flush=True)
    # Fail before catalog processing if the published checkpoints cannot score a four-token track.
    sample_vectors, sample_codes = source.encode(["Title: Around the World. Artist: Daft Punk"], 1)
    if sample_codes.shape != (1, 4) or not np.isfinite(source.log_probs(sample_vectors, sample_codes)).all():
        raise ValueError("The pretrained RecGPT checkpoint produced invalid pilot scores.")

    catalog = load_catalog(args.dataset, audio=False, title_metadata=True)
    matrix, titles, _, validation, _ = load_training(args.dataset, catalog, 5000, 1000, 2026, ordered=True)
    if len(validation) != 1000:
        raise ValueError("The original FM-Transformer holdout was not reproduced.")
    queries = sample_validation(validation, args.pilot_playlists, 2026)
    reference = SimpleNamespace(threads=args.threads, output=args.output,
                                transformer_checkpoint=args.reference_checkpoint, seed=2026)
    fm, inputs, _ = train(catalog, matrix, validation, reference)
    old_source = TransformerSource(fm, inputs, args.threads, retrieve_candidates=False)
    retriever = Retriever(catalog, matrix, titles, args.threads, 950, sequence=True, preprocess=True,
                         rp3beta=True, transformer=old_source)
    args.seed = 2026
    expanded, _ = build_transformer(catalog, matrix, validation, args)
    names = {"transformer": ("expanded_fm_transformer_similarity",)}
    stage = WorkflowRows(retriever, {"transformer": expanded}, names, args.threads)
    rows = list(stage.variant(stage.build(queries, "Pilot validation"), ("transformer",)))
    ranker = lgb.Booster(model_file=str(args.ranker))
    if ranker.feature_name() != list(stage.model_features(("transformer",))):
        raise ValueError("The pilot requires the trained larger Transformer ranker.")
    model_values = list(model_scores(ranker, rows, args.threads))
    ranks = [np.lexsort((ids, -scores)) for (ids, _, _), scores in zip(rows, model_values, strict=True)]
    needed = set()
    for query, (ids, _, _), order in zip(queries, rows, ranks, strict=True):
        if len(query.seeds):
            needed.update(query.seeds.tolist())
            needed.update(ids[order[:args.rerank_top]].tolist())
    texts = read_track_texts(args.dataset, catalog.ids, needed)
    keys = list(texts)
    print(f"Encoding metadata for {len(keys):,}/{len(needed):,} unique tracks", flush=True)
    del needed, catalog, matrix, titles, stage, retriever, expanded, old_source, fm, inputs
    model_lookup = {key: idx for idx, key in enumerate(keys)}
    embeddings = np.empty((len(keys), 768), dtype=np.float32)
    codes = np.empty((len(keys), 4), dtype=np.uint16)
    for start in range(0, len(keys), 512):
        end = min(start + 512, len(keys))
        embeddings[start:end], codes[start:end] = source.encode([texts[key] for key in keys[start:end]], args.batch_size)
        if end % 2048 == 0 or end == len(keys):
            print(f"Metadata encoded: {end:,}/{len(keys):,}", flush=True)

    variants = {"transformer_reference": model_values, "recgpt_top_rerank": [],
                "transformer_recgpt_10pct": [], "transformer_text_cosine_10pct": []}
    scored_queries = total_scored = collisions = 0
    positions = np.arange(4)
    for query, (ids, _, _), order, base in zip(queries, rows, ranks, model_values, strict=True):
        head, tail = order[:args.rerank_top], order[args.rerank_top:]
        seed_rows = [model_lookup[seed] for seed in query.seeds if seed in model_lookup]
        known = [i for i, index in enumerate(ids[head]) if index in model_lookup]
        if not seed_rows or not known:
            for name in list(variants)[1:]:
                variants[name].append(base)
            continue
        scored_queries += 1
        total_scored += len(known)
        candidates = [model_lookup[track] for track in ids[head[known]]]
        candidate_codes = codes[candidates]
        collisions += len(candidate_codes) - len(np.unique(candidate_codes, axis=0))
        log_probs = source.log_probs(embeddings[seed_rows], codes[seed_rows])
        semantic_values = log_probs[positions, candidate_codes].sum(axis=1)
        cosine_values = embeddings[candidates] @ embeddings[seed_rows].mean(axis=0)
        # Keep missing-text tracks at their original positions inside the pilot shortlist.
        candidate_positions = head[known]
        reference_scores = normalize(base[candidate_positions])
        for name, values in (("recgpt_top_rerank", semantic_values),
                             ("transformer_recgpt_10pct", 0.9 * reference_scores + 0.1 * normalize(semantic_values)),
                             ("transformer_text_cosine_10pct", 0.9 * reference_scores + 0.1 * normalize(cosine_values))):
            order_with_scores = np.arange(len(head), 0, -1, dtype=np.float32)
            order_with_scores[np.asarray(known)[np.lexsort((np.arange(len(known)), -values))]] = order_with_scores[known]
            variants[name].append(order_scores(len(ids), head, tail, order_with_scores))

    report = {"validation_holdout": len(validation), "pilot_playlists": len(queries),
              "rerank_top": args.rerank_top, "device": args.device, "queries_with_recgpt_scores": scored_queries,
              "unique_tracks_encoded": len(keys), "candidate_scores": total_scored, "extra_code_collisions": collisions,
              "validation": {name: evaluate(queries, rows, scores, (1.0,))[0][1.0]
                             for name, scores in variants.items()}}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, metrics in report["validation"].items():
        print(f"{name}: {metrics['overall']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--output", type=Path, default=Path("artifacts/recgpt/pilot"))
    parser.add_argument("--assets", type=Path, default=Path("artifacts/recgpt/assets"))
    parser.add_argument("--transformer-checkpoint", type=Path, default=Path("artifacts/ensemble/transformer/fm_transformer.pt"))
    parser.add_argument("--reference-checkpoint", type=Path, default=Path("artifacts/fm-transformer/fm_transformer.pt"))
    parser.add_argument("--ranker", type=Path, default=Path("artifacts/ensemble/ranker.txt"))
    parser.add_argument("--pilot-playlists", type=int, default=200)
    parser.add_argument("--rerank-top", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if not 1 <= args.pilot_playlists <= 1000 or not 50 <= args.rerank_top <= 950:
        parser.error("Use 1–1,000 pilot playlists and 50–950 candidates for reranking.")
    if args.batch_size < 1 or args.threads < 1:
        parser.error("Use positive batch size and thread count.")
    run(args)


if __name__ == "__main__":
    main()
