"""Compare wider Deezer candidate retrieval and train rankers on a fixed holdout."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from itertools import islice
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from .__main__ import evaluate, ranking, write_submission
from .boosted_search import load_predictor as load_pattern_ranker
from .data import Query, SCENARIOS, load_queries, scenario_schedule
from .ensemble import select_rows
from .experiment_cache import load_pipeline, score_reference
from .fm_transformer import TransformerSource, sampled_playlists, train


ORIGINAL_SCORE = 0.20159993489504782
DEFAULT_SOURCES = ("pattern", "exact", "ease")
QUOTAS = {"pattern": 100, "exact": 230, "ease": 160, "metadata": 130, "aliases": 110, "projected": 170,
          "semantic": 190, "quality": 160}


def additional_training(wanted, background_attributes=None):
    def prepare(matrix, titles, original, original_report, expanded, expanded_report):
        used = np.zeros(matrix.shape[0], dtype=bool)
        for source, report in ((original, original_report), (expanded, expanded_report)):
            sampled_playlists(matrix, source.supported, report["train_playlists"], np.random.default_rng(2026), used)
        rng = np.random.default_rng(2027)
        pool = rng.permutation(np.flatnonzero(~used))
        lengths = np.diff(matrix.indptr)
        has_title = np.asarray(titles, dtype=bool)
        targets = Counter(scenario_schedule(wanted, rng))
        reserved = np.zeros(matrix.shape[0], dtype=bool)
        queries = []
        for scenario, (use_title, count, _) in sorted(SCENARIOS.items(), key=lambda pair: -pair[1][1]):
            available = (lengths[pool] > count) & ~reserved[pool]
            if use_title:
                available &= has_title[pool]
            rows = pool[available][:targets[scenario]]
            if len(rows) != targets[scenario]:
                raise ValueError(f"Insufficient untouched training playlists for {scenario}.")
            reserved[rows] = True
            for row in rows:
                ids = matrix.indices[matrix.indptr[row]:matrix.indptr[row + 1]]
                if count == 25:
                    mask = np.zeros(len(ids), dtype=bool)
                    mask[rng.choice(len(ids), count, replace=False)] = True
                    seeds, hidden = ids[mask], ids[~mask]
                else:
                    seeds, hidden = ids[:count].copy(), ids[count:].copy()
                queries.append(Query(f"wide-rank-{row}", titles[row] if use_title else "", seeds,
                                     count, scenario, hidden, len(hidden)))
        keep = ~reserved
        if background_attributes is not None:
            for name, values in background_attributes.items():
                background_attributes[name] = values[keep]
        print(f"Added {len(queries):,} ranking playlists absent from both FM checkpoints and the retrieval graph", flush=True)
        return matrix[keep], [title for title, kept in zip(titles, keep, strict=True) if kept], queries

    return prepare


def retrieval_sources(retriever, args):
    from .boosted_retrieval import PatternKNN

    sources = {"pattern": PatternKNN(retriever)}
    if "exact" in args.sources:
        from .exact_neighbors import ExactNeighbors

        sources["exact"] = ExactNeighbors(retriever)
    if "ease" in args.sources:
        from .latent_high import LatentRetrieval

        sources["ease"] = LatentRetrieval(retriever, max_tracks=args.ease_tracks, threads=args.threads)
    if "metadata" in args.sources:
        from .metadata_neighbors import MetadataNeighbors

        sources["metadata"] = MetadataNeighbors(retriever)
    if "aliases" in args.sources:
        from .alias_tracks import AliasTracks

        sources["aliases"] = AliasTracks(retriever, args.dataset)
    if "projected" in args.sources:
        from .title_projection import TitleProjection

        sources["projected"] = TitleProjection(retriever)
    if "semantic" in args.sources:
        from .semantic_playlists import SemanticPlaylists

        sources["semantic"] = SemanticPlaylists(retriever)
    if "quality" in args.sources:
        from .quality_neighbors import QualityNeighbors

        sources["quality"] = QualityNeighbors(retriever, retriever.playlist_attributes)
    return sources


def candidate_rows(queries, retriever, transformer, sources, threads, split):
    base = retriever.prepare(queries)
    profiles, _, _ = transformer.prepare(queries, 1)
    for source in sources.values():
        if hasattr(source, "prepare"):
            source.prepare(queries)

    def build(row):
        query = queries[row]
        title_matches = base[0].get(query.title, ())
        scored = {name: source.score(query, title_matches) for name, source in sources.items()}
        proposals = {}
        for name, source in sources.items():
            tracks = source.proposals(*scored[name])
            proposals[name] = (tracks[~np.isin(tracks, query.seeds)], QUOTAS[name])
        extra = np.unique(np.concatenate([ids for ids, _ in proposals.values()]))
        ids, features, fusion, base_count = retriever.candidate_features(query, base, row, extra_ids=extra)
        selected = select_rows(ids, fusion, base_count, proposals, tuple(sources), retriever.budget)
        tracks = ids[selected]
        combined = np.column_stack((features[selected], transformer.similarity(tracks, profiles[row]),
                                    *(source.features(tracks, *scored[name]) for name, source in sources.items())))
        return tracks, combined, fusion[selected]

    with ThreadPoolExecutor(max_workers=threads) as executor:
        for start in range(0, len(queries), 128):
            end = min(start + 128, len(queries))
            yield from executor.map(build, range(start, end))
            if end == len(queries) or end % 512 == 0:
                print(f"{split}: {end:,}/{len(queries):,} playlists", flush=True)


def scored_blocks(rows, queries, original_ranker, original_width, pattern_ranker, threads,
                  feedback=None, hard=None, audio=None, seed_context=None):
    query_row = 0
    while block := list(islice(rows, 128)):
        priors = score_reference(original_ranker, block, original_width, threads)
        for (ids, features, fusion), prior in zip(block, priors, strict=True):
            query = queries[query_row]
            score = pattern_ranker(ids, features[:, :original_width + 3], fusion, query.scenario, prior)
            if feedback is not None:
                features = np.column_stack((features, feedback(query, ids, score)))
            if hard is not None:
                source, profiles = hard
                features = np.column_stack((features, source.similarity(ids, profiles[query_row])))
            if audio is not None:
                features = np.column_stack((features, audio(query, ids, features)))
            if seed_context is not None:
                features = np.column_stack((features, seed_context.features(query, ids)))
            yield query, (ids, features, fusion), score
            query_row += 1


def save_cache(folder, split, scored, size, budget, width):
    folder.mkdir(parents=True, exist_ok=True)
    offsets = [0]
    target_count, scenarios, playlist_ids = [], [], []
    validation = []
    with TemporaryDirectory(dir=folder) as temporary:
        shape = size * budget
        layout = {"features": (np.float32, (shape, width)), "ids": (np.int32, shape),
                  "fusion": (np.float32, shape), "reference": (np.float64, shape)}
        if split != "test":
            layout["labels"] = (np.uint8, shape)
        arrays = {key: np.memmap(Path(temporary) / key, mode="w+", dtype=dtype, shape=array_shape)
                  for key, (dtype, array_shape) in layout.items()}
        for query, (ids, features, fusion), reference in scored:
            start = offsets[-1]
            stop = start + len(ids)
            arrays["features"][start:stop] = features
            arrays["ids"][start:stop] = ids
            arrays["fusion"][start:stop] = fusion
            if split == "test":
                playlist_ids.append(query.id)
            else:
                arrays["labels"][start:stop] = np.isin(ids, query.target)
                target_count.append(query.target_count)
            arrays["reference"][start:stop] = reference
            offsets.append(stop)
            scenarios.append(query.scenario)
            if split == "validation":
                validation.append((query, (ids, None, fusion), reference))
        for key, values in arrays.items():
            np.save(folder / f"{split}_{key}.npy", values[:offsets[-1]], allow_pickle=False)
        del values, arrays
    if len(scenarios) != size:
        raise ValueError(f"Expected {size} {split} playlists but scored {len(scenarios)}.")
    split_fields = [("offsets", offsets), ("scenario", scenarios)]
    split_fields.append(("playlist_id", playlist_ids) if split == "test" else ("target_count", target_count))
    for key, values in split_fields:
        np.save(folder / f"{split}_{key}.npy", np.asarray(values), allow_pickle=False)
    print(f"Saved {offsets[-1]:,} {split} candidates for {len(scenarios):,} playlists", flush=True)
    if validation:
        query, rows, scores = zip(*validation, strict=True)
        return evaluate(query, rows, scores, (1.0,))[0][1.0]


def training_heads(scored, limit):
    for query, (ids, features, fusion), reference in scored:
        order = np.lexsort((ids, -reference))[:limit]
        yield query, (ids[order], features[order], fusion[order]), reference[order]


def run(args):
    attributes = {} if "quality" in args.sources else None
    extension = additional_training(args.extra_rank_playlists, attributes) if args.extra_rank_playlists else None
    catalog, training, validation, retriever, transformer, original_ranker, original_names = load_pipeline(args, extension, attributes)
    original_training_groups = 0 if args.new_training_only else 5000
    if args.new_training_only:
        training = training[5000:]
    training_positions = None
    if args.training_limit and args.training_limit < len(training):
        rng = np.random.default_rng(args.seed + 31)
        training_positions = np.sort(rng.choice(len(training), args.training_limit, replace=False)).tolist()
        training = [training[row] for row in training_positions]
    sources = retrieval_sources(retriever, args)
    features = [*original_names, *(name for source in sources.values() for name in source.feature_names)]
    pattern_ranker = load_pattern_ranker(args.pattern_recipe)
    feedback = None
    if args.feedback:
        from .feedback_features import FEATURE_NAMES, feedback_features

        features.extend(FEATURE_NAMES)

        def feedback(query, ids, score):
            return feedback_features(retriever, query, ids, score)
    hard = None
    if args.hard_checkpoint:
        options = SimpleNamespace(threads=args.threads, output=args.output, seed=2026,
                                  transformer_checkpoint=args.hard_checkpoint)
        model, inputs, report = train(catalog, retriever.matrix, validation, options)
        if report["hard_negative_finetune"]["rank_playlists_excluded"] != 5000 + args.extra_rank_playlists:
            raise ValueError("The hard-negative checkpoint must use the same ranking split.")
        hard = TransformerSource(model, inputs, args.threads, retrieve_candidates=False)
        features.append("hard_fm_similarity")
    audio = None
    if args.audio_width:
        from .augment_audio import AudioReranker

        reranker = AudioReranker(args.dataset, catalog, width=args.audio_width)
        features.extend(reranker.feature_names)
        centroid = original_names.index("collaborative_centroid")
        magnitude = original_names.index("collaborative_magnitude")

        def audio(query, ids, rows):
            return reranker.features(query, ids, rows[:, centroid], rows[:, magnitude])
    seed_context = None
    if args.seed_context:
        from .augment_seed_context import FEATURE_NAMES, SeedContext

        seed_context = SeedContext(catalog)
        features.extend(FEATURE_NAMES)

    def scores(queries, split):
        rows = candidate_rows(queries, retriever, transformer, sources, args.threads, split)
        extra_similarity = None if hard is None else (hard, hard.prepare(queries, 1)[0])
        return scored_blocks(rows, queries, original_ranker, len(original_names), pattern_ranker, args.threads,
                             feedback, extra_similarity, audio, seed_context)

    if args.test_cache_head:
        queries = load_queries(args.dataset, catalog)
        folder = args.output / "cache"
        heads = training_heads(scores(queries, "test"), args.test_cache_head)
        save_cache(folder, "test", heads, len(queries), args.test_cache_head, len(features))
        metadata = {"feature_names": features, "head": args.test_cache_head, "sources": list(sources),
                    "extra_rank_playlists": args.extra_rank_playlists, "candidate_budget": args.candidates}
        (folder / "meta.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        return

    if args.predictor:
        predictor = import_module(args.predictor).load_predictor(args.spec)
        queries = load_queries(args.dataset, catalog)
        scored = ((ids, predictor(ids, row, fusion, query.scenario, reference))
                  for query, (ids, row, fusion), reference in scores(queries, "test"))
        if args.export_heads:
            from .head_export import capture_top50

            predictions = capture_top50(queries, scored, args.export_heads, catalog=catalog)
        else:
            predictions = (ranking(ids, values) for ids, values in scored)
        write_submission(args.output / "submission.csv", queries, predictions, catalog)
        return

    folder = args.output / "cache"
    report = save_cache(folder, "validation", scores(validation, "validation"), len(validation), args.candidates, len(features))
    print(f"Extended shortlist with saved PatternKNN ranker: {report['overall']}", flush=True)
    metadata = {"feature_names": features, "reference": report, "original_score": ORIGINAL_SCORE,
                "candidate_budget": args.candidates, "sources": list(sources), "ease_tracks": args.ease_tracks,
                "extra_rank_playlists": args.extra_rank_playlists, "original_training_groups": original_training_groups,
                "feedback": args.feedback, "hard_checkpoint": str(args.hard_checkpoint) if hard is not None else None,
                "audio_rerank_width": args.audio_width, "training_head": args.train_head,
                "seed_context": args.seed_context}
    if training_positions is not None:
        metadata["training_positions"] = training_positions
    (args.output / "screen.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if not args.screen_only:
        training_scores = scores(training, "train")
        if args.train_head:
            training_scores = training_heads(training_scores, args.train_head)
        save_cache(folder, "train", training_scores, len(training), args.train_head or args.candidates, len(features))
        (folder / "meta.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore"))
    parser.add_argument("--reference-checkpoint", type=Path, default=Path("artifacts/fm-transformer/fm_transformer.pt"))
    parser.add_argument("--transformer-checkpoint", type=Path, default=Path("artifacts/ensemble/transformer/fm_transformer.pt"))
    parser.add_argument("--reference-ranker", type=Path, default=Path("artifacts/ensemble/ranker.txt"))
    parser.add_argument("--pattern-recipe", type=Path, default=Path("artifacts/parallel/boosted-full/recipe.json"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--candidates", type=int, default=1900)
    parser.add_argument("--extra-rank-playlists", type=int, default=5500)
    parser.add_argument("--new-training-only", action="store_true")
    parser.add_argument("--train-head", type=int, default=0)
    parser.add_argument("--training-limit", type=int, default=0,
                        help="Fit on a sample of the reserved new playlists while excluding them all from retrieval.")
    parser.add_argument("--ease-tracks", type=int, default=8192)
    parser.add_argument("--sources", nargs="+", choices=tuple(QUOTAS), default=DEFAULT_SOURCES)
    parser.add_argument("--screen-only", action="store_true")
    parser.add_argument("--feedback", action="store_true")
    parser.add_argument("--hard-checkpoint", type=Path)
    parser.add_argument("--audio-width", type=int, default=0)
    parser.add_argument("--seed-context", action="store_true")
    parser.add_argument("--predictor")
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--export-heads", type=Path)
    parser.add_argument("--test-cache-head", type=int, default=0)
    args = parser.parse_args()
    if args.candidates < 500 or args.threads < 1 or args.extra_rank_playlists < 0:
        parser.error("Use at least 500 candidates, positive thread count, and a nonnegative extension size.")
    if args.new_training_only and not args.extra_rank_playlists:
        parser.error("New-only training requires additional ranking playlists.")
    if args.train_head and not 50 <= args.train_head <= args.candidates:
        parser.error("A training shortlist must hold at least 50 tracks and fit within the candidate budget.")
    if (args.training_limit < 0 or (args.training_limit and
            (not args.new_training_only or args.screen_only or args.predictor or args.test_cache_head))):
        parser.error("A training limit applies only when building a new-only training cache.")
    if bool(args.predictor) != bool(args.spec):
        parser.error("Scoring the official test data requires both --predictor and --spec.")
    if args.export_heads and not args.predictor:
        parser.error("A head export requires an official test predictor.")
    if args.test_cache_head and (args.predictor or args.screen_only or not 100 <= args.test_cache_head <= args.candidates):
        parser.error("Cache between 100 tracks and the candidate budget without a predictor or validation screen.")
    args.seed = 2026
    args.output.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
