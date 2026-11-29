"""Score the official playlists with two saved candidate and ranking configurations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass
from hashlib import file_digest
from importlib import import_module
from itertools import islice
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .__main__ import K, ranking, write_submission
from .boosted_search import load_predictor as load_pattern_ranker
from .data import load_queries
from .experiment_cache import load_pipeline
from .highscore import QUOTAS, additional_training, candidate_rows, retrieval_sources, scored_blocks
from .slate_fusion import METHODS, fuse


PREFETCH_ROWS = 128


@dataclass(frozen=True)
class SlateConfig:
    candidate_budget: int
    extra_rank_playlists: int
    sources: tuple[str, ...]
    ease_tracks: int
    feedback: bool
    hard_checkpoint: Path | None
    hard_sha256: str | None
    audio_width: int
    feature_names: tuple[str, ...]

    @classmethod
    def read(cls, path):
        if not path.is_file():
            choices = (path / "meta.json", path / "cache/meta.json", path / "screen.json")
            if path.name == "cache":
                choices += (path.parent / "screen.json",)
            for possible in choices:
                if possible.is_file():
                    path = possible
                    break
        metadata = json.loads(path.read_text(encoding="utf-8"))
        sources = tuple(metadata["sources"])
        if not sources or sources[0] != "pattern" or len(set(sources)) != len(sources) or set(sources) - QUOTAS.keys():
            raise ValueError(f"Unknown or unordered retrieval sources in {path}.")
        budget = int(metadata["candidate_budget"])
        extra = int(metadata.get("extra_rank_playlists", 0))
        ease_tracks = int(metadata.get("ease_tracks", 8192))
        audio_width = int(metadata.get("audio_rerank_width") or 0)
        if budget < K or ease_tracks < 1 or extra < 0 or audio_width < 0:
            raise ValueError(f"Invalid retrieval config in {path}.")
        hard_path = metadata.get("hard_fm_checkpoint") or metadata.get("hard_checkpoint")
        return cls(budget, extra, sources, ease_tracks, bool(metadata.get("feedback")),
                   Path(hard_path) if hard_path else None, metadata.get("hard_fm_sha256"), audio_width,
                   tuple(metadata["feature_names"]))


def feature_order(built, expected):
    if len(built) != len(expected) or len(set(built)) != len(built) or set(built) != set(expected):
        raise ValueError("The reconstructed features differ from the saved slate metadata.")
    if tuple(built) == tuple(expected):
        return None
    return np.array([built.index(name) for name in expected], dtype=np.intp)


def prepare_sources(retriever, configs, args):
    names = {name for config in configs for name in config.sources if name != "ease"}
    shared = retrieval_sources(retriever, SimpleNamespace(sources=names, dataset=args.dataset, threads=args.threads))
    ease_sources = {}
    if any("ease" in config.sources for config in configs):
        from .latent_high import LatentRetrieval

        for tracks in dict.fromkeys(config.ease_tracks for config in configs if "ease" in config.sources):
            ease_sources[tracks] = LatentRetrieval(retriever, max_tracks=tracks, threads=args.threads)
    result = []
    for config in configs:
        sources = {}
        for name in config.sources:
            source = ease_sources[config.ease_tracks] if name == "ease" else shared[name]
            # Stateful query preparation gets a private namespace in each slate stream.
            sources[name] = copy(source) if hasattr(source, "prepare") else source
        result.append(sources)
    return result


def prepare_augmentations(configs, dataset, catalog, retriever, validation, args):
    hard_sources, audio_sources = {}, {}
    for config in configs:
        checkpoint = config.hard_checkpoint
        if checkpoint and config.hard_sha256:
            with checkpoint.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != config.hard_sha256:
                    raise ValueError(f"Hard-negative checkpoint differs from the saved cache: {checkpoint}")
        if checkpoint and checkpoint not in hard_sources:
            from .fm_transformer import TransformerSource, train

            options = SimpleNamespace(threads=args.threads, output=args.output, seed=2026,
                                      transformer_checkpoint=checkpoint)
            model, inputs, report = train(catalog, retriever.matrix, validation, options)
            if report["hard_negative_finetune"]["rank_playlists_excluded"] != 5000 + config.extra_rank_playlists:
                raise ValueError("The hard-negative checkpoint must use the same ranking split as the slates.")
            hard_sources[checkpoint] = TransformerSource(model, inputs, args.threads, retrieve_candidates=False)
        if config.audio_width and config.audio_width not in audio_sources:
            from .augment_audio import AudioReranker

            audio_sources[config.audio_width] = AudioReranker(dataset, catalog, width=config.audio_width)
    return hard_sources, audio_sources


def build_stream(config, sources, retriever, transformer, queries, original_ranker, original_names,
                 pattern_ranker, hard_sources, audio_sources, label, threads):
    view = copy(retriever)
    view.budget, view.threads = config.candidate_budget, threads
    names = [*original_names, *(name for source in sources.values() for name in source.feature_names)]
    feedback = None
    if config.feedback:
        from .feedback_features import FEATURE_NAMES, feedback_features

        names.extend(FEATURE_NAMES)

        def feedback(query, ids, reference):
            return feedback_features(view, query, ids, reference)

    hard = None
    if config.hard_checkpoint:
        encoder = hard_sources[config.hard_checkpoint]
        hard = (encoder, encoder.prepare(queries, 1)[0])
        names.append("hard_fm_similarity")

    audio = None
    if config.audio_width:
        reranker = audio_sources[config.audio_width]
        names.extend(reranker.feature_names)
        centroid = original_names.index("collaborative_centroid")
        magnitude = original_names.index("collaborative_magnitude")

        def audio(query, ids, features):
            return reranker.features(query, ids, features[:, centroid], features[:, magnitude])

    order = feature_order(names, config.feature_names)
    candidates = candidate_rows(queries, view, transformer, sources, threads, label)
    for query, (ids, features, fusion), prior in scored_blocks(candidates, queries, original_ranker,
                                                               len(original_names), pattern_ranker, threads,
                                                               feedback, hard, audio):
        if features.shape[1] != len(names):
            raise ValueError("The reconstructed slate has the wrong number of feature columns.")
        yield query, ids, features if order is None else features[:, order], fusion, prior


def load_scorer(config):
    if config is None:
        return None
    module, path = config
    return import_module(module).load_predictor(Path(path))


def select_predictor(args, left_config, right_config):
    if args.union_scorer:
        module, path = args.union_scorer
        predictor = import_module(module).load_predictor(Path(path), left_config.feature_names, right_config.feature_names)

        def predict(left, right):
            query, left_ids, left_features, _, left_prior = left
            _, right_ids, right_features, _, right_prior = right
            return predictor(left_ids, left_features, left_prior, right_ids, right_features, right_prior, query.scenario)

    else:
        left_model, right_model = load_scorer(args.left_scorer), load_scorer(args.right_scorer)

        def predict(left, right):
            query, left_ids, left_features, left_fusion, left_prior = left
            _, right_ids, right_features, right_fusion, right_prior = right
            left_scores = left_model(left_ids, left_features, left_fusion, query.scenario, left_prior) if left_model else left_prior
            right_scores = right_model(right_ids, right_features, right_fusion, query.scenario, right_prior) if right_model else right_prior
            return fuse(left_ids, left_scores, right_ids, right_scores, args.method, args.right_weight)

    return predict


def combined_predictions(left_rows, right_rows, predict, *, return_scores=False):
    for left, right in zip(left_rows, right_rows, strict=True):
        if left[0].id != right[0].id or left[0].scenario != right[0].scenario:
            raise ValueError("The two slate streams disagree on the official playlist order.")
        ids, values = predict(left, right)
        if values.shape != ids.shape or not np.isfinite(values).all() or np.any(ids < 0):
            raise ValueError(f"Invalid combined scores for playlist {left[0].id!r}.")
        yield (ids, values) if return_scores else ranking(ids, values)


def next_block(rows):
    return list(islice(rows, PREFETCH_ROWS))


def prefetched_predictions(left_rows, right_rows, predict, *, return_scores=False):
    left_rows, right_rows = iter(left_rows), iter(right_rows)
    try:
        with (ThreadPoolExecutor(max_workers=1, thread_name_prefix="left-slate") as left_worker,
              ThreadPoolExecutor(max_workers=1, thread_name_prefix="right-slate") as right_worker):
            left_pending = left_worker.submit(next_block, left_rows)
            right_pending = right_worker.submit(next_block, right_rows)
            while True:
                left, right = left_pending.result(), right_pending.result()
                if len(left) != len(right):
                    raise ValueError("The two slate streams produced different numbers of playlists.")
                if not left:
                    return
                full_block = len(left) == PREFETCH_ROWS
                if full_block:
                    left_pending = left_worker.submit(next_block, left_rows)
                    right_pending = right_worker.submit(next_block, right_rows)
                yield from combined_predictions(left, right, predict, return_scores=return_scores)
                if not full_block:
                    return
    finally:
        # Close the nested candidate generators after their workers have drained.
        for rows in (left_rows, right_rows):
            close = getattr(rows, "close", None)
            if close is not None:
                close()


def run(args):
    configs = SlateConfig.read(args.left_cache), SlateConfig.read(args.right_cache)
    left, right = configs
    if left.extra_rank_playlists != right.extra_rank_playlists:
        raise ValueError("Shared inference requires the same retrieval graph training exclusions for both slates.")
    predictor = select_predictor(args, left, right)
    args.seed = 2026
    args.candidates = max(left.candidate_budget, right.candidate_budget)
    args.output.mkdir(parents=True, exist_ok=True)
    extra = left.extra_rank_playlists
    extension = additional_training(extra) if extra else None
    catalog, _, validation, retriever, transformer, original_ranker, original_names = load_pipeline(args, extension)
    pattern_ranker = load_pattern_ranker(args.pattern_recipe)
    rankers = [(original_ranker, pattern_ranker)] * len(configs)
    prefetch = getattr(args, "prefetch", False)
    if prefetch:
        import lightgbm as lgb

        native_ranker = lgb.Booster(model_file=str(args.reference_ranker))
        rankers[1] = (native_ranker, load_pattern_ranker(args.pattern_recipe))
    sources = prepare_sources(retriever, configs, args)
    hard_sources, audio_sources = prepare_augmentations(configs, args.dataset, catalog, retriever, validation, args)
    queries = load_queries(args.dataset, catalog)
    workers = (max(1, args.threads // 2), max(1, (args.threads + 1) // 2))
    streams = [build_stream(config, source, retriever, transformer, queries, original_model, original_names,
                            pattern_model, hard_sources, audio_sources, f"{label} test", threads)
               for config, source, label, threads, (original_model, pattern_model) in
               zip(configs, sources, ("left", "right"), workers, rankers, strict=True)]
    combine = prefetched_predictions if prefetch else combined_predictions
    heads = getattr(args, "export_heads", None)
    if heads:
        from .head_export import capture_top50

        predictions = capture_top50(queries, combine(*streams, predictor, return_scores=True), heads, catalog=catalog)
    else:
        predictions = combine(*streams, predictor)
    write_submission(args.output / "submission.csv", queries, predictions, catalog)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left-cache", type=Path, required=True)
    parser.add_argument("--right-cache", type=Path, required=True)
    parser.add_argument("--left-scorer", nargs=2, metavar=("MODULE", "RECIPE"))
    parser.add_argument("--right-scorer", nargs=2, metavar=("MODULE", "RECIPE"))
    parser.add_argument("--union-scorer", nargs=2, metavar=("MODULE", "RECIPE"))
    parser.add_argument("--method", choices=METHODS, default="boundary_score")
    parser.add_argument("--right-weight", type=float, default=0.25)
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore/slate-submission"))
    parser.add_argument("--reference-checkpoint", type=Path, default=Path("artifacts/fm-transformer/fm_transformer.pt"))
    parser.add_argument("--transformer-checkpoint", type=Path, default=Path("artifacts/ensemble/transformer/fm_transformer.pt"))
    parser.add_argument("--reference-ranker", type=Path, default=Path("artifacts/ensemble/ranker.txt"))
    parser.add_argument("--pattern-recipe", type=Path, default=Path("artifacts/parallel/boosted-full/recipe.json"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--export-heads", type=Path)
    parser.add_argument("--prefetch", action="store_true", help="Build both slate streams in parallel, one block ahead.")
    args = parser.parse_args()
    if args.threads < 1 or not 0 <= args.right_weight <= 1:
        parser.error("Threads must be positive and right weight must be between zero and one.")
    if args.union_scorer and (args.left_scorer or args.right_scorer):
        parser.error("A learned union scorer uses the original per-slate priors and its own recipe.")
    run(args)


if __name__ == "__main__":
    main()
