"""Score reusable query shortlists with saved rankers."""

import argparse
from hashlib import file_digest
from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from .__main__ import write_submission
from .data import load_catalog, load_queries
from .head_export import CapturedHead, capture_top50


def load_cache(folder, queries, width, head, catalog_size):
    fields = ("ids", "features", "fusion", "reference", "offsets", "playlist_id", "scenario")
    arrays = {name: np.load(folder / f"test_{name}.npy", mmap_mode="r", allow_pickle=False) for name in fields}
    offsets, ids = arrays["offsets"], arrays["ids"]
    if (offsets.shape != (len(queries) + 1,) or offsets.dtype.kind not in "iu" or offsets[0] != 0
            or offsets[-1] != len(ids) or np.any(np.diff(offsets) < 100) or np.any(np.diff(offsets) > head)
            or ids.ndim != 1 or ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= catalog_size
            or arrays["features"].shape != (len(ids), width)
            or any(arrays[name].shape != ids.shape for name in ("fusion", "reference"))):
        raise ValueError("The test cache has invalid candidate rows, dimensions or boundaries.")
    for field, values in (("playlist_id", [query.id for query in queries]),
                          ("scenario", [query.scenario for query in queries])):
        if not np.array_equal(arrays[field], values):
            raise ValueError(f"Test cache {field} does not match the official queries.")
    return arrays


class JointFeatures:
    def __init__(self, args, catalog, queries, ids, scratch, metadata):
        from .augment_hard import EncodedHardTransformer
        from .augment_multimodal import BASE_FEATURE, FEATURE_NAMES as MULTIMODAL
        from .augment_track_text import FEATURE_NAMES as TEXT, TrackText
        from .fm_multimodal import load_multimodal

        self.base_column = metadata["feature_names"].index(BASE_FEATURE)
        self.names = (*MULTIMODAL, *TEXT)
        candidates = np.unique(ids)
        seeds = np.concatenate([query.seeds for query in queries])
        tracks = np.union1d(candidates, seeds)
        model, inputs, report = load_multimodal(args.multimodal_checkpoint, args.dataset, catalog,
                                                track_ids=tracks, threads=args.threads)
        if report["multimodal_finetune"]["rank_playlists_excluded"] != 5000 + metadata["extra_rank_playlists"]:
            raise ValueError("Test retrieval and multimodal FM use different training exclusions.")
        self.multimodal = EncodedHardTransformer(model, inputs, candidates)
        self.profiles = self.multimodal.prepare(queries, 1)[0]
        with np.load(args.track_text_idf, allow_pickle=False) as archive:
            idfs = {name: archive[name] for name in archive.files}
        self.text = TrackText(args.dataset, catalog, tracks, scratch, idfs)
        self.titles = self.text.prepare(queries)

    def features(self, row, query, ids, values):
        from .augment_multimodal import feature_rows

        audio = feature_rows(self.multimodal, query, self.profiles[row], ids, values[:, self.base_column])
        lexical = self.text.features(query, ids, self.titles)
        return np.column_stack((values, audio, lexical))


class TestPairFeatures:
    def __init__(self, args, catalog, queries, metadata):
        from .augment_pair_transitions import rebuild_inputs
        from .pair_transitions import PairTransitions

        self.names = PairTransitions.feature_names
        self.scorer = None
        if not any(len(query.seeds) >= 2 for query in queries):
            return
        graph_args = SimpleNamespace(dataset=args.dataset, reference_checkpoint=args.reference_checkpoint,
                                     transformer_checkpoint=args.transformer_checkpoint)
        config = {**metadata, "original_training_groups": 0}
        self.scorer, _ = rebuild_inputs(graph_args, config, catalog=catalog, official_queries=queries)
        self.names = self.scorer.feature_names
        self.titles = self.scorer.retriever.title_index.matches((query.title for query in queries if len(query.seeds) >= 2),
                                                              min(args.threads, 4))

    def features(self, row, query, ids, values):
        if self.scorer is None:
            return np.column_stack((values, np.zeros((len(ids), len(self.names)), dtype=np.float32)))
        proposed = self.scorer.score(query, self.titles.get(query.title, ()))
        return np.column_stack((values, self.scorer.features(ids, *proposed)))


def scores(queries, arrays, predictor, augmentations, seed_interaction=None):
    bounds = arrays["offsets"]
    for row, query in enumerate(queries):
        lo, hi = bounds[row:row + 2]
        ids = arrays["ids"][lo:hi]
        if len(np.unique(ids)) != len(ids) or np.isin(ids, query.seeds).any():
            raise ValueError(f"Cached tracks repeat or include a visible seed on playlist {query.id!r}.")
        values = arrays["features"][lo:hi]
        for augmentation in augmentations:
            values = augmentation.features(row, query, ids, values)
        predicted = predictor(ids, values, arrays["fusion"][lo:hi], query.scenario, arrays["reference"][lo:hi])
        if seed_interaction is not None:
            predicted = seed_interaction(query, ids, values, predicted)
        yield ids, predicted
        if (row + 1) % 1024 == 0 or row + 1 == len(queries):
            print(f"Test shortlist scoring: {row + 1:,}/{len(queries):,} playlists", flush=True)


def seed_interaction_predictor(args, catalog, queries, arrays, features, head):
    from .seed_interaction import SCENARIO, load_seed_ranker
    from .wide_ranker import PRIOR_FEATURES

    spec = json.loads(args.seed_interaction.read_text(encoding="utf-8"))
    prior = spec["evaluation_prior"]
    if not prior or Path(prior).resolve() != args.recipe.resolve():
        raise ValueError("The seed-interaction correction expects a different base predictor.")
    if spec["width"] != len(features) + len(PRIOR_FEATURES) or spec["limit"] >= head:
        raise ValueError("The seed-interaction correction needs a different feature schema or wider test head.")
    ids = arrays["ids"]
    offsets = arrays["offsets"]
    needed = [part for row, query in enumerate(queries) if query.scenario == SCENARIO
              for part in (query.seeds, ids[offsets[row]:offsets[row + 1]])]
    if not needed:
        raise ValueError("No official playlists match the seed-interaction scenario.")
    return load_seed_ranker(args.seed_interaction, catalog, np.unique(np.concatenate(needed)), threads=args.threads)


def scoped_cache(queries, arrays, scope):
    selected = np.flatnonzero([query.scenario in scope for query in queries])
    offsets = arrays["offsets"]
    if not len(selected):
        raise ValueError("No test playlists match the requested scenarios.")
    rows = np.concatenate([np.arange(offsets[row], offsets[row + 1]) for row in selected])
    result = {name: arrays[name][rows] for name in ("ids", "features", "fusion", "reference")}
    result["offsets"] = np.r_[0, np.cumsum(np.diff(offsets)[selected], dtype=np.int64)]
    return [queries[row] for row in selected], result


def replace_scoped_scores(queries, scored, original, scope):
    additions = iter(scored)
    for row, query in enumerate(queries):
        yield next(additions) if query.scenario in scope else original.playlist(row)
    if next(additions, None) is not None:
        raise ValueError("The scoped scoring pass returned extra playlists.")


def run(args):
    metadata = json.loads((args.cache / "meta.json").read_text(encoding="utf-8"))
    recipe = json.loads(args.recipe.read_text(encoding="utf-8"))
    head = int(metadata["head"])
    required = recipe.get("rerank_top", recipe.get("top", 0))
    if not 0 < required <= head:
        raise ValueError("The saved ranker needs a larger or untruncated candidate list.")
    catalog = load_catalog(args.dataset, audio=False,
                           collaborative_embeddings=bool(args.multimodal_checkpoint or args.seed_interaction
                                                         or args.pair_transitions))
    queries = load_queries(args.dataset, catalog)
    arrays = load_cache(args.cache, queries, len(metadata["feature_names"]), head, len(catalog.ids))
    selected, original = queries, None
    scope = set(args.only_scenario or ())
    if scope:
        inactive = scope - {query.scenario for query in queries}
        if inactive:
            raise ValueError(f"Unknown test scenarios: {sorted(inactive)}")
        original = CapturedHead.read(args.fallback_heads)
        original.verify(queries, catalog)
        selected, arrays = scoped_cache(queries, arrays, scope)
    predictor = import_module(args.predictor).load_predictor(args.recipe)
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output, prefix="track-sketch-") as scratch:
        augmentations = []
        names = tuple(metadata["feature_names"])
        if args.multimodal_checkpoint:
            augmentations.append(JointFeatures(args, catalog, selected, arrays["ids"], Path(scratch), metadata))
        if args.pair_transitions:
            augmentations.append(TestPairFeatures(args, catalog, selected, metadata))
        if args.supervised_title_checkpoint:
            from .augment_supervised_title import SupervisedTitleFeatures

            with args.supervised_title_checkpoint.open("rb") as model_file:
                digest = file_digest(model_file, "sha256").hexdigest()
            if digest != recipe.get("supervised_title_sha256"):
                raise ValueError("The title encoder differs from the checkpoint used by the ranker.")
            augmentations.append(SupervisedTitleFeatures.for_test(args.supervised_title_checkpoint, args.dataset,
                                                                 catalog, selected, arrays))
        names = (*names, *(name for augmentation in augmentations for name in augmentation.names))
        if tuple(recipe["raw_feature_names"]) != names or recipe["cache_sources"] != metadata["sources"]:
            raise ValueError("The official test features differ from the ranker's training cache recipe.")
        correction = seed_interaction_predictor(args, catalog, selected, arrays, names, head) if args.seed_interaction else None
        scored = scores(selected, arrays, predictor, augmentations, correction)
        if original is not None:
            scored = replace_scoped_scores(queries, scored, original, scope)
        predictions = capture_top50(queries, scored, args.output / "heads.npz", catalog=catalog)
        write_submission(args.output / "submission.csv", queries, predictions, catalog)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--predictor", default="deezer_apc.wide_ranker")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--multimodal-checkpoint", type=Path)
    parser.add_argument("--track-text-idf", type=Path)
    parser.add_argument("--seed-interaction", type=Path, help="Apply a saved seed-interaction correction after the base ranker.")
    parser.add_argument("--pair-transitions", action="store_true", help="Append pair-transition features to the test cache.")
    parser.add_argument("--supervised-title-checkpoint", type=Path)
    parser.add_argument("--only-scenario", action="append", help="Score this scenario, using fallback heads for other rows.")
    parser.add_argument("--fallback-heads", type=Path)
    parser.add_argument("--reference-checkpoint", type=Path, default=Path("artifacts/fm-transformer/fm_transformer.pt"))
    parser.add_argument("--transformer-checkpoint", type=Path, default=Path("artifacts/ensemble/transformer/fm_transformer.pt"))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if bool(args.multimodal_checkpoint) != bool(args.track_text_idf) or args.threads < 1:
        parser.error("Use both joint feature artifacts and a positive thread count.")
    if bool(args.only_scenario) != bool(args.fallback_heads):
        parser.error("A scoped scoring pass requires fallback heads and at least one scenario.")
    run(args)


if __name__ == "__main__":
    main()
