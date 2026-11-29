"""Score an ALS-expanded ranker on the official test cache and export its predictions."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def candidate_rows(queries, arrays, augmentations):
    bounds = arrays["offsets"]
    for row, query in enumerate(queries):
        lo, hi = bounds[row:row + 2]
        ids = arrays["ids"][lo:hi]
        reference = arrays["reference"][lo:hi]
        if len(np.unique(ids)) != len(ids) or np.isin(ids, query.seeds).any() or not np.isfinite(reference).all():
            raise ValueError(f"Invalid official test candidates or frozen scores on playlist {query.id!r}.")
        features = arrays["features"][lo:hi]
        for augmentation in augmentations:
            features = augmentation.features(row, query, ids, features)
        yield ids, features, reference
        if (row + 1) % 1024 == 0 or row + 1 == len(queries):
            print(f"Prepared official shortlists: {row + 1:,}/{len(queries):,} playlists", flush=True)


def run(args):
    from .__main__ import write_submission
    from .als_expanded_ranker import load_ranker
    from .data import load_catalog, load_queries
    from .head_export import capture_top50
    from .score_test_cache import JointFeatures, TestPairFeatures, load_cache

    metadata = json.loads((args.cache / "meta.json").read_text(encoding="utf-8"))
    recipe = json.loads(args.recipe.read_text(encoding="utf-8"))
    base_names = tuple(metadata["feature_names"])
    expected = tuple(recipe["raw_feature_names"])
    head = int(metadata["head"])
    base_top = int(recipe["base_top"])
    if (not 50 <= base_top <= head or recipe["cache_sources"] != metadata["sources"]
            or expected[:len(base_names)] != base_names):
        raise ValueError("The official test cache differs from the ALS-expanded training slate recipe.")
    if ("extra_rank_playlists" in recipe
            and recipe["extra_rank_playlists"] != metadata["extra_rank_playlists"]):
        raise ValueError("The official test cache and ALS-expanded recipe have different background exclusions.")

    catalog = load_catalog(args.dataset, audio=False,
                           collaborative_embeddings=bool(args.multimodal_checkpoint or args.pair_transitions))
    queries = load_queries(args.dataset, catalog)
    arrays = load_cache(args.cache, queries, len(base_names), head, len(catalog.ids))

    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output, prefix=".als-export-") as temporary:
        scratch = Path(temporary)
        augmentations = []
        if args.multimodal_checkpoint:
            augmentations.append(JointFeatures(args, catalog, queries, arrays["ids"], scratch, metadata))
        if args.pair_transitions:
            augmentations.append(TestPairFeatures(args, catalog, queries, metadata))
        names = (*base_names, *(name for augmentation in augmentations for name in augmentation.names))
        if names != expected:
            raise ValueError("The enabled official test augmentations differ from the ALS-expanded feature schema.")

        ranker = load_ranker(args.recipe, catalog, threads=args.threads)
        if (tuple(ranker.plan.raw_names) != names or ranker.plan.base_top != base_top
                or ranker.plan.als_top != int(recipe["als_top"])):
            raise ValueError("The loaded ALS-expanded ranker differs from its official test input recipe.")
        scored = ranker.rank(queries, candidate_rows(queries, arrays, augmentations))
        heads, submission = scratch / "heads.npz", scratch / "submission.csv"
        predictions = capture_top50(queries, scored, heads, catalog=catalog)
        write_submission(submission, queries, predictions, catalog)
        heads.replace(args.output / heads.name)
        submission.replace(args.output / submission.name)
    print(f"Published ALS-expanded heads and submission in {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--multimodal-checkpoint", type=Path)
    parser.add_argument("--track-text-idf", type=Path)
    parser.add_argument("--pair-transitions", action="store_true", help="Append the official pair-transition features.")
    parser.add_argument("--reference-checkpoint", type=Path, default=Path("artifacts/fm-transformer/fm_transformer.pt"))
    parser.add_argument("--transformer-checkpoint", type=Path, default=Path("artifacts/ensemble/transformer/fm_transformer.pt"))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if bool(args.multimodal_checkpoint) != bool(args.track_text_idf) or args.threads < 1:
        parser.error("Use both joint feature artifacts and a positive thread count.")
    run(args)


if __name__ == "__main__":
    main()
