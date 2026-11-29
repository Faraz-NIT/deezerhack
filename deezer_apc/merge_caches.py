"""Join two retrieval caches and fit a full-union playlist ranker."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .data import Query
from .highscore import ORIGINAL_SCORE, save_cache
from .ranker_search import CachedSplit
from .slate_fusion import fuse
from .wide_ranker import load_predictor as load_wide_ranker


@dataclass(frozen=True)
class MergePlan:
    left: tuple
    right: tuple

    @property
    def feature_names(self):
        return (*self.left, *(name for name in self.right if name not in self.left),
                "union_left_present", "union_right_present", "union_left_prior", "union_right_prior")

    def join(self, left_ids, left_rows, left_prior, right_ids, right_rows, right_prior):
        if left_rows.shape[1] != len(self.left) or right_rows.shape[1] != len(self.right):
            raise ValueError("Candidate rows do not match the input feature names.")
        ids, positions = np.unique(np.r_[left_ids, right_ids], return_inverse=True)
        left_at, right_at = np.split(positions, [len(left_ids)])
        if len(ids) < 50 or len(np.unique(left_at)) != len(left_at) or len(np.unique(right_at)) != len(right_at):
            raise ValueError("Both candidate lists must contain distinct track IDs.")
        names = self.feature_names
        features = np.zeros((len(ids), len(names)), dtype=np.float32)
        right_columns = [names.index(name) for name in self.right]
        features[np.ix_(right_at, right_columns)] = right_rows
        features[left_at, :len(self.left)] = left_rows
        for at, prior, present_col, prior_col in ((left_at, left_prior, -4, -2), (right_at, right_prior, -3, -1)):
            cutoff = np.partition(prior, max(0, len(prior) - 50))[max(0, len(prior) - 50)]
            features[at, present_col] = 1
            features[:, prior_col] = -4
            features[at, prior_col] = np.clip((prior - cutoff) / max(float(prior.max() - cutoff), 1e-8), -4, 3)
        head, head_scores = fuse(left_ids, left_prior, right_ids, right_prior, "boundary_score", 0.50)
        reference = np.minimum(0, np.maximum(features[:, -2], features[:, -1])).astype(np.float64)
        reference[np.searchsorted(ids, head)] = head_scores + 1.0
        return ids, features, reference, left_at, right_at


def check_alignment(left, right):
    if not np.array_equal(left.scenario, right.scenario) or not np.array_equal(left.target_count, right.target_count):
        raise ValueError("The caches do not share ordered playlist masks.")


def joined_rows(left, right, plan, start, split):
    for row in range(start, len(left.scenario)):
        lo, hi = left.offsets[row:row + 2]
        begin, end = right.offsets[row:row + 2]
        ids, features, score, left_at, right_at = plan.join(
            left.ids[lo:hi], left.features[lo:hi], left.reference[lo:hi],
            right.ids[begin:end], right.features[begin:end], right.reference[begin:end],
        )
        labels = np.full(len(ids), -1, dtype=np.int8)
        labels[left_at] = left.labels[lo:hi]
        common = labels[right_at] >= 0
        if np.any(labels[right_at[common]] != right.labels[begin:end][common]):
            raise ValueError(f"Candidate relevance differs across the caches for {split} playlist {row}.")
        labels[right_at] = right.labels[begin:end]
        positives = ids[labels == 1]
        count = int(left.target_count[row])
        if len(positives) > count:
            raise ValueError(f"More relevant candidates than hidden tracks for {split} playlist {row}.")
        query = Query(f"{split}-{row}", "", np.empty(0, np.int32), 0, str(left.scenario[row]), positives, count)
        yield query, (ids, features, score.astype(np.float32)), score
        if (row - start + 1) % 512 == 0:
            print(f"Joined {row - start + 1:,}/{len(left.scenario) - start:,} {split} playlists", flush=True)


def load_predictor(spec_path, left_feature_names=None, right_feature_names=None):
    recipe = json.loads(spec_path.read_text(encoding="utf-8"))
    plan = MergePlan(tuple(recipe["left_feature_names"]), tuple(recipe["right_feature_names"]))
    if ((left_feature_names is not None and tuple(left_feature_names) != plan.left)
            or (right_feature_names is not None and tuple(right_feature_names) != plan.right)):
        raise ValueError("Serving feature names differ from the merged cache.")
    ranker = load_wide_ranker(spec_path.parent / recipe["ranker"])

    def predict(left_ids, left_rows, left_prior, right_ids, right_rows, right_prior, scenario):
        ids, features, reference, _, _ = plan.join(left_ids, left_rows, left_prior, right_ids, right_rows, right_prior)
        return ids, ranker(ids, features, reference.astype(np.float32), scenario, reference)

    return predict


def run(args):
    metadata = [json.loads((folder / "meta.json").read_text(encoding="utf-8")) for folder in (args.left, args.right)]
    left_meta, right_meta = metadata
    if left_meta.get("extra_rank_playlists") != right_meta.get("extra_rank_playlists"):
        raise ValueError("The caches must use the same background graph and ranking extension.")
    plan = MergePlan(tuple(left_meta["feature_names"]), tuple(right_meta["feature_names"]))
    validation = None
    for split in ("validation", "train"):
        left, right = (CachedSplit.read(folder, split) for folder in (args.left, args.right))
        check_alignment(left, right)
        start = 0
        if split == "train":
            start = len(left.scenario) - int(left_meta["extra_rank_playlists"])
            if not 0 <= start < len(left.scenario):
                raise ValueError("No training groups are independent of the frozen ranker.")
        sizes = np.diff(left.offsets)[start:] + np.diff(right.offsets)[start:]
        report = save_cache(args.output, split, joined_rows(left, right, plan, start, split), len(sizes),
                            int(sizes.max()), len(plan.feature_names))
        if split == "validation":
            validation = report
            print(f"Joined shortlist, frozen ranker blend: {report['overall']}", flush=True)
    combined = {"feature_names": plan.feature_names, "reference": validation, "original_score": ORIGINAL_SCORE,
                "sources": ["full_candidate_union"], "extra_rank_playlists": left_meta["extra_rank_playlists"],
                "original_training_groups": 0, "left_feature_names": plan.left, "right_feature_names": plan.right}
    (args.output / "meta.json").write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, default=Path("artifacts/highscore/cache"))
    parser.add_argument("--right", type=Path, default=Path("artifacts/highscore-metadata/cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore-merged/cache"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
