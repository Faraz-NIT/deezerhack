"""Generate an official-size CSV only for a promoted dense-feedback checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import xgboost as xgb

from adapt_neural_retrieval import retrieve, seed_matrix
from deep_native_union import DEPTH
from export_interest_union import load_near
from feedback_union_benchmark import BUDGET, FeedbackStore
from graph_union_benchmark import FrozenHead
from replay_deep_native_fit import exact_scores
from retrieve_dense_feedback import adjusted_queries
from scenario_union import dense_blend, test_store, write_submission
from train_neural_union import HEAD, canonical
from train_union_scale import WideInterestStore


NTEST = 7000
PARAMETERS = "experiment_parallel/research_next/dense-feedback/metrics.json"


def novel(fixed, candidates, fallback):
    shape = (len(fixed), BUDGET)
    output = np.full(shape, -1, dtype=np.int32)
    for i, (existing, primary, donors) in enumerate(zip(fixed, candidates, fallback, strict=True)):
        blocked = set(existing[existing >= 0].tolist())
        count = 0
        for item in np.r_[primary, donors]:
            if item < 0 or item in blocked:
                continue
            blocked.add(int(item))
            output[i, count] = item
            count += 1
            if count == BUDGET:
                break
    return output


class TestFeedbackStore(FeedbackStore):
    def __init__(self, root, parent, strength, threads, batch):
        WideInterestStore.__init__(self, root)
        self.catalog, self.playlist_ids, _ = test_store(root, self, threads)
        self.lookup = np.arange(NTEST)
        raw, logits = self.sources[0]
        queries, items, bias = self.towers[0]
        device = torch.device("cuda")
        if torch.cuda.mem_get_info(device)[0] < 55 * 1024 ** 3:
            raise RuntimeError("Wait for at least 55 GiB free before official feedback retrieval.")
        q = torch.as_tensor(np.array(queries), device=device)
        item = torch.as_tensor(np.load(root / "nn/out_v2/item_emb.npy", mmap_mode="c", allow_pickle=False), device=device)
        item_bias = torch.as_tensor(np.array(bias), device=device)
        seeds = seed_matrix(self.lookup, self.masks["seed_ptr"], self.masks["seed_idx"])
        torch.set_float32_matmul_precision("highest")
        native, _ = retrieve(q, item, item_bias.half(), seeds, DEPTH, batch)
        self.deep_ids, self.deep_logits = exact_scores(q, item, item_bias, native)
        torch.set_float32_matmul_precision("high")
        adjusted = adjusted_queries(q, item, logits, raw, self.deep_ids[:, :160], strength)
        found, _ = retrieve(adjusted, item, item_bias.half(), seeds, 700, batch)
        self.adjusted = adjusted.float().cpu().numpy()
        sparse = np.stack([parent.get(row)[1] for row in self.lookup])
        fixed = np.column_stack([*(ids for ids, _ in self.sources), sparse])
        self.control = novel(fixed, self.deep_ids, self.deep_ids)
        self.feedback = novel(fixed, found, self.deep_ids)
        print(f"Generated exact native and feedback candidates for {len(self.lookup):,} test playlists", flush=True)


def run(args):
    start = monotonic()
    source = args.checkpoint / "metrics.json"
    result = json.loads(source.read_text(encoding="utf-8"))
    selected = result["selected"]
    if not result["promoted"] or not selected.startswith("dense_feedback_"):
        raise ValueError("Only a confirmed held-out improvement can be exported.")
    if args.submission.exists() or args.recipe.exists():
        raise FileExistsError("Use new filenames for the verified submission and recipe.")
    frozen = result["validation_arms"][selected]["metrics"]["overall"]
    if frozen["score"] <= result["parent"]["overall"]["score"]:
        raise ValueError("The frozen result did not exceed the parent score.")
    count, blend = selected.rsplit("_", 2)[1:]
    count, blend = int(count), float(blend)
    passes = json.loads((args.root / PARAMETERS).read_text(encoding="utf-8"))["selected"]
    if not np.allclose(passes, result["strengths"], rtol=0, atol=2e-8):
        raise ValueError("Native feedback search recipe differs from the validated source.")
    rows = np.arange(NTEST)
    parent = FrozenHead([args.parent_test], required=rows)
    torch.set_num_threads(args.threads)
    store = TestFeedbackStore(args.root, parent, passes, args.threads, args.batch)
    near = load_near(args.root)
    weight_file = args.checkpoint / "feedback_ranker.ubj"
    model = xgb.Booster(model_file=str(weight_file), params={"device": "cpu", "nthread": args.threads})
    if model.num_boosted_rounds() < count:
        raise ValueError("Archived booster lacks the selected iteration count.")
    ranked = np.empty((len(rows), 50), dtype=np.int32)
    for lo in range(0, len(rows), 192):
        chosen = rows[lo:lo+192]
        panels = [store.feedback_query(row) for row in chosen]
        frame = np.concatenate([item[1] for item in panels])
        offsets = np.r_[0, np.cumsum([len(item[0]) for item in panels])]
        scores = model.inplace_predict(frame, iteration_range=(0, count))
        for i, (row, (ids, _, seeds, arms, _, _)) in enumerate(zip(chosen, panels, strict=True)):
            feedback = arms[1]
            learned = canonical(ids[feedback], scores[offsets[i]:offsets[i+1]][feedback], seeds, HEAD)
            dense, neighbors, confidence, strength, expected = parent.get(row)
            original = near.rank_candidates(*dense, neighbors, confidence, [strength])[0] if strength else dense[0][:50]
            if not np.array_equal(original, expected):
                raise ValueError(f"Frozen test parent did not reproduce on row {row}.")
            chosen_ids, chosen_scores = dense_blend(dense, learned, blend)
            ranked[row] = near.rank_candidates(chosen_ids, chosen_scores, neighbors, confidence, [strength])[0] if strength else chosen_ids[:50]
        if lo and lo % 1920 == 0:
            print(f"Scored {lo:,}/{len(rows):,} official playlists in {monotonic()-start:.0f}s", flush=True)
    digest = write_submission(args.root, args.submission, store, store.catalog, store.playlist_ids, ranked)
    recipe = {"selected": selected, "trees": count, "ranker_blend": blend, "parent_blend": 1-blend,
              "feedback_parameters": passes, "fit": result["fit_rows"], "selection": result["selection_rows"],
              "confirmation": result["confirmation_rows"], "validation": result["validation_rows"],
              "validation_metrics": frozen, "parent_metrics": result["parent"]["overall"], "native_depth": DEPTH,
              "equal_budget": BUDGET, "model_sha256": hashlib.sha256(weight_file.read_bytes()).hexdigest(),
              "submission_sha256": digest}
    args.recipe.parent.mkdir(parents=True, exist_ok=True)
    args.recipe.write_text(json.dumps(recipe, indent=2)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home()/"dz")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--parent-test", type=Path, required=True)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=72)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if not 24 <= args.batch <= 128:
        parser.error("Use a query batch between 24 and 128.")
    run(args)


if __name__ == "__main__":
    main()
