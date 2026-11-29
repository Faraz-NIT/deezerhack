"""Compare source ablations and a joint ranker on one fixed holdout."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from types import SimpleNamespace
import json

from .__main__ import evaluate, fit_ranker, model_scores, ranking, write_submission

import lightgbm as lgb
import numpy as np

from .data import load_catalog, load_queries, load_training
from .retrieval import Retriever


def select_rows(ids, fusion, base_count, proposals, enabled, budget):
    replacements = []
    blocked = set(ids[:base_count].tolist())
    novel_ids = ids[base_count:]
    for name in enabled:
        if name not in proposals:
            continue
        suggestions, quota = proposals[name]
        remaining = min(quota, budget - len(replacements))
        for track in suggestions:
            if remaining <= 0:
                break
            if int(track) not in blocked:
                replacements.append(base_count + np.searchsorted(novel_ids, track))
                blocked.add(int(track))
                remaining -= 1
    if not replacements:
        return np.arange(base_count)
    keep_count = min(base_count, budget - len(replacements))
    prior = np.lexsort((ids[:base_count], -fusion[:base_count]))[:keep_count]
    return np.r_[np.sort(prior), replacements]


class WorkflowRows:
    def __init__(self, retriever, workflows, names, threads):
        self.retriever, self.workflows, self.names, self.threads = retriever, workflows, names, threads

    def build(self, queries, label):
        print(f"Preparing {label}: {len(queries):,} playlists", flush=True)
        base = self.retriever.prepare(queries)
        prepared = {name: scorer.prepare(queries, 1) if name == "transformer" else scorer.prepare(queries)
                    for name, scorer in self.workflows.items() if name != "sknn"}

        def features(row):
            query = queries[row]
            proposals = {}
            for name, scorer in self.workflows.items():
                if name in ("transformer", "sknn") or (name == "title" and not query.title) or (name == "audio" and not len(query.seeds)):
                    continue
                quota = (220 if query.seed_count == 0 else 55) if name == "title" else 75
                tracks, scores = scorer.candidates(query, row, prepared[name])
                order = np.lexsort((tracks, -scores))[:quota * 4]
                tracks = tracks[order].astype(np.int32, copy=False)
                tracks = tracks[~np.isin(tracks, query.seeds)]
                proposals[name] = (tracks, quota)
            extra = np.concatenate([tracks for tracks, _ in proposals.values()]) if proposals else np.empty(0, np.int32)
            ids, baseline, fusion, base_count = self.retriever.candidate_features(query, base, row, extra_ids=extra)
            additions = {}
            for name, scorer in self.workflows.items():
                if name == "transformer":
                    profile = prepared[name][0][row]
                    additions[name] = scorer.similarity(ids, profile)[:, None]
                elif name == "sknn":
                    additions[name] = scorer.features(query, ids)
                else:
                    additions[name] = scorer.features(query, row, prepared[name], ids)
            return ids, baseline, fusion, base_count, proposals, additions

        with ThreadPoolExecutor(max_workers=self.threads) as executor:
            for start in range(0, len(queries), 128):
                end = min(start + 128, len(queries))
                yield from executor.map(features, range(start, end))
                if end == len(queries) or end % 512 == 0:
                    print(f"{label} candidates: {end:,}/{len(queries):,}", flush=True)

    def model_features(self, enabled):
        return (*self.retriever.feature_names, *(label for name in enabled for label in self.names[name]))

    def variant(self, rows, enabled):
        for ids, baseline, fusion, base_count, proposals, additions in rows:
            selected = select_rows(ids, fusion, base_count, proposals, enabled, self.retriever.budget)
            features = np.column_stack([baseline[selected], *(additions[name][selected] for name in enabled)])
            yield ids[selected], features, fusion[selected]


def run(args):
    from .fm_transformer import TransformerSource, train

    args.output.mkdir(parents=True, exist_ok=True)
    catalog = load_catalog(args.dataset, audio=False, title_metadata=True)
    test = load_queries(args.dataset, catalog)
    matrix, titles, rank_train, validation, _ = load_training(
        args.dataset, catalog, args.rank_playlists, args.validation_playlists, args.seed, ordered=True,
    )
    if len(rank_train) != args.rank_playlists or len(validation) != args.validation_playlists:
        raise ValueError("The dataset did not reproduce the requested training and validation split sizes.")
    baseline_args = SimpleNamespace(threads=args.threads, seed=args.seed, output=args.output,
                                    transformer_checkpoint=args.reference_checkpoint)
    fm, inputs, _ = train(catalog, matrix, validation, baseline_args)
    control_source = TransformerSource(fm, inputs, args.threads, retrieve_candidates=False)
    retriever = Retriever(catalog, matrix, titles, args.threads, args.candidates, sequence=True,
                         preprocess=True, rp3beta=True, transformer=control_source)
    control = lgb.Booster(model_file=str(args.reference / "ranker.txt"))
    if control.feature_name() != list(retriever.feature_names):
        raise ValueError("The reference ranker does not use the expected feature set.")

    workflows, names, details = {}, {}, {}
    if "title" in args.workflows:
        from .title_ensemble import TITLE_ENSEMBLE_FEATURES, TitleEnsemble

        workflows["title"] = TitleEnsemble(matrix, titles, catalog, args.threads)
        names["title"] = TITLE_ENSEMBLE_FEATURES
    if "transformer" in args.workflows:
        from .transformer_ensemble import build_transformer

        workflows["transformer"], details["transformer"] = build_transformer(catalog, matrix, validation, args)
        names["transformer"] = ("expanded_fm_transformer_similarity",)
    if "audio" in args.workflows:
        from .audio_ensemble import AudioEnsemble, load_compact_audio

        embeddings = load_compact_audio(args.dataset, catalog.index)
        if embeddings is None:
            raise FileNotFoundError("The audio workflow requires the audio embedding shards.")
        workflows["audio"] = AudioEnsemble(catalog, args.threads, audio=embeddings)
        names["audio"] = workflows["audio"].feature_names
        details["audio"] = {"usable_catalog_tracks": int(np.count_nonzero(embeddings.magnitude)),
                            "catalog_dimensions": embeddings.vectors.shape[1]}
    if "sknn" in args.workflows:
        from .sknn import SessionKNN

        workflows["sknn"] = SessionKNN(retriever)
        names["sknn"] = workflows["sknn"].feature_names

    experiments = {"control": (), **{name: (name,) for name in workflows}}
    if len(workflows) > 1:
        experiments["ensemble"] = tuple(workflows)
    stages = WorkflowRows(retriever, workflows, names, args.threads)
    heldout = list(stages.build(validation, "Validation"))
    training = list(stages.build(rank_train, "Ranking training"))
    results = {}
    best_name, best_score, best_ranker = None, -1.0, None
    for name, enabled in experiments.items():
        print(f"Evaluating {name}", flush=True)
        model = control if not enabled else fit_ranker(stages.variant(training, enabled), rank_train, args.threads,
                                                       args.iterations, args.seed, stages.model_features(enabled))
        rows = list(stages.variant(heldout, enabled))
        metrics, _ = evaluate(validation, rows, model_scores(model, rows, args.threads), (1.0,))
        results[name] = metrics[1.0]
        score = results[name]["overall"]["score"]
        print(f"{name} validation: {results[name]['overall']}", flush=True)
        if score > best_score:
            best_name, best_score, best_ranker = name, score, model
    del training, heldout
    report = {
        "selected": best_name, "validation": results, "workflow_details": details,
        "dataset": {"catalog_tracks": len(catalog.ids), "retrieval_playlists": matrix.shape[0],
                    "retrieval_interactions": matrix.nnz, "unique_normalized_titles": len(set(titles) - {""}),
                    "collaborative_tracks": int(np.count_nonzero(catalog.collaborative.magnitude)),
                    "rank_train": len(rank_train), "validation": dict(Counter(query.scenario for query in validation)),
                    "test": dict(Counter(query.scenario for query in test))},
        "candidate_budget": args.candidates,
    }
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    best_ranker.save_model(str(args.output / "ranker.txt"))

    enabled = experiments[best_name]
    selected = WorkflowRows(retriever, {name: workflows[name] for name in enabled}, names, args.threads)
    def predictions():
        rows = selected.variant(selected.build(test, "Test"), enabled)
        while block := list(islice(rows, 128)):
            for (ids, _, _), scores in zip(block, model_scores(best_ranker, block, args.threads), strict=True):
                yield ranking(ids, scores)

    print(f"Selected {best_name} at {best_score:.6f}", flush=True)
    write_submission(args.output / "submission.csv", test, predictions(), catalog)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Local directory of Parquet inputs.")
    parser.add_argument("--output", type=Path, default=Path("artifacts/ensemble"))
    parser.add_argument("--reference", type=Path, default=Path("artifacts/fm-transformer-rerank"))
    parser.add_argument("--reference-checkpoint", type=Path, default=Path("artifacts/fm-transformer/fm_transformer.pt"))
    parser.add_argument("--transformer-checkpoint", type=Path)
    parser.add_argument("--transformer-playlists", type=int, default=200_000)
    parser.add_argument("--transformer-epochs", type=int, default=3)
    parser.add_argument("--workflows", nargs="+", choices=("title", "transformer", "audio", "sknn"),
                        default=("title", "transformer", "audio"))
    parser.add_argument("--rank-playlists", type=int, default=5000)
    parser.add_argument("--validation-playlists", type=int, default=1000)
    parser.add_argument("--candidates", type=int, default=950)
    parser.add_argument("--iterations", type=int, default=120)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.candidates < 50 or min(args.threads, args.rank_playlists, args.validation_playlists, args.iterations) < 1:
        parser.error("Use positive sizes and at least 50 candidates.")
    run(args)


if __name__ == "__main__":
    main()
