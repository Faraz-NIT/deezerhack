"""Compare fixed score blends of the parallel Deezer experiments."""

import argparse
from importlib import import_module
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from .ranker_search import CachedSplit, evaluate_blend, validation_metrics


def load_models(components):
    models = {}
    for name, config in components.items():
        path = Path(config["spec"])
        if config["module"] == "lightgbm":
            booster = lgb.Booster(model_file=str(path))
            width = booster.num_feature()
            if booster.feature_name() != config["feature_names"][:width]:
                raise ValueError(f"The cached features do not match {path}.")

            def predict(ids, features, fusion, scenario, reference, model=booster):
                return model.predict(features, raw_score=True, num_threads=1)

        else:
            predict = import_module(config["module"]).load_predictor(path)
            width = config["width"]
        models[name] = predict, width
    return models


def component_scores(models, ids, features, fusion, scenario, reference):
    scores = {name: model(ids, features[:, :width], fusion, scenario, reference)
              for name, (model, width) in models.items()}
    return {"reference": reference, **scores}


def mix(scores, mixture, offsets, method):
    if method == "cutoff":
        return evaluate_blend(scores, mixture, offsets)
    combined = np.empty(len(scores["reference"]), dtype=np.float64)
    for lo, hi in zip(offsets[:-1], offsets[1:], strict=True):
        combined[lo:hi] = 0
        for name, weight in mixture:
            values = scores[name][lo:hi]
            combined[lo:hi] += weight * (values - values.mean()) / max(float(values.std()), 1e-8)
    return combined


def load_predictor(spec_path):
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    models = load_models(spec["components"])

    def predict(ids, features, fusion, scenario, reference):
        scores = component_scores(models, ids, features, fusion, scenario, reference)
        return mix(scores, spec["mixture"], (0, len(ids)), spec["method"])

    return predict


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    split = CachedSplit.read(args.cache, "validation")
    feature_names = json.loads((args.base / "meta.json").read_text(encoding="utf-8"))["feature_names"]
    options = {}
    for component in args.component:
        name, module, spec = component.split("=", 2)
        options[name] = {"module": module, "spec": spec, "feature_names": feature_names,
                         "width": split.features.shape[1] if name in ("motif", *args.full_width) else len(feature_names)}
    models = load_models(options)
    predictions = {name: np.empty_like(split.reference) for name in ("reference", *models)}
    for query, (lo, hi) in enumerate(zip(split.offsets[:-1], split.offsets[1:], strict=True)):
        scores = component_scores(models, split.ids[lo:hi], split.features[lo:hi], split.fusion[lo:hi],
                                  str(split.scenario[query]), split.reference[lo:hi])
        for name, values in scores.items():
            predictions[name][lo:hi] = values

    best = (-1.0, None)
    reports = {}
    subsets = [tuple(models), *(tuple(i for i in models if i != excluded) for excluded in models)]
    for subset in dict.fromkeys(subsets):
        if not subset:
            continue
        for method in ("cutoff", "standardized"):
            for prior in (0.0, 0.35):
                mixture = [(name, (1 - prior) / len(subset)) for name in subset]
                if prior:
                    mixture.append(("reference", prior))
                scores = mix(predictions, mixture, split.offsets, method)
                metrics = validation_metrics(split, scores)
                key = f"{method}-{'+'.join(subset)}-ref-{prior:.2f}"
                reports[key] = metrics
                score = metrics["overall"]["score"]
                print(f"{key}: {score:.8f}", flush=True)
                if score > best[0]:
                    best = (score, key)
                    winner = {"method": method, "mixture": mixture, "components": {name: options[name] for name in subset}}
                    (args.output / "recipe.json").write_text(json.dumps(winner, indent=2) + "\n", encoding="utf-8")
                    np.save(args.output / "validation_scores.npy", scores, allow_pickle=False)
    report = {"selected": best[1], "trials": reports}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/parallel/cache"))
    parser.add_argument("--base", type=Path, default=Path("artifacts/parallel/cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/parallel/blend"))
    parser.add_argument("--component", action="append", required=True, metavar="NAME=MODULE=SPEC")
    parser.add_argument("--full-width", action="append", default=[], metavar="NAME")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
