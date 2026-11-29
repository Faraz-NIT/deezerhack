"""Test equal-cost MLP snapshot schedules by replacing only one ensemble member."""

import argparse
import json
from math import ceil, cos, pi
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from bag_wider_interest import select_rows
from cache_interest_width_heads import digest, update_manifest, write_panel
from directional_sequence_control import export, score
from export_interest_union import load_near
from publish_bag_heads import FILES, csv_digest, replace_heads
from select_ranker_library import CatalogJoinedStore, LIBRARY, Library, TABULAR_DIR, rank
from train_dart_interest import RESERVE, frozen, validate
from train_harmonic_lambdamart import DEVELOPMENT, FIT_WINDOWS, paired_interval
from train_tabm_interest import Anchor, Predictor, TabularRanker, ranking_loss, training_slates


ARMS = ("cosine_last", "cosine_mean", "cosine_swa", "monotone_last", "monotone_mean")
TRACES = ("cosine", "monotone")
MEMBER_MASS = .15 / len(LIBRARY)
SEED = 72521
CYCLES = 3
PEAK = .00035
FLOOR = .000015


def rate(step, span):
    return FLOOR + .5 * (PEAK - FLOOR) * (1 + cos(pi * step / max(1, span - 1)))


def snapshot_path(output, trace, epoch):
    return output / f"{trace}_end{epoch}.pt"


def model_from_state(state, device):
    model = TabularRanker(state["knots"].cpu().numpy(), 1).to(device)
    model.load_state_dict(state)
    return model


def fit(args):
    start = monotonic()
    device = torch.device(args.device)
    fusion = CatalogJoinedStore(args.root, args.catalog_limit)
    anchor = Anchor(args.root, args.threads)
    original = args.root / TABULAR_DIR / "mlp.pt"
    state = torch.load(original, map_location="cpu", weights_only=True)
    width = int(state["width"])
    if state["members"] != 1 or width != 160:
        raise ValueError("The archived one-member MLP checkpoint has changed.")
    source = np.concatenate([np.arange(start, end) for start, end in FIT_WINDOWS])
    rows = np.sort(np.random.default_rng(SEED).choice(source, args.fit, replace=False))
    arrays, _ = training_slates(fusion, anchor, rows, width)
    tensors = tuple(torch.as_tensor(array, device=device) for array in arrays)
    del arrays
    total_epochs = CYCLES * args.cycle_epochs
    per_epoch = ceil(len(rows) / args.batch)
    span = args.cycle_epochs * per_epoch
    cuts = list(range(args.cycle_epochs, total_epochs + 1, args.cycle_epochs))
    print(f"Prepared {len(rows):,} same-shape OOF slates for both schedules in {monotonic() - start:.0f}s", flush=True)
    histories = {}
    for trace in TRACES:
        torch.manual_seed(SEED)
        model = model_from_state(state["model"], device)
        optim = torch.optim.AdamW(model.parameters(), lr=PEAK, weight_decay=.02)
        step = 0
        history, saved, snapshots = [], [], []
        for epoch in range(total_epochs):
            order = torch.randperm(len(rows), device=device, generator=torch.Generator(device=device).manual_seed(SEED + epoch))
            losses = []
            for batch in order.split(args.batch):
                values, labels, margin, weights = (t[batch] for t in tensors)
                schedule = rate(step % span, span) if trace == "cosine" else rate(step, total_epochs * per_epoch)
                optim.param_groups[0]["lr"] = schedule
                optim.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss = ranking_loss(model(values), margin, labels, weights)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optim.step()
                losses.append(loss.detach())
                step += 1
            history.append(float(torch.stack(losses).mean()))
            print(f"{trace} epoch {epoch + 1}/{total_epochs} loss {history[-1]:.7f}", flush=True)
            if epoch + 1 in cuts:
                data = {k: v.detach().to(device="cpu", copy=True) for k, v in model.state_dict().items()}
                location = snapshot_path(args.output, trace, epoch + 1)
                torch.save(data, location)
                saved.append(location.name)
                snapshots.append(data)
        if step != total_epochs * per_epoch:
            raise ValueError("The matched optimization schedules used different update counts.")
        histories[trace] = {"steps": step, "loss": history, "models": saved}
        if trace == "cosine":
            mean = snapshots[-1].copy()
            for key, _ in model.named_parameters():
                mean[key] = torch.stack([snap[key] for snap in snapshots]).mean(dim=0)
            torch.save(mean, args.output / "cosine_swa.pt")
    info = {"warm_source": str(original), "warm_source_sha256": digest(original), "width": width,
            "catalog_limit": args.catalog_limit, "fit_windows": FIT_WINDOWS, "queries": len(rows), "seed": SEED,
            "data_fields": 91, "epochs": total_epochs, "snapshot_epochs": cuts, "schedule_peak": PEAK,
            "schedule_floor": FLOOR, "batch": args.batch, "histories": histories,
            "member_weight": MEMBER_MASS, "seconds": monotonic() - start}
    update_manifest(args.output / "training.json", info)


class SnapshotLibrary(Library):
    def __init__(self, args, only=None):
        super().__init__(args)
        self.device = torch.device(args.device)
        self.info = json.loads((args.output / "training.json").read_text())
        if self.info["catalog_limit"] != args.catalog_limit or self.info["width"] != 160:
            raise ValueError("Snapshot fit used a different official catalog or candidate width.")
        self.alias = {"cosine_last": tuple(self.info["histories"]["cosine"]["models"][-1:]),
                      "cosine_mean": tuple(self.info["histories"]["cosine"]["models"]),
                      "cosine_swa": ("cosine_swa.pt",),
                      "monotone_last": tuple(self.info["histories"]["monotone"]["models"][-1:]),
                      "monotone_mean": tuple(self.info["histories"]["monotone"]["models"])}
        if only is not None:
            self.alias = {name: paths for name, paths in self.alias.items() if name == only}
        files = {name for wave in self.alias.values() for name in wave}
        self.snapshots = {name: Predictor(model_from_state(torch.load(args.output / name, map_location="cpu", weights_only=True),
                                                            self.device), self.device) for name in sorted(files)}

    def dependencies(self):
        return [*super().dependencies(), *(self.args.output / name for name in self.snapshots), self.args.output / "training.json"]

    def query_scores(self, frame, ptr):
        scores = super().query_scores(frame, ptr)
        _, offsets, indices = scores["mlp"]
        source = self.anchor.inplace_predict(np.ascontiguousarray(frame[:, :52]), iteration_range=(0, 48), predict_type="margin")
        subset = frame[indices]
        margins = source[indices]
        corrections = {name: model.predict(subset, margins, offsets) for name, model in self.snapshots.items()}
        for name, paths in self.alias.items():
            scores[name] = np.mean([corrections[path] for path in paths], axis=0), offsets, indices
        return scores


def profile(arm):
    return tuple(arm if branch == "mlp" and arm != "frozen" else branch for branch in LIBRARY)


def select_panel(args, parent, predecessor, near, name):
    target = frozen(args, name, parent, near)
    source_args = argparse.Namespace(heads=args.spectral, catalog_limit=args.catalog_limit)
    source = frozen(source_args, name, predecessor, near)
    for name in ("rows", "scenario", "seed_ptr", "seed_idx", "near_ids", "near_scores", "near_weights"):
        if not np.array_equal(target[name], source[name]):
            raise ValueError(f"The original and winning source differ in {name}.")
    return source, target


def forecast(library, near, source, target, *, original, arms, store_heads=None):
    bank = library.build(source, original=original, profiles={arm: profile(arm) for arm in arms})
    results = {arm: rank(source, data, near, np.full(len(LIBRARY), MEMBER_MASS),
                        restore=store_heads if len(arms) == 1 else None) for arm, data in bank.items()}
    if "frozen" in results and not np.array_equal(results["frozen"], target["final_ids"]):
        raise ValueError("The unchanged six-source library did not replay every frozen parent top-50 row.")
    return results


def compare(args, library, near, parent, predecessor):
    start = monotonic()
    source, frozen_parent = select_panel(args, parent, predecessor, near, "development_60000_65000.npz")
    source, frozen_parent = (select_rows(panel, DEVELOPMENT[0], DEVELOPMENT[2]) for panel in (source, frozen_parent))
    arms = ("frozen", *ARMS)
    development_stage = forecast(library, near, source, frozen_parent, original=False, arms=arms)
    split = source["rows"] < DEVELOPMENT[1]
    development = {arm: [score(frozen_parent, top, part)["overall"] for part in (split, ~split)]
                   for arm, top in development_stage.items()}
    winner = max(arms, key=lambda name: (development[name][0]["score"], name == "frozen"))
    confirmed = winner != "frozen" and development[winner][1]["score"] > development["frozen"][1]["score"]
    print(f"Development chose {winner}, confirmed {confirmed}", flush=True)
    report = {"parent_heads": str(args.heads), "spectral_predecessor_heads": str(args.spectral),
              "parent_score": args.parent_score, "selected": winner, "confirmed": confirmed,
              "training": library.info, "model_order": LIBRARY, "mlp_replacement_weight": MEMBER_MASS,
              "development": development, "selection_rows": list(DEVELOPMENT[:2]), "confirmation_rows": list(DEVELOPMENT[1:]),
              "models": {str(path): digest(path) for path in library.dependencies()}}
    output = args.output / "metrics.json"
    update_manifest(output, report)
    source, parent_fixed = select_panel(args, parent, predecessor, near, "validation.npz")
    fixed = forecast(library, near, source, parent_fixed, original=True, arms=arms)
    for top in fixed.values():
        validate(args, parent_fixed, top)
    report["validation"] = {arm: score(parent_fixed, top) for arm, top in fixed.items()}
    if abs(report["validation"]["frozen"]["overall"]["score"] - args.parent_score) > 1e-12:
        raise ValueError("Original parent score changed during controlled MLP replacement.")
    report["promoted"] = bool(confirmed and report["validation"][winner]["overall"]["score"] > args.parent_score)
    report["paired_score_delta_bootstrap"] = {name: paired_interval(parent_fixed, fixed["frozen"], top)
                                               for name, top in fixed.items() if name != "frozen"}
    report["paired_score_delta_bootstrap"]["cosine_minus_monotone_mean"] = paired_interval(parent_fixed, fixed["monotone_mean"], fixed["cosine_mean"])
    report["seconds"] = monotonic() - start
    np.savez_compressed(args.output / "validation_top50.npz", rows=parent_fixed["rows"], **fixed)
    update_manifest(output, report)
    print(json.dumps({name: item["overall"] for name, item in report["validation"].items()}), flush=True)
    if RESERVE in parent["files"]:
        source, frozen_parent = select_panel(args, parent, predecessor, near, RESERVE)
        prediction = forecast(library, near, source, frozen_parent, original=False, arms=arms)
        report["reserve"] = {"used_for_selection": False, "results": {name: score(frozen_parent, top)["overall"]
                                                                    for name, top in prediction.items()}}
        update_manifest(output, report)
    if report["promoted"]:
        source, target = select_panel(args, parent, predecessor, near, "test.npz")
        catalog, playlists = library.test(source)
        top = forecast(library, near, source, target, original=True, arms=("frozen", winner))[winner]
        validate(args, target, top)
        path = args.output / "submission.csv"
        check = export(args.root, path, source, top)
        if not check == csv_digest(catalog, playlists, top) == digest(path):
            raise ValueError("Official submission does not reproduce exact snapshot ranking digest.")
        report["submission_sha256"] = check
        update_manifest(output, report)


def publish(args, parent, predecessor, near, report):
    if not report.get("promoted") or not report.get("submission_sha256"):
        raise ValueError("Only a confirmed, fully exported snapshot winner can replace the parent.")
    library = SnapshotLibrary(args, only=report["selected"])
    args.successor.mkdir(parents=True, exist_ok=False)
    manifest = {"schema_version": 1, "complete": False, "metadata_count": args.catalog_limit,
                "parent_manifest": str(args.heads / "manifest.json"), "parent_manifest_sha256": digest(args.heads / "manifest.json"),
                "predecessor_manifest": str(args.spectral / "manifest.json"), "predecessor_manifest_sha256": digest(args.spectral / "manifest.json"),
                "selection_rows": report["selection_rows"], "confirmation_rows": report["confirmation_rows"],
                "validation_score": report["validation"][report["selected"]]["overall"]["score"],
                "test_sha256": report["submission_sha256"], "selected": report["selected"],
                "models": {str(path): digest(path) for path in library.dependencies()},
                "attention_gate_fit_rows": [60_000, 62_000], "recipe": str(args.output / "metrics.json"),
                "sparse_actions": "Exact frozen parent weights and candidate IDs", "files": {}}
    for name in FILES:
        source, target = select_panel(args, parent, predecessor, near, name)
        is_test = name == "test.npz"
        if is_test:
            catalog, playlists = library.test(source)
        heads = []
        final = forecast(library, near, source, target, original=is_test or name == "validation.npz",
                         arms=(report["selected"],), store_heads=heads)[report["selected"]]
        validate(args, target, final)
        replace_heads(target, heads, final)
        if is_test:
            if csv_digest(catalog, playlists, final) != manifest["test_sha256"]:
                raise ValueError("Published snapshot does not reproduce the official CSV checksum.")
            target["submission_sha256"] = np.asarray(manifest["test_sha256"])
        path = args.successor / name
        measured = write_panel(path, target, near, None if is_test else library.store,
                               manifest["validation_score"] if name == "validation.npz" else None)
        manifest["files"][name] = {"rows": [int(target["rows"][0]), int(target["rows"][-1]) + 1],
                                   "sha256": digest(path), "score": measured, "mode": "test" if is_test else "labelled"}
        if name == RESERVE:
            manifest["files"][name]["selection_allowed"] = False
        update_manifest(args.successor / "manifest.json", manifest)
        if is_test:
            library.store = CatalogJoinedStore(args.root, args.catalog_limit)
    manifest["complete"] = True
    update_manifest(args.successor / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "compare", "publish"))
    parser.add_argument("--root", type=Path, default=Path.home() / "dz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--heads", type=Path)
    parser.add_argument("--spectral", type=Path)
    parser.add_argument("--parent-score", type=float)
    parser.add_argument("--catalog-limit", type=int, required=True)
    parser.add_argument("--successor", type=Path)
    parser.add_argument("--fit", type=int, default=18_000)
    parser.add_argument("--cycle-epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=80)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if not 1000 <= args.fit <= 70_000 or min(args.batch, args.cycle_epochs) <= 0 or args.catalog_limit <= 50:
        parser.error("Invalid sample, catalog or epoch dimensions")
    torch.set_num_threads(args.threads)
    if args.mode == "fit":
        args.output.mkdir(parents=True, exist_ok=False)
        fit(args)
        return
    if args.heads is None or args.spectral is None or args.parent_score is None:
        parser.error("Evaluation needs current equal and spectral predecessor manifests and validated parent score")
    parent = json.loads((args.heads / "manifest.json").read_text())
    predecessor = json.loads((args.spectral / "manifest.json").read_text())
    if parent["validation_score"] != args.parent_score or parent["metadata_count"] != args.catalog_limit:
        raise ValueError("Checkpoint selection or catalog scope changed.")
    if parent["parent_manifest_sha256"] != digest(args.spectral / "manifest.json"):
        raise ValueError("The equal-library checkpoint uses a different spectral predecessor.")
    near = load_near(args.root)
    if args.mode == "compare":
        compare(args, SnapshotLibrary(args), near, parent, predecessor)
    else:
        if args.successor is None:
            parser.error("Publication requires a distinct successor directory")
        publish(args, parent, predecessor, near, json.loads((args.output / "metrics.json").read_text()))


if __name__ == "__main__":
    main()
