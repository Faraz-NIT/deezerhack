"""Archive the two verified ensemble heads, their trained parents and replay code."""

import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile


ROOT = Path.home() / "dz"
RESEARCH = Path("experiment_parallel/research_next")
RESIDUAL = Path("experiment_parallel/residual-xenc3")
NEAR = Path("experiment_parallel/goal026/retrieval")
CURRENT = RESEARCH / "scenario/interest_width_ensemble.json"
PREVIOUS = RESEARCH / "cross_transfer/run/metrics.json"


def sha(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads((ROOT / path).read_text())


def checkpoint_files():
    parent = Path(read(RESIDUAL / "recipe.json")["checkpoint"])
    required = {parent, parent.with_name(parent.stem + "_metrics.json"), Path("code/common.py"),
                Path("xenc/v3_xenc3_features.json"), CURRENT, PREVIOUS}
    required.update(Path("xenc") / f"v3_x3a_f{fold}of5_s0.pt" for fold in range(5))
    required.update(RESIDUAL / name for name in
                    ("recipe.json", "metrics.json", "residual.ubj", "validation_ids.npy", "validation_scores.npy"))
    required.update(NEAR / name for name in ("near_duplicate_retrieval.py", "near_duplicate_retrieval.cpp",
                    "near_duplicate_retrieval.so", "near_duplicate_expanded_results.json",
                    "near_duplicate_expanded_shortlists.npz"))
    required.update(RESEARCH / name for name in ("wider-interest/model.ubj", "wider-interest/metrics.json",
                    "wider-union/model.ubj", "wider-union/metrics.json", "multiinterest/ablation/model.ubj",
                    "multiinterest/ablation/recipe.json", "multiinterest/ablation/metrics.json",
                    "multiinterest/adaptive-near/gate.ubj", "multiinterest/adaptive-near/metrics.json",
                    "union-cross-anchored/ranker.pt", "union-cross-anchored/metrics.json",
                    "scenario/width_ensemble.json", "scenario/submission_interest_width_ensemble.csv",
                    "cross_transfer/submission.csv"))
    for pattern in ("feat/v3*features.json", "xenc/v3_x3a_f*of5_s0_metrics.json", "xenc/xenc.py",
                    "xenc/xpairs.py", str(RESEARCH / "scenario/*.py"), str(RESEARCH / "cross_transfer/*.py"),
                    str(RESEARCH / "cross_transfer/correction_cache/*.npz")):
        required.update(path.relative_to(ROOT) for path in ROOT.glob(pattern))
    return sorted(required)


def main():
    current = read(CURRENT)
    previous = read(PREVIOUS)
    best = current["validation"]["blended"]["overall"]
    if abs(best["score"] - 0.2275213750210994) > 1e-12 or current["challenger"] != "wider-interest":
        raise ValueError("Unexpected incumbent recipe")
    if abs(previous["validation"]["transferred"]["overall"]["score"] - 0.22707997863043833) > 1e-12:
        raise ValueError("Unexpected cross-attention reference")
    files = checkpoint_files()
    hashes = {}
    for path in files:
        with (ROOT / path).open("rb") as stream:
            hashes[path.as_posix()] = sha(stream)
    for parent, name in ((current, "scenario/submission_interest_width_ensemble.csv"),
                         (previous, "cross_transfer/submission.csv")):
        if hashes[(RESEARCH / name).as_posix()] != parent["submission_sha256"]:
            raise ValueError(f"CSV checksum differs from its reported run: {name}")
    upstream = {}
    for pattern in ("nn/runB/last.pt", "nn/runC/last.pt", "nn/runM/last.pt", "nn/out/model.pt",
                    "nn/out_v2/*.npy", "nn/out_mm/*.npy", "feat/v3_test*.npy", "feat/v3_holdout*.npy",
                    "feat/item_stats.npz", "proc/*", "xenc/v3_*_xenc3.npy"):
        for path in ROOT.glob(pattern):
            if path.is_file():
                upstream[path.relative_to(ROOT).as_posix()] = path.stat().st_size
    manifest = {"incumbent": CURRENT.as_posix(), "validation": best, "previous": PREVIOUS.as_posix(),
                "sha256": hashes, "external_inputs_on_thunder_bytes": upstream,
                "replay": "Use the archived scenario/blend_union_models.py with --challenger wider-interest "
                          "and the original dz tree. The large upstream model and feature arrays are external. "
                          "Each weight, recipe and submission listed in sha256 is inside this archive."}
    directory = ROOT / "checkpoints"
    directory.mkdir(exist_ok=True)
    output = directory / "wide-interest-val0.22752138.tar.gz"
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stage:
        temporary = Path(stage.name)
    try:
        with tarfile.open(temporary, "w:gz", compresslevel=1) as archive:
            for path in files:
                archive.add(ROOT / path, arcname=path.as_posix(), recursive=False)
            data = json.dumps(manifest, indent=2, sort_keys=True).encode()
            info = tarfile.TarInfo("CHECKPOINT.json")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
        with tarfile.open(temporary, "r:gz") as archive:
            for path, expected in hashes.items():
                if sha(archive.extractfile(path)) != expected:
                    raise ValueError(f"Archive verification failed: {path}")
        if not output.exists():
            os.link(temporary, output)
        else:
            with tarfile.open(output) as existing:
                if json.load(existing.extractfile("CHECKPOINT.json")) != manifest:
                    raise FileExistsError("An unrelated checkpoint already exists")
        with output.open("rb") as stream:
            print(json.dumps({"archive": str(output), "sha256": sha(stream), "files": len(files),
                              "bytes": output.stat().st_size, "metrics": best}), flush=True)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
