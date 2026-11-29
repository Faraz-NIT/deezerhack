"""Save a verified promoted ranking overlay alongside its immutable parent checkpoint."""

import argparse
from hashlib import file_digest
import io
import json
import os
from pathlib import Path
import tarfile
from tempfile import NamedTemporaryFile


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def run(args):
    root = args.root.resolve()
    parent = args.parent.resolve(strict=True)
    if parent.parent != root / "checkpoints" or digest(parent) != args.parent_sha:
        raise ValueError("The saved parent checkpoint does not match the experiment")
    paths = sorted({path.resolve(strict=True) for path in [args.metrics, args.csv, *args.include]})
    if any(not p.is_file() or not p.is_relative_to(root) for p in paths):
        raise ValueError("Archive members must be files inside the project")
    metrics = json.loads(args.metrics.read_text())
    best = metrics
    if args.metric_key.startswith("/"):
        fields = [field.replace("~1", "/").replace("~0", "~") for field in args.metric_key[1:].split("/")]
    else:
        fields = args.metric_key.split(".")
    for field in fields:
        best = best[field]
    if set(("recall", "ndcg", "score")) - best.keys() or best["score"] <= args.parent_score:
        raise ValueError("This result did not improve on the parent")
    score = 2 * best["ndcg"] * best["recall"] / (best["ndcg"] + best["recall"])
    if abs(score - best["score"]) > 1e-10:
        raise ValueError("Reported harmonic score disagrees with the component metrics")
    with args.csv.open(encoding="utf-8", newline="") as stream:
        if stream.readline().rstrip() != "playlist_id,rank,track_id":
            raise ValueError("Invalid submission header")
        seen = set()
        for index, line in enumerate(stream):
            playlist, rank, track = line.rstrip("\r\n").split(",")
            expected = index % 50 + 1
            if expected == 1:
                if playlist in seen:
                    raise ValueError("Duplicate playlist")
                seen.add(playlist)
                group, songs = playlist, set()
            if playlist != group or int(rank) != expected or not track or track in songs:
                raise ValueError("Invalid order or duplicate song")
            songs.add(track)
        if len(seen) != 7000 or index + 1 != 350000:
            raise ValueError("Incomplete submission")
    hashes = {p.relative_to(root).as_posix(): digest(p) for p in paths}
    csv_hash = hashes[args.csv.resolve().relative_to(root).as_posix()]
    if csv_hash != args.csv_sha:
        raise ValueError("CSV differs from the scoring run")
    manifest = {"parent": parent.name, "parent_sha256": args.parent_sha, "parent_score": args.parent_score,
                "validation": best, "metric_key": args.metric_key, "metrics": args.metrics.resolve().relative_to(root).as_posix(),
                "submission_sha256": csv_hash, "sha256": hashes, "replay": args.replay}
    dest = parent.parent / f"{args.name}-val{score:.8f}.tar.gz"
    with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        stage = Path(tmp.name)
    try:
        with tarfile.open(stage, "w:gz", compresslevel=1) as archive:
            for key in hashes:
                archive.add(root / key, arcname=key, recursive=False)
            raw = json.dumps(manifest, indent=2).encode()
            info = tarfile.TarInfo("CHECKPOINT.json")
            info.size = len(raw)
            archive.addfile(info, io.BytesIO(raw))
        with tarfile.open(stage) as archive:
            for key, expected in hashes.items():
                if file_digest(archive.extractfile(key), "sha256").hexdigest() != expected:
                    raise ValueError(f"Checksum mismatch inside archive for {key}")
        if dest.exists():
            with tarfile.open(dest) as existing:
                if json.load(existing.extractfile("CHECKPOINT.json")) != manifest:
                    raise FileExistsError(dest)
        else:
            os.link(stage, dest)
        print(json.dumps({"archive": str(dest), "sha256": digest(dest), "files": len(hashes), "score": score}))
    finally:
        stage.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    for name in ("parent", "metrics", "csv"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("name", "parent-sha", "csv-sha", "metric-key", "replay"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--parent-score", type=float, required=True)
    p.add_argument("--include", type=Path, nargs="+", required=True)
    run(p.parse_args())
