"""Combine independently generated ranking features without changing slate rows."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .augment_hard import FIELDS, link_or_copy


def read_meta(cache):
    return json.loads((cache / "meta.json").read_text(encoding="utf-8"))


def verify_row_fields(base, extra, split):
    for field in FIELDS:
        if field == "features":
            continue
        left = base / f"{split}_{field}.npy"
        right = extra / f"{split}_{field}.npy"
        if left.samefile(right):
            continue
        original = np.load(left, mmap_mode="r", allow_pickle=False)
        augmented = np.load(right, mmap_mode="r", allow_pickle=False)
        if original.dtype != augmented.dtype or not np.array_equal(original, augmented):
            raise ValueError(f"{extra} changes the {split} {field} rows.")


def copy_split(stage, base, extensions, split, width, total_width):
    source = base / f"{split}_features.npy"
    baseline = np.load(source, mmap_mode="r", allow_pickle=False)
    if baseline.ndim != 2 or baseline.shape[1] != width:
        raise ValueError(f"The {split} baseline feature shape does not match its metadata.")
    extras = []
    for folder, names in extensions:
        verify_row_fields(base, folder, split)
        candidate = np.load(folder / source.name, mmap_mode="r", allow_pickle=False)
        if candidate.shape != (len(baseline), width + len(names)) or candidate.dtype != baseline.dtype:
            raise ValueError(f"{folder} has a different {split} row count or feature schema.")
        extras.append(candidate)
    out = np.lib.format.open_memmap(stage / source.name, mode="w+", dtype=baseline.dtype,
                                    shape=(len(baseline), total_width))
    for lo in range(0, len(out), 32768):
        hi = min(lo + 32768, len(out))
        out[lo:hi] = np.column_stack((baseline[lo:hi], *(extra[lo:hi, width:] for extra in extras)))
    out.flush()
    del out
    for field in FIELDS:
        if field != "features":
            name = f"{split}_{field}.npy"
            link_or_copy(base / name, stage / name)
    print(f"Joined {len(baseline):,} {split} candidates with {total_width} features", flush=True)


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Use a new output cache: {args.output}")
    meta = read_meta(args.base)
    names = list(meta["feature_names"])
    base_names = tuple(names)
    extensions = []
    for path in args.extra:
        columns = tuple(read_meta(path)["feature_names"])
        if columns[:len(base_names)] != base_names or len(columns) == len(base_names):
            raise ValueError(f"{path} must add features to the exact base schema.")
        additions = columns[len(base_names):]
        if len(set(additions)) != len(additions) or set(additions).intersection(names):
            raise ValueError(f"{path} repeats feature names.")
        extensions.append((path, additions))
        names.extend(additions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        stage = Path(temporary) / "cache"
        stage.mkdir()
        for split in ("validation", "train"):
            copy_split(stage, args.base, extensions, split, len(base_names), len(names))
        meta["feature_names"] = names
        meta["feature_augmentations"] = [str(path) for path, _ in extensions]
        (stage / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        stage.replace(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("artifacts/highscore-large/cache"))
    parser.add_argument("--extra", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/highscore-large-joint/cache"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
