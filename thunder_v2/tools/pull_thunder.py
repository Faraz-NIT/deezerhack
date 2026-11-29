"""Copy the selected Thunder workflow with pinned SSH, resume and SHA-256 checks."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path, PurePosixPath
import shutil
import shlex
import subprocess
import time


BLOCKS = ("cooc", "nn", "ver", "seqsc", "xenc", "xenc2", "prf", "nn2", "nn2s", "dnn", "dhy")
TAG = "v3+" + "+".join(BLOCKS) + "_t3"
REPLAY = ["feat/v3_features.json", "feat/v3_test_X.npy", "feat/v3_test_cand.npy", "feat/item_stats.npz",
          "proc/test_meta.parquet", "proc/test_indices.npy", "proc/test_indptr.npy", "proc/track_ids.parquet",
          "sub/v3t3.csv", f"feat/{TAG}_r3.json", f"feat/{TAG}_r3_metrics.json"]
REPLAY += [name for block in BLOCKS for name in (f"feat/v3_{block}_features.json", f"feat/v3_test_{block}.npy")]
VALIDATION = ["proc/holdout.npz", f"feat/{TAG}_val_cand.npy", f"feat/{TAG}_val_pred.npy"]
WEIGHTS = ["nn/out/model.pt", "nn/out_v2/model_0.pt", "nn/out_v2/model_1.pt", "nn/out_mm/model.pt",
           "xenc/v3_main_A.pt", "xenc/v3_main_B.pt", *(f"xenc/v3_x2a_f{i}of5_s0.pt" for i in range(5))]
GROUPS = {"replay": REPLAY, "validation": VALIDATION, "weights": WEIGHTS}
TRANSFER_ORDER = ("source", "validation", "replay", "weights", "title_weights", "experimental", "processed")


REMOTE_INVENTORY = r'''
from hashlib import file_digest
from importlib import metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

root = Path(sys.argv[1]).resolve()
requested = json.loads(sys.argv[2])
paths = {name: group for group, files in requested.items() for name in files}
for name in list(paths):
    if not (root / name).is_file():
        raise FileNotFoundError(root / name)

for name in ('code','nn','xenc','seq','title','rk'):
    for path in (root/name).rglob('*'):
        if not path.is_file(): continue
        rel = path.relative_to(root)
        if any(part.startswith('.') or part == '__pycache__' for part in rel.parts): continue
        if path.name in {'credentials.json','secrets.json','token.json','thunder_token'}: continue
        if path.suffix in {'.py','.sh','.md','.json','.jsonl','.txt'} and path.stat().st_size < 20_000_000:
            paths.setdefault(rel.as_posix(), 'source')
for name in ('rank3_t3.log','stage1_v3.log','pipe_v3.log','job_t1.log','job_t2.log'):
    if (root/name).is_file(): paths.setdefault(name, 'source')
for path in (root/'proc').iterdir():
    if path.is_file() and path.suffix in {'.npy','.npz','.parquet','.json'}:
        paths.setdefault(path.relative_to(root).as_posix(), 'processed')
for path in (root/'xenc').glob('v3_x3a_f*of5_s0.pt'):
    paths.setdefault(path.relative_to(root).as_posix(), 'experimental')
for name in ('title/out/model/model.safetensors','title/out/model/content_tower.pt',
             'title/model_v2/model.safetensors','title/model_v2/content_tower.pt'):
    path = root/name
    if path.is_file(): paths.setdefault(name, 'title_weights')

priority = ('replay','validation','weights','source','title_weights','experimental','processed')
files, hashes = [], {}
for name, group in sorted(paths.items(), key=lambda row: (priority.index(row[1]), row[0])):
    path = root/name
    if not path.resolve().is_relative_to(root): raise ValueError(f'Out-of-tree artifact: {name}')
    stat = path.stat()
    key = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    if key not in hashes:
        with path.open('rb') as stream:
            hashes[key] = file_digest(stream, 'sha256').hexdigest()
    current = path.stat()
    if (stat.st_size, stat.st_mtime_ns, stat.st_ino) != (current.st_size, current.st_mtime_ns, current.st_ino):
        raise ValueError(f'Artifact changed while reading it: {name}')
    files.append({'path':name,'group':group,'bytes':stat.st_size,'sha256':hashes[key]})
packages = {}
for package in ('numpy','scipy','pyarrow','torch','xgboost','transformers','sentence-transformers',
                'triton','cupy-cuda12x','cupy-cuda13x','pandas','scikit-learn','faiss-gpu','faiss-cpu','polars'):
    try: packages[package] = metadata.version(package)
    except metadata.PackageNotFoundError: pass
try:
    gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'], text=True).splitlines()
except (OSError, subprocess.CalledProcessError):
    gpu = []
print(json.dumps({'remote_root':str(root),'runtime':{'python':platform.python_version(),
                  'platform':platform.platform(),'packages':packages,'gpu':gpu},'files':files}))
'''


def protocol(args):
    return ["ssh", "-C", "-p", str(args.port), "-i", str(args.key),
            "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
            "-o", "ServerAliveInterval=20", "-o", "ServerAliveCountMax=3",
            "-o", "UserKnownHostsFile=" + str(args.known_hosts), "-o", "StrictHostKeyChecking=yes", args.host]


def get_manifest(args, ssh):
    manifest_path = args.output / "SOURCE_MANIFEST.json"
    if manifest_path.is_file() and not args.refresh:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    command = shlex.join(["python3", "-", args.remote_root, json.dumps(GROUPS, separators=(",", ":"))])
    result = subprocess.run([*ssh, command], input=REMOTE_INVENTORY.encode(), stdout=subprocess.PIPE, check=True)
    manifest = json.loads(result.stdout)
    if manifest["remote_root"] != args.remote_root:
        raise ValueError("The remote inventory has an unexpected root.")
    temporary = manifest_path.with_suffix(".json.part")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest_path)
    return manifest


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def local_path(entry, destination):
    relative = PurePosixPath(entry["path"])
    if relative.is_absolute() or ".." in relative.parts or any(":" in part or "\\" in part for part in relative.parts):
        raise ValueError(f"Invalid manifest file path: {relative}")
    local = destination.joinpath(*relative.parts)
    if not local.resolve().is_relative_to(destination.resolve()):
        raise ValueError(f"Destination is outside the recovery folder: {local}")
    return local


REMOTE_STREAM = r'''
from pathlib import Path
import shutil
import sys

root = Path(sys.argv[1]).resolve()
for name, size, offset in PLAN:
    path = (root/name).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size != size:
        raise ValueError(f'Artifact changed since inventory: {name}')
    with path.open('rb') as stream:
        stream.seek(offset)
        shutil.copyfileobj(stream, sys.stdout.buffer, 1_048_576)
sys.stdout.buffer.flush()
'''


def copy_stream(ssh, remote_root, pending):
    plan = [(entry["path"], entry["bytes"], count) for entry, _, _, count in pending]
    command = shlex.join(["python3", "-", remote_root])
    code = ("PLAN = " + repr(plan) + "\n" + REMOTE_STREAM).encode()
    with subprocess.Popen([*ssh, command], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        try:
            child.stdin.write(code)
            child.stdin.close()
            for entry, local, part, count in pending:
                local.parent.mkdir(parents=True, exist_ok=True)
                last = count
                with part.open("ab") as stream:
                    while count < entry["bytes"]:
                        block = child.stdout.read(min(1_048_576, entry["bytes"] - count))
                        if not block:
                            raise ConnectionError(f"Stream ended at {count:,} bytes of {entry['path']}.")
                        stream.write(block)
                        count += len(block)
                        if count - last >= 256 * 1024**2:
                            print(f"Transferring {entry['path']}: {count / 1024**3:.2f}/{entry['bytes'] / 1024**3:.2f} GiB", flush=True)
                            last = count
                if digest(part) != entry["sha256"]:
                    raise ValueError(f"Transfer hash mismatch: {part}")
                part.replace(local)
                print(f"Verified {entry['path']} ({entry['bytes']:,} bytes)", flush=True)
            if child.stdout.read(1) or child.wait() != 0:
                raise ConnectionError("The remote transfer did not close cleanly.")
        finally:
            if child.poll() is None:
                child.terminate()


def prepare(entries, destination, trusted):
    pending = []
    aliases = []
    by_hash = {}
    for entry in entries:
        local = local_path(entry, destination)
        key = entry["sha256"], entry["bytes"]
        part = local.with_name(local.name + ".part")
        if local.is_file():
            if local not in trusted:
                if local.stat().st_size != entry["bytes"] or digest(local) != entry["sha256"]:
                    raise ValueError(f"Existing file does not match the manifest: {local}")
                trusted.add(local)
            by_hash[key] = local
            if part.is_file() and part.stat().st_size == 0:
                part.unlink()
            continue
        if key in by_hash:
            aliases.append((by_hash[key], local, part))
            continue
        by_hash[key] = local
        count = part.stat().st_size if part.exists() else 0
        if count > entry["bytes"]:
            raise ValueError(f"Partial file exceeds the source size: {part}")
        pending.append((entry, local, part, count))
    return pending, aliases


def restore_aliases(aliases):
    for source, local, part in aliases:
        local.parent.mkdir(parents=True, exist_ok=True)
        try:
            local.hardlink_to(source)
        except OSError:
            shutil.copyfile(source, part)
            part.replace(local)
        if part.is_file() and part.stat().st_size == 0:
            part.unlink()
        print(f"Restored byte-identical alias {local.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--known-hosts", type=Path, required=True)
    parser.add_argument("--remote-root", default="/home/ubuntu/dz")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--groups", nargs="+", default=["replay", "validation", "weights", "source", "title_weights", "experimental"],
                        choices=["replay", "validation", "weights", "source", "title_weights", "experimental", "processed"])
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    if args.retries < 1:
        parser.error("Use at least one transfer attempt.")
    args.output.mkdir(parents=True, exist_ok=True)
    ssh = protocol(args)
    manifest = get_manifest(args, ssh)
    entries = [entry for entry in manifest["files"] if entry["group"] in args.groups]
    entries.sort(key=lambda row: (TRANSFER_ORDER.index(row["group"]), row["bytes"], row["path"]))
    trusted = set()
    for attempt in range(1, args.retries + 1):
        pending, aliases = prepare(entries, args.output / "dz", trusted)
        remaining = sum(entry["bytes"] - count for entry, _, _, count in pending)
        print(f"Attempt {attempt}: {len(pending)} files need transfer, {remaining / 1024**3:.2f} GiB remaining", flush=True)
        try:
            if pending:
                copy_stream(ssh, manifest["remote_root"], pending)
            restore_aliases(aliases)
            break
        except (ConnectionError, BrokenPipeError) as error:
            if attempt == args.retries:
                parser.exit(1, f"Transfer interrupted: {error}\nVerified and partial files were kept.\n")
            print(f"Connection interrupted. Retrying from the last saved byte. {error}", flush=True)
            time.sleep(min(10 * attempt, 30))
    print(f"Verified {len(entries)} files against the live Thunder manifest.", flush=True)


if __name__ == "__main__":
    main()
