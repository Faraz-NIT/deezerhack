"""Pack or replay the cached native contribution on five frozen parent candidate panels."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from entity_collaboration_ranker import Panel
from export_interest_union import load_near
from export_spectral_playlist import atomically, digest, prepare, validate
from spectral_playlist_graph import PANELS


def fingerprint(*arrays):
    checksum = sha256()
    for value in arrays:
        checksum.update(np.ascontiguousarray(value).view(np.uint8))
    return checksum.hexdigest()


def run(args):
    manifest=json.loads((args.bundle/"manifest.json").read_text())
    attestation={} if args.originals else json.loads((args.bundle/"panel_digests.json").read_text())
    if not manifest["complete"]:
        raise ValueError("Native panels are incomplete")
    near=load_near(args.root)
    for name, rows in PANELS.items():
        filename=name+".npz"
        source=args.parent/filename
        if name=="development_60000_65000" and (args.bundle/"aligned_development_parent.npz").is_file():
            source=args.bundle/"aligned_development_parent.npz"
        panel=Panel(source,rows,labelled=name!="test")
        record=manifest["files"][filename]
        expected_parent = record["parent_sha256"]
        if digest(source)!=expected_parent:
            raise ValueError(f"Original parent differs for {name}")
        cache=args.bundle/(name+"_native.npz")
        if args.originals:
            evidence=args.originals/record["candidate_evidence"]["file"]
            if digest(evidence)!=record["candidate_evidence"]["sha256"]:
                raise ValueError(f"Wrong native evidence for {name}")
            with np.load(evidence) as z:
                if not np.array_equal(z["ids"],panel.frozen) or not np.array_equal(z["parent_scores"],panel.scores):
                    raise ValueError(f"Misaligned native evidence for {name}")
                atomically(cache,{"native":z["native_score"],"rows":rows})
        with np.load(cache) as z:
            if not np.array_equal(z["rows"],rows):
                raise ValueError(f"Wrong roster for {name}")
            result=prepare(panel,None,near,0,manifest["native_amount"],z["native"])
        validate(panel,result,manifest["metadata_count"])
        key=fingerprint(result["ids"],result["scores"],result["final_ids"])
        if args.originals:
            with np.load(args.originals/filename) as original:
                if key!=fingerprint(original["ids"],original["scores"],original["final_ids"]):
                    raise ValueError(f"Candidate replay differs for {name}")
            attestation[name]=key
        elif key!=attestation[name]:
            raise ValueError(f"Portable replay differs for {name}")
        if args.output:
            args.output.mkdir(parents=True,exist_ok=True)
            atomically(args.output/filename,result)
        print(name,key,flush=True)
    if args.originals:
        (args.bundle/"panel_digests.json").write_text(json.dumps(attestation,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.home()/"dz")
    parser.add_argument("--bundle",type=Path,required=True)
    parser.add_argument("--parent",type=Path,required=True)
    parser.add_argument("--originals",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    run(args)
