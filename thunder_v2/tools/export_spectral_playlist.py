"""Publish a reproducible graph-filter checkpoint and metadata-eligible submission."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq

from entity_collaboration_ranker import Panel
from export_interest_union import load_near
from graph_union_benchmark import score_top
from scenario_union import write_submission
from spectral_playlist_benchmark import ARMS, native_projection, read, shifted_head, transformed
from spectral_playlist_graph import PANELS
from tail_ceiling import summarize


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def atomically(path,arrays):
    pending = path.with_suffix(".tmp.npz")
    np.savez_compressed(pending,**arrays)
    pending.replace(path)


def finish_manifest(report,output,parent,limit,total):
    upstream = (parent/"manifest.json").resolve()
    verified = {}
    if set(report["panels"])!={f"{name}.npz" for name in PANELS}:
        raise ValueError("The portable manifest requires all five successor panels.")
    for name,entry in report["panels"].items():
        if digest(output/name)!=entry["sha256"]:
            raise ValueError(f"Published successor {name} changed before manifest completion.")
        metrics=entry.get("successor")
        verified[name]={"sha256":entry["sha256"],"rows":entry["rows"],"score":metrics["score"] if metrics is not None else None,
                        "metrics":metrics,"bytes":entry["bytes"]}
    if (digest(output/"basis.npz")!=report["raw_graph_model_sha256"]
            or digest(output/"submission.csv")!=report["submission_sha256"]):
        raise ValueError("An exported model or official prediction checksum changed before manifest completion.")
    parent_sha=digest(upstream)
    report.update({"complete":True,"metadata_count":limit,"catalog_limit":limit,
                   "catalog_count_including_playlist_only_ids":total,"source_heads":str(parent.resolve()),
                   "parent_manifest":str(upstream),"parent_manifest_sha256":parent_sha,"source_manifest_sha256":parent_sha,
                   "validation_score":report["fixed_validation_metrics"]["score"],"test_sha256":report["submission_sha256"],
                   "files":verified})
    pending=output/"manifest.pending"
    pending.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    pending.replace(output/"manifest.json")


def prepare(panel,graph,near,source,amount,native):
    out = dict(panel.raw)
    out["ids"],out["scores"],out["final_ids"] = panel.frozen.copy(),panel.scores.copy(),panel.raw["final_ids"].copy()
    for i,expected in enumerate(panel.raw["final_ids"]):
        ids,score = panel.head(i)
        neighbors,votes,weight = panel.sparse(i)
        replay = near.rank_candidates(ids,score,neighbors,votes,[weight])[0] if weight else ids[:50]
        if not np.array_equal(expected,replay):
            raise ValueError(f"Input metadata-only parent disagrees with its sparse replay at row {panel.raw['rows'][i]}.")
        evidence = transformed(graph["projection"][:,i,:len(ids)])[source] if native is None else native[i,:len(ids)]
        if not np.any(evidence):
            continue
        ranked,values = shifted_head(ids,score,evidence,amount)
        out["ids"][i,:len(ids)] = ranked
        out["scores"][i,:len(ids)] = values
        out["final_ids"][i] = near.rank_candidates(ranked,values,neighbors,votes,[weight])[0] if weight else ranked[:50]
    return out


def validate(panel,result,limit):
    x = result["final_ids"]
    if (x.shape!=(len(panel.frozen),50) or np.any((x<0)|(x>=limit)) or np.any(np.diff(np.sort(x,axis=1),axis=1)==0)
            or any(np.isin(ranked,visible).any() for ranked,visible in zip(x,panel.seeds,strict=True))):
        raise ValueError("The successor contains an invalid, repeated, or visible track ID.")


def run(args):
    start = monotonic()
    source = json.loads(args.report.read_text(encoding="utf-8"))
    selected = source["joint_selected"]
    if not source["promoted"] or selected=="parent":
        raise ValueError("A development-selected graph policy must beat the exact parent on confirmation and fixed validation.")
    name,amount_text = selected.rsplit("_",1)
    arm,amount = ARMS.index(name),float(amount_text)
    scores = source["validation"][selected]["metrics"]["overall"]
    limit = pq.ParquetFile(args.root/"proc/track_text.parquet").metadata.num_rows
    near = load_near(args.root)
    args.output.mkdir(parents=True,exist_ok=False)
    replay = args.report.with_name("validation_top50.npz")
    with np.load(replay,allow_pickle=False) as stored:
        choice = stored["names"].tolist().index(selected)
        archived = stored["predictions"][choice]
    records = {}
    for stem,rows in PANELS.items():
        filename = f"{stem}.npz"
        original = args.parent/filename
        test = stem=="test"
        panel = Panel(original,rows,labelled=not test)
        graph = read(args.graph/filename,panel,limit)
        native = native_projection(args.root,panel,test=test) if arm==len(ARMS)-1 else None
        result = prepare(panel,graph,near,arm,amount,native)
        validate(panel,result,limit)
        if stem=="validation" and not np.array_equal(result["final_ids"],archived):
            raise ValueError("The exported fixed rankings disagree with the selected validation artifact.")
        metadata = {"rows":[int(rows[0]),int(rows[-1])+1],"parent_sha256":digest(original),
                    "changed_rows":int(np.any(result["final_ids"]!=panel.raw["final_ids"],axis=1).sum())}
        if test:
            ids = result["playlist_ids"].tolist()
            if len(ids)!=7000 or len(set(ids))!=7000:
                raise ValueError("Official playlist IDs are incomplete or repeated.")
            store = SimpleNamespace(masks={key:result[key] for key in ("seed_ptr","seed_idx")})
            mapping = pq.ParquetFile(args.root/"proc/track_ids.parquet")
            csv_file = args.output/"submission.csv"
            sha = write_submission(args.root,csv_file,store,mapping,ids,result["final_ids"])
            result["submission_sha256"] = np.asarray(sha)
            metadata.update({"submission_sha256":sha,"submission_rows":350000,"submission_bytes":csv_file.stat().st_size})
        else:
            scenario = result["scenario"]
            for label,tracks in (("parent",panel.raw["final_ids"]),("successor",result["final_ids"])):
                performance = np.asarray([score_top(truth,prediction)[0] for truth,prediction in zip(panel.hidden,tracks,strict=True)])
                metadata[label] = summarize(performance,scenario)["overall"]
            if stem=="validation" and abs(metadata["successor"]["score"]-scores["score"])>1e-12:
                raise ValueError("The successor's independently recomputed fixed metric disagrees with the archived score.")
        path = args.output/filename
        atomically(path,result)
        metadata.update({"sha256":digest(path),"bytes":path.stat().st_size})
        records[filename] = metadata
        print(filename,metadata.get("successor",metadata.get("submission_sha256")),flush=True)
    basis_path = args.output/"basis.npz"
    shutil.copyfile(args.basis,basis_path)
    if digest(args.basis)!=digest(basis_path):
        raise ValueError("The saved learned spectral factor artifact differs from the fitted basis.")
    report = {"selected":selected,"graph_source":name,"blend_amount":amount,"fixed_validation_metrics":scores,
              "training_graph":source["training_graph"],"leading_singular_values":source["singular"][:8],
              "raw_graph_model_sha256":digest(basis_path),"raw_graph_model_bytes":basis_path.stat().st_size,
              "estimation":{"seed":9248,"rank":len(source["singular"]),"orthogonal_iterations":4,"oversampling":24,
                            "gf_cf_alpha":source["alpha"],"source_normalization":"signed square root after max absolute graph evidence"},
              "joint_report_sha256":digest(args.report),"submission_sha256":records["test.npz"]["submission_sha256"],
              "panels":records,"seconds":monotonic()-start}
    total=pq.ParquetFile(args.root/"proc/track_ids.parquet").metadata.num_rows
    finish_manifest(report,args.output,args.parent,limit,total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.home()/"dz")
    parser.add_argument("--parent",type=Path,required=True)
    parser.add_argument("--graph",type=Path,required=True)
    parser.add_argument("--basis",type=Path,required=True)
    parser.add_argument("--report",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    run(parser.parse_args())


if __name__=="__main__":
    main()
