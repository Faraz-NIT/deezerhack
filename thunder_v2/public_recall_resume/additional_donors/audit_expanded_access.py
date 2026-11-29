"""Audit donor access for the sparse route inherited by R16."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np


LIMIT = 8_249_131


def read(path, keys):
    with np.load(path, allow_pickle=False) as z:
        return {k:z[k] for k in keys}


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def run(a):
    aliases=read(a.root/"proc/holdout.npz",("pl",))["pl"]
    roster=np.load(a.root/"proc/train_indptr.npy",mmap_mode="r")
    if len(aliases)!=110_000 or len(np.unique(aliases))!=len(aliases) or len(roster)-1!=1_000_000:
        raise ValueError("Divergent raw mask identities or donor catalog.")
    requested=np.r_[np.arange(10_000,60_000),np.arange(80_000,110_000)]
    withheld=np.r_[np.arange(10_000),np.arange(70_000,80_000)]
    assert not np.isin(aliases[requested],aliases[withheld]).any()
    fresh=read(a.fresh,("aliases","role"))
    lockbox=read(a.lockbox,("aliases",))["aliases"]
    protected=np.r_[aliases[np.r_[np.arange(10_000),np.arange(60_000,80_000)]],fresh["aliases"][fresh["role"]!="fit"],lockbox]
    eligible=aliases[requested][~np.isin(aliases[requested],protected)]
    strict=eligible[~np.isin(eligible,fresh["aliases"])]
    columns=("rows","near_ids","near_scores","near_confidence","near_exact")
    source=read(a.origin,columns)
    release=read(a.native,(*columns,"final_ids","near_weights"))
    final=read(a.r16,("rows","native","late"))
    assert np.array_equal(source["rows"],release["rows"]) and np.array_equal(release["rows"],final["rows"])
    assert np.array_equal(release["final_ids"],final["native"])
    rows=0
    for ids,scores,active,votes in zip(source["near_ids"],source["near_scores"],release["near_ids"],release["near_scores"],strict=True):
        legal=(ids>=0)&(ids<LIMIT)
        accepted=active>=0
        rows+=np.array_equal(ids[legal],active[accepted]) and np.array_equal(scores[legal],votes[accepted])
    if rows!=7000 or not np.array_equal(source["near_confidence"],release["near_confidence"]) or not np.array_equal(source["near_exact"],release["near_exact"]):
        raise ValueError("Inherited expanded proposals differ from their original official sparse cache.")
    near_root=a.root/"experiment_parallel/goal026/retrieval"
    evidence={"status":"duplicate_data_access_assumption_verified",
              "proposed_additional_windows":[[10000,60000],[80000,110000]],
              "original_all_mask_withheld_donors":890000,"already_deployed_sparse_complete_donors":len(roster)-1-len(withheld),
              "already_deployed_sparse_excluded_windows":[[0,10000],[70000,80000]],
              "raw_proposed_aliases":len(requested),"after_current_evaluation_alias_exclusions":len(eligible),
              "after_all_new_remask_fit_and_evaluation_alias_exclusions":len(strict),"requested_currently_eligible_aliases_missing_from_the_deployed_sparse_index":0,
              "deployed_sparse_active_official_rows":int(np.count_nonzero(release["near_weights"])),
              "exact_matching_official_sparse_rows_after_metadata_filter":rows,"official_r16_native_reference_matches_inherited_parent":True,
              "deployed_anchor":{"original_sparse_sha256":digest(a.origin),"native_head_sha256":digest(a.native),"r16_official_ranks_sha256":digest(a.r16),
                                 "expanded_recipe_sha256":digest(near_root/"near_duplicate_expanded_results.json"),"deployed_binary_sha256":digest(near_root/"near_duplicate_retrieval.so")},
              "source_roles":["cache_interest_width_heads.py fresh_neighbors: release excludes fixed and sparse calibration rows",
                              "near_duplicate_retrieval.cpp: indexed canonical overlap, ordered match and prefix slots, rarity and same-title gating",
                              "paired_taste_late_retrieval.py: late signal reranks cached predecessor dense head with inherited sparse branch"],
              "decision":"This would reweight or shrink an existing donor pool; it does not provide new donor data. No experiment training was started."}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(evidence,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(evidence),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    for k in ("origin","native","r16","fresh","lockbox","out"):
        p.add_argument("--"+k,type=Path,required=True)
    run(p.parse_args())
