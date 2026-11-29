# Native playlist score correction

This checkpoint adds the archived B+C song scorer to the six-ranker playlist ensemble with coefficient 0.010. For each song already in the dense candidate list, the native scorer takes a dot product of the frozen playlist and song embeddings and adds the song bias. The correction is shifted, scaled and square-root transformed within the list. Its magnitude follows the parent score difference between ranks 1 and 50. A stable sort and the existing playlist-neighbor vote produce the final top 50.

Fixed validation reached 0.22781389 across 10,000 playlists. The preceding six-ranker checkpoint reached 0.22780177. The fixed change was concentrated in NDCG. Recall declined by 0.00000011. The two development halves gained 0.00007811 and 0.00006007. The historical reserve in this archive gained 0.00004235 against an earlier parent replay. Rebuilding the same 5,000-playlist reserve with the deployed parent gave 0.22508029 for the parent and 0.22501685 for the native blend, a change of −0.00006344. Subsequent experiments use this aligned reserve. [Corrected reserve evaluation](../RESEARCH_NATIVE_ALIGNED_RESERVE.json)

The archive depends on `equal-library-val0.22780177.tar.gz` and its parent checkpoints. It contains the normalized native scores for all candidates in the five evaluated panels, the corrected development inputs, the export and replay code, fixed rankings, independently rescored metrics and the audited official CSV. The manifest also pins the full item, bias and query tables for inference on other playlists.

To recreate the five evaluated panels, extract the archive into the existing Deezer project. Supply the parent numeric panels produced by the six-ranker replay. The new bundle provides the aligned development parent.

```bash
cd ~/dz
W="$PWD/experiment_parallel/research_next"
B="$W/native_release"
export PYTHONPATH="$W/spectral_cf:$W/cohort_cooc:$W/deep_native:$W/sra_union:$PWD/experiment_parallel"
python3 "$B/replay_cached_native.py" --root "$PWD" --bundle "$B" \
  --parent /dev/shm/deezer_equal_scenario_heads --output /dev/shm/deezer_native_replay
```

The replay checks the hashes of the five parent inputs and the reconstructed candidate IDs, numeric scores and final rankings for every playlist. The official CSV SHA-256 is `5aa0f2874223a3e4b286fbfdf37d81c0b8fc673a8cc811798ecaa637cc2fc1b9`.
