# Experimental joint playlist and song towers

This checkpoint uses the released native blend as its parent. A small neural network adjusts the playlist representation and a second network adjusts the song representation. The playlist network takes the frozen 512-dimensional B+C playlist embedding and six scenario indicators. The song network takes 64 native embedding components, 24 collaborative components, 16 audio components, training frequency, popularity and two missing-modality indicators. Each network uses a SiLU hidden layer and produces a bounded 64-dimensional adjustment.

Training used two masked views of 196,000 donor playlists, three epochs and AdamW. A separate 4,000-playlist donor panel selected the saved weights. Ranking uses the change in playlist–song dot product, normalized by the candidate score distribution within the playlist. A coefficient of 0.0125 scales this correction by the parent score gap between ranks 1 and 50. The existing playlist-neighbor step produces the final ranking.

The joint model scored 0.22792757 on 10,000 fixed playlists. It gained 0.00003327 on the development selection half, lost 0.00073742 on confirmation and gained 0.00006060 on the 5,000-playlist reserve. It is an experimental alternative to the released model. [Ranking study](../../RESEARCH_RETRAINED_TOWERS_SLATE.json) · [CSV audit](../../RESEARCH_ARCH_JOINT_TOWER_CSV_AUDIT.json)

## Files and replay

- `joint.pt` contains the trained playlist and song networks. `projection.npz` contains the native and collaborative projection parameters.
- `training.json` records the data partitions, optimizer outcomes and weight hashes. `family-recipe.json` records the selected coefficient, parent panels and ranked-array hashes.
- `official_test_ranks.npz` contains the 7,000 test row indices and their exact top-50 integer track IDs. Resolve identifiers using the matching Deezer `proc/track_ids.parquet` and `proc/test_meta.parquet` tables. The exported CSV is ready for the challenge. [Test predictions](../../../submissions_v2/submission_experimental_val0.22792757_joint_tower.csv)
- To score new playlists, the model also needs their native B+C query representations, the indexed song feature tables and the parent's candidate scores. [Parent checkpoint](../native-blend-val0.22781389.tar.gz) · [Native replay](../NATIVE_BLEND_REPLAY.md) · [Tower scoring and family export](../../tools/export_tower_family_ranks.py)

The SHA-256 digest of the required parent archive is `fd82bbf47a0d9fe5e05f8f4c6ccbe95ff8c5ffa42deef41fbd71270902480833`.
