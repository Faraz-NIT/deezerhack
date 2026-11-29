"""Compare how much the models moved on official inputs and on labelled panels."""

import itertools
import json
import numpy as np

from measure import HERE, ROOT, read_panels


aliases={"xenc":"xenc3stack","cross":"cross_attention_wider","equal":"equal","joint":"joint_tower"}
original=json.loads((ROOT/"recsys25/consensus/historical_csv_overlap.json").read_text())
gold=np.load(ROOT/"dz/proc/holdout.npz")
hp,hi=gold["hid_ptr"],gold["hid_idx"]
report={}
for panel in ("fixed","development","reserve"):
    loaded=read_panels(panel)
    if loaded is None:
        continue
    rows,names,mat,_=loaded
    stats={}
    targets=[set(hi[hp[i]:hp[i+1]]) for i in rows]
    for a,b in itertools.combinations(range(len(names)),2):
        name=aliases[names[a]]+" vs "+aliases[names[b]]
        pair=original["pairs"][name]
        same=gained=lost=0
        for x,y,truth in zip(mat[:,a],mat[:,b],targets):
            u,v=set(x),set(y)
            same+=len(u&v)
            gained+=len((v-u)&truth)
            lost+=len((u-v)&truth)
        stats[name]={"local_common_tracks_per_playlist":same/len(rows),
                     "official_common_tracks_per_playlist":pair["mean_common"],
                     "local_same_rank1_fraction":float(np.mean(mat[:,a,0]==mat[:,b,0])),
                     "official_same_rank1_fraction":pair["same_first_prediction"]/original["total_playlists"],
                     "gained":gained,"displaced":lost,"local_changes":50*len(rows)-same}
    report[panel]=stats
(HERE/"movement.json").write_text(json.dumps(report,indent=2))
