"""Upper bound for one outsider slot per title-plus-ten playlist, ignoring candidate availability."""

import json
from pathlib import Path

import numpy as np


def main():
    work = Path(__file__).resolve().parents[2]
    disc = 1 / np.log2(np.arange(2, 52))
    mixture = np.array([702, 682, 710, 722, 3500, 684]) / 7000
    with np.load(work / "dz/proc/holdout.npz") as z:
        sc, ptr, hidden = (z[k] for k in ("scenario", "hid_ptr", "hid_idx"))
    result = {}
    for part in ("confirmation", "fixed", "reserve"):
        with np.load(work / "recsys25/title/seeded" / (part + "_ranks.npz")) as z:
            rows, native = z["rows"], z["parent"]
        per_list, perfect, changed = [], [], 0
        for row, songs in zip(rows, native, strict=True):
            truth = np.unique(hidden[ptr[row]:ptr[row+1]])
            hits = np.isin(songs, truth)
            def metrics(hit):
                return [hit @ disc / disc[:min(len(truth),50)].sum(), hit.sum() / len(truth)]
            per_list.append(metrics(hits))
            miss = np.flatnonzero(~hits[42:])
            if sc[row] == 4 and len(miss) and hits.sum() < len(truth):
                hits[42+miss[0]] = True
                changed += 1
            perfect.append(metrics(hits))
        out = {"possible_hit_gains":changed}
        for name,data in (("baseline",per_list),("perfect_one_slot",perfect)):
            values = np.asarray(data)
            ndcg,recall = mixture @ np.stack([values[sc[rows]==s].mean(0) for s in range(6)])
            out[name] = dict(harmonic=float(2*ndcg*recall/(ndcg+recall)),ndcg=float(ndcg),recall=float(recall))
        result[part] = out
    (Path(__file__).parent/"ceiling.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
