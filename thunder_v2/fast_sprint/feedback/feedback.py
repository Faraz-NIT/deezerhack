"""Select a frozen embedding-feedback correction on two development halves."""
import json
from pathlib import Path

import numpy as np


ROOT = Path.home() / "dz/proc"
HEADS = Path("/dev/shm/deezer_nonparam_gc/heads")
MIX = np.array([702, 682, 710, 722, 3500, 684]) / 7000
DISC = 1 / np.log2(2 + np.arange(50))
IDEAL = np.r_[0, DISC.cumsum()]
WEIGHTS = (.0125, .025, .05, .10, .20)


def corrections(ids, table):
    result = np.zeros((5, *ids.shape), dtype=np.float32)
    for start in range(0, len(ids), 80):
        part = slice(start, start + 80)
        x = table[ids[part]].astype(np.float32)
        norm = np.linalg.norm(x, axis=2, keepdims=True)
        valid = norm[:, :, 0] > 0
        x /= np.maximum(norm, 1e-8)
        # These anchors are held fixed in all arms.
        sim = x @ x[:, :8].transpose(0, 2, 1)
        top3 = sim[:, :, :3].sum(2) / valid[:, None, :3].sum(2).clip(1)
        top8 = sim.sum(2) / valid[:, None, :8].sum(2).clip(1)
        negative = np.einsum("bid,bd->bi", x, x[:, 80:].sum(1))
        count = np.broadcast_to(valid[:, 80:].sum(1)[:, None], negative.shape).copy()
        negative[:, 80:] -= valid[:, 80:]
        count[:, 80:] -= valid[:, 80:]
        negative /= count.clip(1)
        best = np.where(valid[:, None, :8], sim, -2).max(2)
        best = np.where(valid[:, :8].any(1)[:, None], best, 0)
        for k, raw in enumerate((top3, top8, top3-negative, top8-negative, best-negative)):
            centre = np.median(raw[:, 10:], axis=1, keepdims=True)
            scale = np.maximum(raw[:, 10:].std(1, keepdims=True), .03)
            result[k, part] = np.where(valid, ((raw-centre)/scale).clip(-3, 3), 0)
    return result


def order(score, delta, weight):
    tail = score[:, 10:] + weight * delta[:, 10:]
    first = np.broadcast_to(np.arange(10), (len(score), 10))
    return np.column_stack([first, 10+np.argsort(-tail, axis=1, kind="stable")[:, :40]])


def harmonic(m, sc, use):
    n, r = MIX @ np.stack([m[use & (sc == s)].mean(0) for s in range(6)])
    return float(2*n*r/(n+r))


def run():
    out = Path("run")
    out.mkdir(exist_ok=True)
    tables = [np.load(ROOT/(k+".npy"), mmap_mode="r") for k in ("collab_i8", "audio_pca128")]
    with np.load(ROOT/"holdout.npz") as z:
        hp, hi = z["hid_ptr"], z["hid_idx"]
    grid = [(c,k,w) for c in range(2) for k in range(5) for w in WEIGHTS]
    report = {}
    for part in ("development", "fixed", "reserve"):
        with np.load(HEADS/(part+".npz")) as z:
            ids, score, rows, sc = (z[k] for k in ("broad_ids", "broad_scores", "rows", "scenario"))
            assert np.array_equal(ids[:, :50], z["final_ids"])
        score = (score-score[:, 49:50]) / (score[:, :1]-score[:, 49:50]).clip(1e-6)
        truth = [np.unique(hi[hp[r]:hp[r+1]]) for r in rows]
        y = np.stack([np.isin(v,t) for v,t in zip(ids,truth)])
        lens = np.array([len(t) for t in truth])
        def measure(ix):
            hit = np.take_along_axis(y, ix, axis=1)
            return np.stack([hit @ DISC/IDEAL[np.minimum(50,lens)], hit.sum(1)/lens],axis=1)
        zero = np.broadcast_to(np.arange(50), (len(ids),50))
        base = measure(zero)
        if part == "development":
            dev = rows < 63500
            fold = [dev & ((rows%2)==j) for j in range(2)]
            feats = [corrections(ids,t) for t in tables]
            gains = []
            for c,k,w in grid:
                m = measure(order(score,feats[c][k],w))
                gains.append([harmonic(m,sc,f)-harmonic(base,sc,f) for f in fold])
            winner = int(np.argmax(np.min(gains,axis=1)))
            active = min(gains[winner]) > 0
            chosen = grid[winner]
            (out/"lock.json").write_text(json.dumps(dict(grid=grid,gains=gains,chosen=chosen,active=bool(active)),indent=2))
            use = ~dev
        else:
            use = np.ones(len(ids), bool)
        c,k,w = chosen
        ix = order(score,corrections(ids,tables[c])[k],w) if active else zero
        metric = measure(ix)
        report[part] = dict(parent=harmonic(base,sc,use),candidate=harmonic(metric,sc,use),rows=int(use.sum()),changed=int((ix[use]!=zero[use]).any(1).sum()))
        np.savez_compressed(out/(part+".npz"),rows=rows[use],parent=ids[use,:50],candidate=np.take_along_axis(ids,ix,axis=1)[use])
        (out/"metrics.json").write_text(json.dumps(report,indent=2))
        print(part, report[part], flush=True)


if __name__ == "__main__":
    run()
