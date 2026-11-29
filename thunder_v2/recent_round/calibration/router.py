"""Learn which complete ranking to trust from agreement observable at inference."""

import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import Ridge


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "recsys25"))
from consensus import DISCOUNT, IDEAL, MIX, evaluate


ACTIONS = ("audio", "metadata", "audio_vote", "multimodal", "title")
COVER = (0., .10, .25, .50, 1.)


def load_panel(name):
    reports = ROOT / "recsys25"
    with np.load(reports / "semantic" / (name + "_ranks.npz")) as z:
        rows, base = z["rows"], z["parent"]
        audio, meta, original = z["semantic_025"], z["metadata_standalone"], z["semantic_standalone"]
    def read(subdir, fields):
        with np.load(reports / subdir / (name + "_ranks.npz")) as z:
            if not np.array_equal(z["rows"], rows) or not np.array_equal(z["parent"], base):
                raise ValueError(subdir + " does not match R16")
            return [z[k] for k in fields]
    matched, offers, static = read("retrieval", ["conditional_fixed", "conditional_offers", "static_offers"])
    title = base.copy()
    if name != "selection":
        title10, = read("title/seeded", ["frozen_025"])
        title0, = read("title/joint", ["topic_025"])
        changed = (title0 != base).any(1)
        title = title10.copy()
        if np.any((title10[changed] != base[changed]).any(1)):
            raise ValueError("Title sources have overlapping scenarios")
        title[changed] = title0[changed]
    return rows, base, audio, meta, original, matched, offers, static, title


def merge_one(a, b):
    # A tempered reciprocal-rank vote permits both reordering and new tracks.
    ids, ix = np.unique(np.r_[a, b], return_inverse=True)
    pos = np.full((2, len(ids)), 76.)
    pos[np.arange(2)[:, None], ix.reshape(2, 50)] = np.arange(1, 51)
    blend = .80 / (30 + pos[0]) + .20 / (30 + pos[1])
    return ids[np.lexsort((ids, pos[0], -blend))[:50]]


def overlap(a, b, k):
    return len(set(a[:k]).intersection(b[:k])) / k


def base_signature(a, b):
    return [overlap(a, b, 5), overlap(a, b, 15), overlap(a, b, 50)]


def features(name, h):
    rows, base, audio, meta, original, matched, offers, static, title = load_panel(name)
    ranks = np.stack([audio, np.asarray([merge_one(a,b) for a,b in zip(base, meta)]),
                      np.asarray([merge_one(a,b) for a,b in zip(base, original)]), matched, title], axis=1)
    n, arms = ranks.shape[:2]
    per_query, action_sig = [], []
    for i in range(n):
        has_offers = offers[i, 0] >= 0
        scenes = np.eye(6)[h["scenario"][rows[i]]]
        other = base_signature(offers[i], static[i]) if has_offers else [0.] * 3
        views = (base_signature(base[i], meta[i]) + base_signature(base[i], original[i])
                 + base_signature(meta[i], original[i]) + other + [float(has_offers)])
        per_query.append(np.r_[scenes, views])
        action_sig.append([base_signature(base[i], preds) +
                           [float(np.mean(base[i] == preds)), float(base[i, 0] == preds[0])]
                           for preds in ranks[i]])
    x = np.repeat(np.asarray(per_query)[:, None, :], arms, axis=1)
    x = np.concatenate([x, action_sig], axis=2)
    return rows, base, ranks, x


def metrics_per_row(rows, base, ranks, h):
    plans = np.concatenate([base[:, None, :], ranks], axis=1)
    m = np.zeros((*plans.shape[:2], 2))
    for i,r in enumerate(rows):
        truth = np.unique(h["hid_idx"][h["hid_ptr"][r]:h["hid_ptr"][r+1]])
        hits = np.isin(plans[i], truth)
        m[i, :, 0] = hits @ DISCOUNT / IDEAL[min(50, len(truth))]
        m[i, :, 1] = hits.sum(1) / len(truth)
    return m


def fold(listed):
    return tuple(np.concatenate(v) for v in zip(*listed))


def subsample(panel, where):
    return tuple(z[where] for z in panel)


def fit_gate(panel, h):
    rows, base, ranks, x = panel
    m = metrics_per_row(rows, base, ranks, h)
    mu = np.average([m[h["scenario"][rows] == s, 0].mean(0) for s in range(6)], axis=0, weights=MIX)
    derivative = 2 * mu[::-1]**2 / (mu.sum() ** 2)
    gain = (m[:, 1:] - m[:, :1]) @ derivative
    models = []
    for k in range(len(ACTIONS)):
        active = (ranks[:, k] != base).any(1)
        fit_x = x[active, k]
        count = len(fit_x)
        if count == 0:
            raise ValueError(ACTIONS[k] + " has no training examples")
        mean, sd = fit_x.mean(0), fit_x.std(0).clip(.12)
        target = gain[active, k]
        model = Ridge(alpha=max(100., .30 * count))
        model.fit((fit_x - mean) / sd, target)
        models.append(dict(mean=mean.tolist(), sd=sd.tolist(), coef=model.coef_.tolist(),
                           average=float(model.intercept_), count=count))
    return models


def predict(models, panel, mode):
    rows, base, ranks, x = panel
    preds = []
    for k, m in enumerate(models):
        z = x[:, k].copy()
        if mode == "shuffle":
            scene = z[:, :6].argmax(1)
            rng = np.random.default_rng(72841)
            for sc in range(6):
                j = np.flatnonzero(scene == sc)
                z[j] = z[rng.permutation(j)]
        if mode == "static":
            y = np.full(len(rows), m["average"])
        else:
            y = (z - m["mean"]) / m["sd"] @ m["coef"] + m["average"]
        y[np.all(base == ranks[:, k], axis=1)] = -np.inf
        preds.append(y)
    return np.array(preds).T


def route(panel, utility, cutoff):
    rows, base, ranks, x = panel
    a = utility.argmax(1)
    best = utility[np.arange(len(a)), a]
    use = (best >= cutoff) & np.isfinite(best)
    result = base.copy()
    result[use] = ranks[np.flatnonzero(use), a[use]]
    return result, [int(((a==i) & use).sum()) for i in range(len(ACTIONS))]


def avg(rows, mat, h):
    m = np.average([mat[h["scenario"][rows] == s].mean(0) for s in range(6)], axis=0, weights=MIX)
    return float(2*np.prod(m)/m.sum())


def choose(models, panel, mode, h):
    u = predict(models, panel, mode)
    best = u.max(1)
    positive = best[np.isfinite(best) & (best > 0)]
    cn = [np.inf] + ([max(0., float(np.quantile(positive, 1 - v))) for v in COVER[1:]] if len(positive) else [])
    out = []
    for cutoff in cn:
        ranks, _ = route(panel, u, cutoff)
        metrics = metrics_per_row(panel[0], panel[1], ranks[:, None], h)
        out.append(avg(panel[0], metrics[:, 1], h))
    index = int(np.argmax(out))
    return cn[index], (cn[min(2,len(cn)-1)]), out


def main():
    with np.load(ROOT / "dz/proc/holdout.npz") as z:
        h = {k:z[k] for k in ("hid_ptr","hid_idx","seed_ptr","seed_idx","scenario")}
    training = features("selection",h)
    development = features("confirmation",h)
    train = fold([training, subsample(development, development[0] < 64000)])
    sel = subsample(development, (development[0] >= 64000) & (development[0] < 64500))
    check = subsample(development, development[0] >= 64500)
    models = fit_gate(train, h)
    gates = {mode:choose(models, sel, mode,h) for mode in ("gated","static")}
    thresholds = {k:[None if not np.isfinite(a) else a for a in v[:2]] for k,v in gates.items()}
    lock = dict(ranges={"fit":[62000,64000],"selection":[64000,64500],"confirmation":[64500,65000]},
                actions=ACTIONS, models=models, thresholds=thresholds,
                selection={k:v[2] for k,v in gates.items()})
    (HERE / "lock.json").write_text(json.dumps(lock, indent=2))
    print("Selection", thresholds, flush=True)
    report = {"setup":{k:v for k,v in lock.items() if k!="models"}}
    for role in ("confirmation","fixed","reserve"):
        panel = check if role == "confirmation" else features(role,h)
        rows, base = panel[:2]
        outputs = {}
        variants = {}
        for mode in ("gated", "static", "shuffle"):
            cut = gates["static" if mode=="static" else "gated"]
            u = predict(models,panel,mode)
            for suffix,threshold in (("locked",cut[0]),("quarter",cut[1])):
                key = mode+"_"+suffix
                ans, use = route(panel,u,threshold)
                metric = evaluate(rows,ans,base,h)
                variants[key] = dict(**metric, selected_actions=use)
                outputs[key] = ans
        np.savez_compressed(HERE/(role+"_ranks.npz"),rows=rows,parent=base,**outputs)
        report[role] = variants
        (HERE/"metrics.json").write_text(json.dumps(report,indent=2))
        print(role,[(k, v["score"], v["correct_added"], v["correct_displaced"]) for k,v in variants.items()],flush=True)


if __name__ == "__main__":
    main()
