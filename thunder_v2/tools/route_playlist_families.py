"""Learn robust scenario-specific combinations of frozen top-50 experts on disjoint playlists."""

import argparse
import json
from pathlib import Path

import numpy as np

from directional_sequence_control import export, read_panel, validate_lists
from fuse_retrained_architectures import RANK_VALUE
from paired_playlist_score import evaluate
from tail_ceiling import DISCOUNT, IDEAL, WEIGHTS, summarize


NAMES = ("native", "numemb", "poisson", "titles", "towers")
PARENT = .2278138917706327


def statistics(frame, candidates):
    result = np.empty((len(candidates), len(frame["rows"]), 2))
    ptr, idx = frame["hid_ptr"], frame["hid_idx"]
    for i in range(len(frame["rows"])):
        target = np.unique(idx[ptr[i]:ptr[i+1]])
        hits = np.isin(candidates[:, i], target)
        result[:, i, 0] = hits @ DISCOUNT / IDEAL[min(50, len(target))]
        result[:, i, 1] = hits.sum(axis=1) / len(target)
    return result


def learn(stats, scenario, uncertainty, mixing):
    global_base = WEIGHTS @ np.stack([stats[0, scenario == s].mean(axis=0) for s in range(6)])
    # Exact first derivatives of the harmonic score at the fit split's native metrics.
    derivative = 2 * global_base[::-1] ** 2 / global_base.sum() ** 2
    gain = (stats - stats[0]) @ derivative
    # The global prior weights scenarios as on the official leaderboard.
    pooled = WEIGHTS @ np.stack([gain[:, scenario == s].mean(axis=1) for s in range(6)])
    voting = np.zeros((6, len(NAMES)))
    for s in range(6):
        group = gain[:, scenario == s]
        n = group.shape[1]
        mean = (group.sum(axis=1) + 150 * pooled) / (n + 150)
        pessimistic = mean - uncertainty * group.std(axis=1, ddof=1) / np.sqrt(n)
        if not mixing or pessimistic.max() <= 0:
            voting[s, np.argmax(pessimistic)] = 1.
        else:
            positive = np.maximum(pessimistic, 0)
            voting[s] = .75 * positive / positive.sum()
            voting[s, 0] += .25
    return voting


def combine(bank, scenario, votes):
    top = bank[0].copy()
    for s, weights in enumerate(votes):
        rows = np.flatnonzero(scenario == s)
        active = np.flatnonzero(weights > 0)
        if len(active) == 1:
            top[rows] = bank[active[0], rows]
            continue
        credit = (weights[active, None] * RANK_VALUE[None, :]).ravel()
        for i in rows:
            flat = bank[active, i].ravel()
            tracks, first, inv = np.unique(flat, return_index=True, return_inverse=True)
            values = np.bincount(inv, weights=credit, minlength=len(tracks))
            top[i] = tracks[np.lexsort((first, -values))[:50]]
    return top


def load_ballots(frame, families, name):
    items = [frame["final_ids"]]
    for family in NAMES[1:]:
        with np.load(families/family/(name+".npz")) as f:
            if not np.array_equal(frame["rows"], f["rows"]):
                raise ValueError(f"Different roster in {family}/{name}")
            items.append(f["top50"])
    return np.stack(items)


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    paths = {"development":args.parent/"development_60000_65000.npz", "validation":args.parent/"validation.npz",
             "reserve":args.reserve, "test":args.parent/"test.npz"}
    report = {"experts":NAMES, "fit":[60000,62000], "selection":[62000,63500], "confirmation":[63500,65000],
              "prior_effective_playlists":150, "halfway_vote":"25% native and 75% positive lower-bound gains"}
    for name, path in paths.items():
        frame = read_panel(path)
        bank = load_ballots(frame,args.families,name)
        scenario = frame["scenario"]
        valid = frame["rows"] >= 62000 if name == "development" else np.ones(len(scenario),bool)
        with np.load(args.lexical/(name+".npz")) as f:
            if not np.array_equal(f["rows"],frame["rows"][valid]):
                raise ValueError(f"Lexical roster mismatch in {name}")
            lexical = bank[0].copy()
            lexical[valid] = f["selected"]
        if name == "development":
            stats = statistics(frame,bank)
            fit = ~valid
            select = valid & (frame["rows"] < 63500)
            confirm = frame["rows"] >= 63500
            rng = np.random.default_rng(27189)
            permuted = rng.permutation(scenario[fit])
            native = np.zeros((6,len(NAMES)))
            native[:,0] = 1
            plans = {"parent":(native, native)}
            for penalty in (0., 1., 2.):
                for mixing in (False, True):
                    plans[f"{penalty}_{mixing}"] = (learn(stats[:,fit],scenario[fit],penalty,mixing),
                                                     learn(stats[:,fit],permuted,penalty,mixing))
            grid = []
            for label,(weights,_) in plans.items():
                raw = combine(bank[:,select], scenario[select], weights)
                for title_override in (False, True):
                    ids = np.where((scenario[select,None] == 0) & title_override, lexical[select], raw)
                    tmp = bank[0].copy()
                    tmp[select] = ids
                    value = statistics(frame,tmp[None])[0,select]
                    output = summarize(value,scenario[select])["overall"]
                    grid.append((output["score"],label,title_override))
            _, label, title_override = max(grid, key=lambda row:row[0])
            weights, control = plans[label]
            report.update(grid=grid, selected=[label,title_override], weights=weights.tolist(),
                          shuffled_weights=control.tolist())
        pred = {}
        for key, votes in (("selected",weights),("shuffled",control)):
            pred[key] = combine(bank,scenario,votes)
            if title_override:
                mask = valid & (scenario == 0)
                pred[key][mask] = lexical[mask]
        pred.update(parent=bank[0], full_tower=bank[-1], lexical=lexical)
        if name == "development":
            report[name] = {}
            for method, top in pred.items():
                performance = statistics(frame,top[None])[0]
                report[name][method] = [summarize(performance[mask],scenario[mask])["overall"] for mask in (select,confirm)]
        elif name == "test":
            validate_lists(frame,pred["selected"])
            if report["promoted"]:
                report["csv_sha256"] = export(args.root,args.out/"submission.csv",frame,pred["selected"])
        else:
            perf = statistics(frame,np.stack(list(pred.values())))
            report[name] = {k:summarize(v,scenario)["overall"] for k,v in zip(pred,perf,strict=True)}
            report[name]["paired"] = evaluate(frame,pred["selected"],900,86487)
            if name == "validation" and abs(report[name]["parent"]["score"]-PARENT)>1e-12:
                raise ValueError("Different incumbent")
            if name == "reserve":
                dev = report["development"]
                report["promoted"] = (all(x["score"]>y["score"] for x,y in zip(dev["selected"],dev["parent"]))
                                      and all(report[n]["paired"]["score_difference"]>0 for n in ("validation","reserve")))
        np.savez_compressed(args.out/(name+".npz"),rows=frame["rows"],**pred)
        (args.out/"metrics.json").write_text(json.dumps(report,indent=2))
        print(name,report["selected"],report.get("promoted"),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"dz")
    p.add_argument("--parent",type=Path,default=Path("/dev/shm/deezer_native_sl001_round13_heads"))
    p.add_argument("--reserve",type=Path,default=Path("/dev/shm/deezer_native_aligned_reserve_r13/reserve_65000_70000.npz"))
    p.add_argument("--families",type=Path,default=Path("/dev/shm/deezer_arch_family_ranks"))
    p.add_argument("--lexical",type=Path,default=Path("/dev/shm/dz-lexical-fresh-r1/results"))
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
