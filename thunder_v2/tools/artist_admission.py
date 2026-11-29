"""Calibrate at most one R16 boundary replacement from a learned artist/album pool."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
import xgboost as xgb

from artist_album_recall import Data, WORK
from native_cutoff_eval import native_order
from native_cutoff_r16 import panel_for


DEST = WORK / "admission"
FRESH = Path("/dev/shm/deezer_public_recall_resume/fresh")
ARMS = ("artist", "popularity", "native")
BUDGET = 8
TAIL = 6
THRESHOLDS = (0.0, 0.01, 0.03, 0.06, 0.12, 0.25)
MASS = np.array([702, 682, 710, 722, 3500, 684]) / 7000
DISC = 1 / np.log2(np.arange(2, 52))
IDCG = np.r_[0.0, DISC.cumsum()]


def write(filename, data):
    (DEST / filename).write_text(json.dumps(data, indent=2))


def original(panel):
    rows = panel["rows"]
    return dict(
        rows=rows,
        scenario=panel["scenario"],
        native=[native_order(panel, i) for i in range(len(rows))],
        dense=[
            (panel["ids"][i, :n], panel["scores"][i, :n])
            for i, n in enumerate(panel["lengths"])
        ],
        seeds=[
            panel["seed_idx"][a:b]
            for a, b in zip(panel["seed_ptr"][:-1], panel["seed_ptr"][1:], strict=True)
        ],
        hidden=[
            panel["hid_idx"][a:b]
            for a, b in zip(panel["hid_ptr"][:-1], panel["hid_ptr"][1:], strict=True)
        ],
    )


def fresh_roster(data):
    with np.load(FRESH / "panels.npz") as z:
        keep = np.flatnonzero(z["role"] == "audit")
        rows = z["rows"][keep]
        original_ids = z["aliases"][keep]
        if (
            not np.array_equal(data.h["pl"][rows], original_ids)
            or np.intersect1d(rows, np.arange(70000, 77000)).size
        ):
            raise ValueError("Fresh audit provenance differs")
        with np.load(WORK / "rosters.npz") as roster:
            if any(np.intersect1d(original_ids, roster[k]).size for k in roster):
                raise ValueError("Fresh donor leakage")
        s = z["seeds"][keep]
        hp = z["hid_ptr"]
        hi = z["hid_idx"]
        sc = z["scenario"][keep]
        hidden = [hi[hp[i] : hp[i + 1]] for i in keep]
    with np.load(FRESH / "native.npz") as z:
        ranked = z["ids"][keep]
        score = z["scores"][keep]
    return dict(
        rows=rows,
        scenario=sc,
        native=ranked[:, :100],
        dense=list(zip(ranked, score, strict=True)),
        seeds=[v[v >= 0] for v in s],
        hidden=hidden,
    )


def candidate_info(items, seeds, data, raw, positions, confidence, place, score):
    art = data.artist[items]
    alb = data.album[items]
    known_art = data.artist[seeds]
    known_alb = data.album[seeds]
    dam = (art[:, None] == known_art[None, :]) & (art[:, None] >= 0)
    dal = (alb[:, None] == known_alb[None, :]) & (alb[:, None] >= 0)
    return np.column_stack(
        (
            [place.get(int(i), 125) for i in items],
            [score.get(int(i), -2.0) for i in items],
            [confidence.get(int(i), np.nan) for i in items],
            [positions.get(int(i), 200) for i in items],
            np.log1p(data.freq[items]),
            np.log1p(np.maximum(data.pop[items], 0)),
            np.log1p(np.maximum(data.ai.rank[items], 0)),
            np.log1p(np.maximum(data.li.rank[items], 0)),
            dam.sum(1),
            dal.sum(1),
            dam.mean(1),
            dal.mean(1),
            dam[:, -1],
            dal[:, -1],
            [raw.get(int(i), (np.nan, np.nan))[0] for i in items],
            [raw.get(int(i), (np.nan, np.nan))[1] for i in items],
        )
    ).astype(np.float32)


def records(batch, selected, data, scorer):
    store = {a: dict(x=[], y=[], donor=[], position=[]) for a in ARMS}
    ptr = [0]
    eligible = 0
    for i in selected:
        parent = batch["native"][i]
        seeds = batch["seeds"][i]
        seeds = seeds[(seeds >= 0) & (seeds < len(data.freq))]
        blocked = parent[:50]
        ids, features = data.candidates(seeds)
        if len(ids) == 0:
            ptr.append(ptr[-1])
            continue
        prob = scorer.inplace_predict(features)
        order = np.lexsort((ids, -prob))
        vote = ids[order]
        conf = dict(zip(ids.tolist(), prob.tolist(), strict=True))
        real_rank = {int(t): j + 1 for j, t in enumerate(vote)}
        raw = dict(zip(ids.tolist(), features[:, [16, 18]], strict=True))
        available = ~np.isin(ids, blocked)
        real = ids[order[available[order]]]
        pop_order = np.lexsort((ids, -data.freq[ids]))
        pop = ids[pop_order[available[pop_order]]]
        native = parent[50:]
        limit = min(BUDGET, len(real), len(pop), len(native))
        if not limit:
            ptr.append(ptr[-1])
            continue
        eligible += 1
        options = (real[:limit], pop[:limit], native[:limit])
        incumbents = parent[50 - TAIL : 50]
        dense, ds = batch["dense"][i]
        span = max(float(ds[0] - ds[49]), 1e-5)
        scores = dict(zip(dense.tolist(), ((ds - ds[49]) / span).tolist(), strict=True))
        place = {int(k): j + 1 for j, k in enumerate(parent)}
        truth = np.unique(batch["hidden"][i])
        # Six equal victim opportunities for every proposal and source.
        pos = np.tile(np.arange(50 - TAIL, 50, dtype=np.int16), limit)
        right = np.tile(incumbents, limit)

        def describe(items):
            return candidate_info(
                items, seeds, data, raw, real_rank, conf, place, scores
            )

        rhs = np.tile(describe(incumbents), (limit, 1))
        for arm, proposals in zip(ARMS, options, strict=True):
            donors = np.repeat(proposals, TAIL)
            lhs = np.repeat(describe(proposals), TAIL, axis=0)
            pair = np.column_stack(
                (
                    lhs,
                    rhs,
                    lhs - rhs,
                    pos + 1,
                    np.repeat(np.arange(1, limit + 1), TAIL),
                    (data.artist[donors] == data.artist[right])
                    & (data.artist[donors] >= 0),
                    (data.album[donors] == data.album[right])
                    & (data.album[donors] >= 0),
                    np.full(len(pos), len(seeds)),
                    np.full(len(pos), batch["scenario"][i]),
                    np.full(len(pos), np.unique(data.artist[seeds]).size / len(seeds)),
                )
            )
            y = (
                1
                + np.isin(donors, truth).astype(np.int8)
                - np.isin(right, truth).astype(np.int8)
            )
            sink = store[arm]
            sink["x"].append(pair.astype(np.float32))
            sink["y"].append(y)
            sink["donor"].append(donors)
            sink["position"].append(pos)
        ptr.append(ptr[-1] + len(pos))
    for sink in store.values():
        for k, parts in list(sink.items()):
            sink[k] = np.concatenate(parts)
    return store, np.array(ptr), eligible


def margins(model, x):
    return model.inplace_predict(x, predict_type="margin")


def policies(data, ptr, temp, model):
    prob = softmax(margins(model, data["x"]) / temp, axis=1)
    expected = prob[:, 2] - prob[:, 0]
    choice = np.full(len(ptr) - 1, -1, int)
    score = np.full(len(ptr) - 1, -np.inf)
    for i, (a, b) in enumerate(zip(ptr[:-1], ptr[1:], strict=True)):
        if a < b:
            # In ties give precedence to a lower-disruption final slot.
            j = np.lexsort((-data["position"][a:b], -expected[a:b]))[0] + a
            choice[i] = j
            score[i] = expected[j]
    return choice, score


def real_stats(batch, ix, result, base):
    n = len(ix)
    v = np.zeros((n, 2))
    hits = np.zeros((n, 3), np.int32)
    length = np.zeros(n, int)
    for j, i in enumerate(ix):
        hidden = np.unique(batch["hidden"][i])
        length[j] = len(hidden)
        ranked = result[j]
        seed = batch["seeds"][i]
        if (
            len(np.unique(ranked)) != 50
            or np.isin(ranked, seed).any()
            or not np.array_equal(ranked[:44], base[j, :44])
        ):
            raise ValueError("Broken protected top ranks or invalid membership")
        hit = np.isin(ranked, hidden)
        v[j] = hit @ DISC / IDCG[min(50, len(hidden))], hit.sum() / len(hidden)
        changed = np.flatnonzero(ranked != base[j])
        if len(changed) > 1:
            raise ValueError("Exceeded matched action budget")
        if len(changed):
            t = changed[0]
            hits[j] = 1, hit[t], base[j, t] in hidden
    sc = batch["scenario"][ix]
    ns, rs = MASS @ np.stack([v[sc == k].mean(axis=0) for k in range(6)])
    long = length > 50

    def changes(h):
        n, a, b = h.sum(axis=0)
        return dict(swaps=int(n), correct_added=int(a), correct_displaced=int(b))

    return dict(
        score=2 * ns * rs / (ns + rs),
        weighted_ndcg=ns,
        weighted_recall=rs,
        macro_recall=v[:, 1].mean(),
        long_macro_recall=v[long, 1].mean(),
        long_rows=int(long.sum()),
        all=changes(hits),
        long=changes(hits[long]),
    )


def apply_action(base, data, action, threshold):
    choice, value = action
    active = np.flatnonzero(value > threshold)
    ranks = base.copy()
    indexes = choice[active]
    ranks[active, data["position"][indexes]] = data["donor"][indexes]
    return ranks


def main():
    DEST.mkdir(exist_ok=True)
    data = Data()
    source = xgb.Booster(
        model_file=str(WORK / "artist_album.ubj"),
        params={"nthread": 2, "device": "cpu"},
    )
    shared = original(panel_for("separate"))
    rows = shared["rows"]
    fit = np.flatnonzero((rows >= 70000) & (rows < 75000))
    cal = np.flatnonzero((rows >= 75000) & (rows < 76000))
    threshold_ix = np.flatnonzero((rows >= 76000) & (rows < 77000))
    reg = dict(
        objective="multi:softprob",
        num_class=3,
        tree_method="hist",
        device="cuda",
        eta=0.055,
        max_depth=4,
        min_child_weight=35,
        reg_lambda=18.0,
        subsample=0.85,
        colsample_bytree=0.85,
        max_bin=64,
        nthread=2,
        seed=773819,
    )
    pack, ptr, n = records(shared, fit, data, source)
    models = {}
    report = dict(
        fit=[70000, 75000],
        probability_calibration=[75000, 76000],
        action_calibration=[76000, 77000],
        reference="R16 for legacy panels; native retrieval only for 4,200 fresh remasks",
        params=reg,
        pairs_per_arm=int(ptr[-1]),
        fit_eligible=n,
        donor_budget=BUDGET,
        protected=44,
        train={},
    )
    for arm, stuff in pack.items():
        n_pairs = np.diff(ptr)
        groups = np.repeat(np.minimum(48 / np.maximum(n_pairs, 1), 4), n_pairs)
        m = xgb.QuantileDMatrix(
            stuff["x"], label=stuff["y"], weight=groups, max_bin=64, nthread=2
        )
        model = xgb.train(reg, m, 128)
        p = DEST / (arm + ".ubj")
        model.save_model(p)
        model.set_param({"device": "cpu", "nthread": 2})
        models[arm] = model
        report["train"][arm] = dict(
            classes=np.bincount(stuff["y"], minlength=3).tolist(),
            sha256=sha256(p.read_bytes()).hexdigest(),
        )
    del pack
    caldata, _, _ = records(shared, cal, data, source)
    temps = {}
    for arm, stuff in caldata.items():
        logit = margins(models[arm], stuff["x"])
        label = stuff["y"]
        rr = np.arange(len(label))

        def nll(t):
            return -np.log(
                np.maximum(softmax(logit / t, axis=1)[rr, label], 1e-10)
            ).mean()

        temps[arm] = float(minimize_scalar(nll, bounds=(0.65, 2.0), method="bounded").x)
    del caldata
    report["temperature"] = temps
    fitting, ptr, _ = records(shared, threshold_ix, data, source)
    base = np.stack([shared["native"][i][:50] for i in threshold_ix])
    ref = real_stats(shared, threshold_ix, base, base)
    report["threshold_parent"] = ref
    first = "artist"
    action = policies(fitting[first], ptr, temps[first], models[first])
    values = {
        w: real_stats(
            shared, threshold_ix, apply_action(base, fitting[first], action, w), base
        )
        for w in THRESHOLDS
    }
    active = [w for w in THRESHOLDS if values[w]["all"]["swaps"] > 0]
    diagnostic = max(active, key=lambda w: (values[w]["score"], w)) if active else 0.0
    selected = (
        diagnostic if active and values[diagnostic]["score"] > ref["score"] else None
    )
    report.update(threshold_grid=values, selected=selected, matched_nonzero=diagnostic)
    write("lock.json", report)
    print("locked source transfer", selected, diagnostic, temps, flush=True)
    del fitting

    def test(part, batch, ix):
        store, ptr, eligible = records(batch, ix, data, source)
        base = np.stack([batch["native"][i][:50] for i in ix])
        out = {"parent": base}
        for arm, stuff in store.items():
            out[arm] = apply_action(
                base, stuff, policies(stuff, ptr, temps[arm], models[arm]), diagnostic
            )
        report[part] = {arm: real_stats(batch, ix, v, base) for arm, v in out.items()}
        report[part + "_eligible"] = eligible
        np.savez_compressed(DEST / (part + "_ranks.npz"), rows=batch["rows"][ix], **out)
        write("metrics.json", report)
        print(
            part,
            {k: (round(v["score"], 7), v["all"]) for k, v in report[part].items()},
            flush=True,
        )

    # Only now access the separate fresh audit outcomes, after freezing every decision.
    fresh = fresh_roster(data)
    test("fresh_native", fresh, np.arange(len(fresh["rows"])))
    test("separate", shared, np.flatnonzero(rows >= 77000))
    dev = original(panel_for("development"))
    test(
        "development_a",
        dev,
        np.flatnonzero((dev["rows"] >= 62000) & (dev["rows"] < 63500)),
    )
    test("confirmation", dev, np.flatnonzero(dev["rows"] >= 63500))
    for phase in ("fixed", "reserve"):
        batch = original(panel_for(phase))
        test(phase, batch, np.arange(len(batch["rows"])))
    report["passed"] = bool(
        selected is not None
        and all(
            report[k]["artist"]["score"] > report[k]["parent"]["score"]
            for k in (
                "fresh_native",
                "separate",
                "development_a",
                "confirmation",
                "fixed",
                "reserve",
            )
        )
    )
    write("metrics.json", report)


if __name__ == "__main__":
    main()
