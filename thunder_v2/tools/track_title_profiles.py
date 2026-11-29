"""Rank songs using the multilingual titles of training playlists that contain them."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F
import xgboost as xgb

from bag_wider_interest import select_rows
from directional_sequence_control import export, read_panel, score, validate_lists
from export_interest_union import load_near
from item_effect_rerank import truth
from publish_bag_heads import FILES, csv_digest, digest, replace_heads, update_manifest, write_panel


DIM = 64
WEIGHTS = (0., .025, .075, .16, .28)
ARMS = ("profile", "shuffled")


def column(file):
    return pq.read_table(file, columns=["title"])["title"].to_pylist()


class Corpus:
    def __init__(self, root):
        proc, text = root / "proc", root / "title/out"
        self.ptr = np.load(proc / "train_indptr.npy", mmap_mode="r")
        self.idx = np.load(proc / "train_indices.npy", mmap_mode="r")
        with np.load(proc / "holdout.npz") as data:
            self.pl = data["pl"]
        self.keep = np.ones(len(self.ptr)-1, dtype=bool)
        self.keep[self.pl] = False
        names = column(text / "titles.parquet")
        lookup = {s: i for i, s in enumerate(names) if s}
        self.tid = np.array([lookup.get(s, -1) for s in column(proc / "train_meta.parquet")], dtype=np.int32)
        self.test_id = np.array([lookup.get(s, -1) for s in column(proc / "test_meta.parquet")], dtype=np.int32)
        self.raw = np.load(text / "title_emb.npy", mmap_mode="r")
        self.size = len(np.load(proc / "track_artist.npy", mmap_mode="r"))
        if len(self.tid) != len(self.keep) or len(self.raw) != len(names):
            raise ValueError("Misaligned train titles or positional title embeddings.")

    def profile(self, checkpoint):
        eligible = self.keep & (self.tid >= 0) & (np.diff(self.ptr) > 0)
        freq = np.bincount(self.tid[eligible], minlength=len(self.raw))
        if checkpoint.is_file():
            with np.load(checkpoint) as saved:
                center, axes, scale = (torch.from_numpy(saved[k]).cuda() for k in ("center", "axes", "scale"))
        else:
            torch.manual_seed(119)
            # Fit PCA using distinct titles that occur in eligible train playlists.
            x = torch.from_numpy(self.raw[freq > 0].astype(np.float32)).cuda()
            center = x.mean(0)
            _, singular, axes = torch.pca_lowrank(x-center, q=DIM+8, center=False, niter=4)
            axes, scale = axes[:, :DIM], singular[:DIM].clamp_min(1e-5).rsqrt()
            np.savez_compressed(checkpoint, center=center.cpu().numpy(), axes=axes.cpu().numpy(), scale=scale.cpu().numpy())
        emb = torch.from_numpy(np.array(self.raw)).cuda().float()
        vec = F.normalize(((emb-center) @ axes)*scale, dim=1)
        # Work on the CPU in playlist chunks and keep only the accumulation on GPU.
        # A song appearing twice in the same playlist counts once.
        sum_vec = torch.zeros(self.size, DIM, dtype=torch.float32, device="cuda")
        mass = torch.zeros(self.size, dtype=torch.float32, device="cuda")
        support = torch.zeros(self.size, dtype=torch.int32, device="cuda")
        interactions = 0
        for lo in range(0, len(self.keep), 4096):
            hi = min(lo+4096, len(self.keep))
            lengths = np.diff(self.ptr[lo:hi+1])
            rows = np.repeat(np.arange(lo, hi, dtype=np.int64), lengths)
            valid = eligible[rows]
            if not valid.any():
                continue
            ids = self.idx[self.ptr[lo]:self.ptr[hi]][valid]
            packed = np.unique((rows[valid]-lo)*self.size + ids)
            r, s = lo+packed//self.size, packed%self.size
            # Bound the influence of extremely long playlists and boilerplate titles.
            amount = (np.maximum(lengths[r-lo], 4)**-.5 / np.sqrt(1.+np.log1p(freq[self.tid[r]]))).astype(np.float32)
            songs = torch.from_numpy(s).cuda()
            weight = torch.from_numpy(amount).cuda()
            ctx = vec[torch.from_numpy(self.tid[r]).cuda().long()]
            sum_vec.index_add_(0, songs, ctx*weight[:, None])
            mass.index_add_(0, songs, weight)
            support.index_add_(0, songs, torch.ones_like(songs, dtype=torch.int32))
            interactions += len(s)
        # Division into chunks bounds temporary device memory. These deterministic raw
        # training tables can be rebuilt using the saved projection and source IDs.
        profile = torch.empty_like(sum_vec, dtype=torch.float16)
        agreement = torch.zeros_like(mass)
        for lo in range(0, self.size, 200000):
            stop = lo+200000
            norm = torch.linalg.vector_norm(sum_vec[lo:stop], dim=1)
            agreement[lo:stop] = norm / mass[lo:stop].clamp_min(1e-8)
            profile[lo:stop] = sum_vec[lo:stop] / norm.clamp_min(1e-8)[:, None]
        count = support.cpu().numpy()
        rng = np.random.default_rng(119013)
        bucket = np.floor(2*np.log2(1.+count)).astype(np.int32)
        mapping = np.arange(self.size, dtype=np.int32)
        for band in np.unique(bucket):
            ids = np.flatnonzero(bucket == band)
            mapping[ids] = rng.permutation(ids)
        self.v, self.count, self.agreement = profile, support, agreement
        self.map = torch.from_numpy(mapping).cuda()
        self.text = vec
        self.info = dict(train_playlists=int(eligible.sum()), binary_memberships=interactions,
                         tracks_with_history=int((count > 0).sum()), dimensions=DIM, permutation_seed=119013)
        print(json.dumps(self.info), flush=True)

    def features(self, panel, shuffle=False, test=False):
        ids, ptr, tracks = panel["ids"], panel["seed_ptr"], panel["seed_idx"]
        tid = self.test_id[panel["rows"]] if test else self.tid[self.pl[panel["rows"]]]
        out = []
        for lo in range(0, len(ids), 128):
            hi = min(len(ids), lo+128)
            raw = ids[lo:hi]
            known = torch.as_tensor(np.maximum(raw, 0), device="cuda").long()
            seed = np.full((hi-lo, 25), -1, dtype=np.int32)
            for j in range(lo, hi):
                seeds = tracks[ptr[j]:ptr[j+1]]
                seed[j-lo, :len(seeds)] = seeds
            scenario = panel["scenario"][lo:hi]
            title_ids = tid[lo:hi]
            show_title = (title_ids >= 0) & np.isin(scenario, (0, 1, 4, 5))
            title = self.text[torch.as_tensor(np.maximum(title_ids, 0), device="cuda").long()]
            song = self.map[known].long() if shuffle else known
            native = torch.as_tensor(np.maximum(seed, 0), device="cuda").long()
            visible = torch.as_tensor(seed >= 0, device="cuda") & (self.count[native] > 0)
            sv = self.v[self.map[native].long() if shuffle else native].float()
            sv *= visible[:, :, None]
            v = self.v[song].float()
            align = torch.bmm(v, sv.transpose(1, 2))
            ave = align.sum(2)/visible.sum(1).clamp_min(1)[:, None]
            best = align.masked_fill(~visible[:, None, :], -2).amax(2)
            centroid = F.normalize(sv.sum(1), dim=1)
            centroid_cos = (v*centroid[:, None, :]).sum(2)
            title_cos = (v*title[:, None, :]).sum(2)
            title_cos[~torch.from_numpy(show_title).cuda()] = torch.nan
            no_seeds = ~visible.any(1)
            for component in (ave, best, centroid_cos):
                component[no_seeds] = torch.nan
            diff = (title_cos-centroid_cos).abs()
            matrix = torch.stack((self.count[known].float().log1p(), self.agreement[song],
                                  title_cos, centroid_cos, best, ave, diff), dim=-1)
            matrix[:, :, 1:].masked_fill_((self.count[known] == 0)[:, :, None], torch.nan)
            extra = matrix.cpu().numpy()
            for j in range(hi-lo):
                length = panel["lengths"][lo+j]
                prior = panel["scores"][lo+j, :length]
                rank = np.arange(length)
                out.append(np.column_stack((np.log1p(rank), (prior-prior[0])/max(prior[0]-prior[49], 1e-8),
                                            np.full(length, scenario[j]), extra[j, :length])).astype(np.float32))
        return np.concatenate(out)


def model_scores(data, frame, models, test=False):
    return {arm: model.inplace_predict(data.features(frame, shuffle=arm=="shuffled", test=test))
            for arm, model in models.items()}


def lists(frame, pred, weight, near, heads=None):
    if not weight:
        return frame["final_ids"].copy()
    output = np.empty_like(frame["final_ids"])
    start = 0
    for i, length in enumerate(frame["lengths"]):
        y = pred[start:start+length]
        start += length
        ids = frame["ids"][i, :length]
        score_ = frame["scores"][i, :length]
        dif = max(float(np.ptp(np.partition(y, -50)[-50:])), 1e-6)
        norm = (y-y.max()) / dif
        values = (1.-weight)*score_ + weight*max(score_[0]-score_[49], 1e-6)*norm
        order = np.argsort(-values, kind="stable")
        ids, values = ids[order], values[order]
        if heads is not None:
            heads.append((ids, values))
        if frame["near_weights"][i]:
            k = frame["near_ids"][i] >= 0
            ids = near.rank_candidates(ids, values, frame["near_ids"][i, k], frame["near_scores"][i, k],
                                       [frame["near_weights"][i]])[0]
        output[i] = ids[:50]
    return output


def run(args):
    parent = json.loads((args.panels / "manifest.json").read_text())
    if not parent["complete"]:
        raise ValueError("The parent panels have not finished publishing")
    near = load_near(args.root)
    args.out.mkdir(parents=True, exist_ok=False)
    data = Corpus(args.root)
    data.profile(args.out / "projection.npz")
    tr = read_panel(args.panels / "development_70000_80000.npz")
    if not np.array_equal(tr["rows"], np.arange(70_000, 80_000)):
        raise ValueError("Wrong fit rows")
    label = np.concatenate([np.isin(tr["ids"][i, :n], truth(tr, i)) for i,n in enumerate(tr["lengths"])])
    weights = np.clip((35./np.diff(tr["hid_ptr"]))**.35,.35,2.7)
    group = np.repeat(np.arange(len(weights), dtype=np.int32), tr["lengths"])
    params = dict(tree_method="hist", objective="rank:ndcg", device="cuda", nthread=2, max_bin=64, eta=.07,
                  max_depth=4, min_child_weight=24, subsample=.9, reg_lambda=10., seed=12783)
    models = {}
    for arm in ARMS:
        x = data.features(tr, shuffle=arm=="shuffled")
        m = xgb.QuantileDMatrix(x, label=label, qid=group, weight=weights, max_bin=64, nthread=2)
        model = xgb.train(params, m, num_boost_round=105)
        model.set_param({"device":"cpu","nthread":2})
        model.save_model(args.out / f"{arm}.ubj")
        models[arm] = model
        del m, x
    dev = select_rows(read_panel(args.panels / "development_60000_65000.npz"), 62000, 65000)
    dev_score = {}
    for arm, pred in model_scores(data,dev,models).items():
        dev_score[arm] = {}
        for w in WEIGHTS:
            top = lists(dev, pred, w, near)
            dev_score[arm][w] = {k: score(dev, top, select)["overall"] for k,select in
                                 (("selection",dev["rows"]<63500),("confirmation",dev["rows"]>=63500))}
    chosen = max(WEIGHTS, key=lambda w:dev_score["profile"][w]["selection"]["score"])
    ok = chosen > 0. and all(dev_score["profile"][chosen][s]["score"] >
                            max(dev_score["shuffled"][chosen][s]["score"],dev_score["profile"][0][s]["score"])
                            for s in ("selection","confirmation"))
    fixed = read_panel(args.panels / "validation.npz")
    results = {"parent":score(fixed,fixed["final_ids"])}
    tops = {}
    for arm,pred in model_scores(data,fixed,models).items():
        tops[arm] = lists(fixed,pred,chosen,near)
        validate_lists(fixed,tops[arm])
        results[arm] = score(fixed,tops[arm])
    if abs(results["parent"]["overall"]["score"] - parent["validation_score"]) > 1e-12:
        raise ValueError("Unexpected parent score")
    promote = ok and results["profile"]["overall"]["score"] > max(results[a]["overall"]["score"] for a in ("parent","shuffled"))
    np.savez_compressed(args.out / "validation_top50.npz", rows=fixed["rows"], top50=tops["profile"], shuffled=tops["shuffled"])
    report = dict(corpus=data.info, development=dev_score, selected=chosen, confirmed=ok, promoted=promote, validation=results)
    if promote:
        test = read_panel(args.panels / "test.npz")
        pred = model_scores(data,test,{"profile":models["profile"]},test=True)["profile"]
        ranks = lists(test,pred,chosen,near)
        validate_lists(test,ranks)
        report["submission_sha256"] = export(args.root,args.out/"submission.csv",test,ranks)
        reserve = read_panel(args.panels / "reserve_65000_70000.npz")
        res = lists(reserve,model_scores(data,reserve,{"profile":models["profile"]})["profile"],chosen,near)
        report["reserve"] = {"selected":score(reserve,res),"parent":score(reserve,reserve["final_ids"])}
    (args.out/"metrics.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({"selected":chosen,"confirmed":ok,"promoted":promote,
                      "validation":{a:r["overall"]["score"] for a,r in results.items()}}),flush=True)


def publish(args):
    metrics = json.loads((args.out / "metrics.json").read_text())
    if not metrics["promoted"] or not metrics.get("submission_sha256"):
        raise ValueError("Only an exported model can publish successor panels")
    near, data = load_near(args.root), Corpus(args.root)
    data.profile(args.out / "projection.npz")
    winner = xgb.Booster(model_file=str(args.out / "profile.ubj"), params={"device":"cpu","nthread":2})
    saved = np.load(args.out / "validation_top50.npz")["top50"]
    manifest = {"parent_manifest_sha256":digest(args.panels / "manifest.json"), "files":{}, "complete":False,
                "validation_score":metrics["validation"]["profile"]["overall"]["score"],
                "test_sha256":metrics["submission_sha256"]}
    args.publish.mkdir(parents=True, exist_ok=False)
    for name in FILES:
        panel = read_panel(args.panels / name)
        test = name == "test.npz"
        pred = winner.inplace_predict(data.features(panel, test=test))
        heads = []
        top = lists(panel, pred, metrics["selected"], near, heads)
        validate_lists(panel, top)
        replace_heads(panel, heads, top)
        if name == "validation.npz" and not np.array_equal(top, saved):
            raise ValueError("Rebuilt profile rankings differ from the fixed evaluation")
        if test:
            catalog = pq.ParquetFile(args.root / "proc/track_ids.parquet")
            if csv_digest(catalog, panel["playlist_ids"], top) != manifest["test_sha256"]:
                raise ValueError("Rebuilt official submission hash differs")
            panel["submission_sha256"] = np.asarray(manifest["test_sha256"])
        output = args.publish / name
        write_panel(output, panel, near)
        manifest["files"][name] = {"sha256":digest(output), "rows":[int(panel["rows"][0]), int(panel["rows"][-1])+1]}
        update_manifest(args.publish / "manifest.json", manifest)
    manifest["complete"] = True
    update_manifest(args.publish / "manifest.json", manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home()/"dz")
    p.add_argument("--panels", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--publish", type=Path)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    args = p.parse_args()
    if args.publish:
        publish(args)
    else:
        run(args)
