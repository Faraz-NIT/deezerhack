"""Train a direct playlist-title to track classifier using the existing multilingual encoder."""

import argparse
import json
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

from item_effect_rerank import panel, quality
from near_duplicate_retrieval import rank_candidates
from scenario_union import write_submission


WIDTH = 100
GRID = (0., .08, .18, .35)
SPARSE_TITLES = (0, 1)
TITLE_SCOPES = {"sparse_titles": SPARSE_TITLES, "through_ten_seeds": (0, 1, 4)}


def parent_panel(args, name):
    target = args.panels / f"{name}.npz"
    deadline = monotonic() + args.wait_for_panels
    if not target.exists() and args.wait_for_panels:
        print(f"Waiting for the verified parent panel {name}", flush=True)
    while not target.exists() and monotonic() < deadline:
        sleep(5)
    return panel(args.panels, name)


def names(path):
    return pq.read_table(path, columns=["title"])["title"].to_pylist()


class Data:
    def __init__(self, root, vocabulary):
        proc = root / "proc"
        pt = root / "title/out"
        self.ptr = np.load(proc / "train_indptr.npy", mmap_mode="r")
        self.indices = np.load(proc / "train_indices.npy", mmap_mode="r")
        titles = names(pt / "titles.parquet")
        lookup = {name: i for i, name in enumerate(titles) if name is not None}
        self.train_title = np.array([lookup.get(name, -1) for name in names(proc / "train_meta.parquet")])
        self.test_title = np.array([lookup.get(name, -1) for name in names(proc / "test_meta.parquet")])
        self.text = np.load(pt / "title_emb.npy", mmap_mode="r")
        with np.load(proc / "holdout.npz") as data:
            self.holdout_pl = data["pl"]
        with np.load(root / "feat/item_stats.npz") as data:
            count = data["cnt"]
        if not (len(self.ptr) - 1 == len(self.train_title) and len(titles) == len(self.text)):
            raise ValueError("Title, playlist and embedding tables are misaligned")
        self.songs = np.argsort(-count.astype(np.int64), kind="stable")[:vocabulary].astype(np.int32)
        self.log_prior = np.log1p(count[self.songs].astype(np.float32))
        self.to_local = np.full(len(count), -1, dtype=np.int32)
        self.to_local[self.songs] = np.arange(len(self.songs), dtype=np.int32)
        allowed = self.train_title >= 0
        allowed[self.holdout_pl] = False
        self.pool = np.flatnonzero(allowed & (np.diff(self.ptr) > 0))
        self.title_count = np.bincount(self.train_title[self.pool], minlength=len(titles))
        self.knn = {scope: np.load(pt / f"{scope}_ix.npy", mmap_mode="r") for scope in ("test", "holdout")}
        self.knn_scores = {scope: np.load(pt / f"{scope}_sc.npy", mmap_mode="r") for scope in ("test", "holdout")}

    def training_examples(self, playlists, rng):
        targets = np.full((len(playlists), 20), -1, dtype=np.int32)
        for i, row in enumerate(playlists):
            ids = self.to_local[self.indices[self.ptr[row]:self.ptr[row + 1]]]
            ids = np.unique(ids[ids >= 0])
            if len(ids):
                targets[i, :min(len(ids), 20)] = rng.choice(ids, min(len(ids), 20), replace=False)
        valid = targets[:, 0] >= 0
        return self.train_title[playlists[valid]], targets[valid]


class Classifier(nn.Module):
    def __init__(self, width, title_n, priors, title_count):
        super().__init__()
        self.semantic = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 256), nn.GELU(),
                                      nn.Dropout(.12), nn.Linear(256, 128))
        self.exact = nn.Embedding(title_n, 128)
        nn.init.zeros_(self.exact.weight)
        self.labels = nn.Linear(128, len(priors))
        self.register_buffer("id_weight", torch.from_numpy((title_count / (title_count + 12.)).astype(np.float32)))
        with torch.no_grad():
            self.labels.bias.copy_(torch.from_numpy(priors - priors.mean()))

    def forward(self, title, vectors):
        representation = self.semantic(vectors[title].float()) + self.id_weight[title, None] * self.exact(title)
        return self.labels(representation)


def train(data, args):
    torch.manual_seed(81277)
    rng = np.random.default_rng(81277)
    text = torch.from_numpy(np.array(data.text)).to(args.device)
    model = Classifier(text.shape[1], len(text), data.log_prior, data.title_count).to(args.device)
    # Give labels with fewer examples a useful initial position using the archived
    # collaborative tower. Each label still learns its own weights from playlist titles.
    catalog = np.load(args.root / "nn/out_v2/item_emb.npy", mmap_mode="r")
    samples = torch.as_tensor(catalog[data.songs].astype(np.float32), device=args.device)
    with torch.no_grad():
        projection = torch.randn(samples.shape[1], model.labels.in_features, device=args.device)
        directions = F.normalize(F.normalize(samples, dim=1) @ projection, dim=1)
        model.labels.weight.copy_(.8 * directions)
    del samples
    optim = torch.optim.AdamW(model.parameters(), lr=.0016, weight_decay=.008)
    rows = rng.choice(data.pool, min(len(data.pool), args.fit), replace=False)
    if np.intersect1d(rows, data.holdout_pl).size:
        raise ValueError("A masked evaluation playlist entered classifier training")
    for epoch in range(args.epochs):
        rng.shuffle(rows)
        examples, positive = data.training_examples(rows, rng)
        target = torch.as_tensor(positive, device=args.device)
        title = torch.as_tensor(examples, device=args.device)
        model.train()
        total = 0.
        for start in range(0, len(title), 512):
            end = start + 512
            visible = target[start:end] >= 0
            logits = model(title[start:end], text)
            pos = logits.gather(1, target[start:end].clamp_min(0).long())
            loss = (logits.logsumexp(1) - (pos * visible).sum(1) / visible.sum(1)).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optim.step()
            total += loss.item() * len(pos)
        print(f"epoch {epoch + 1}: {len(examples):,} playlists, loss {total / len(title):.4f}", flush=True)
    torch.save({"weights": model.state_dict(), "track_ids": torch.from_numpy(data.songs),
                "fit_seed": 81277, "fit_count": len(rows), "epochs": args.epochs}, args.out / "classifier.pt")
    return model.eval(), text


@torch.inference_mode()
def retrieve(data, model, text, frame, test=False):
    rows = frame["rows"]
    observed = data.test_title[rows] if test else data.train_title[data.holdout_pl[rows]]
    active = np.flatnonzero((observed >= 0) & np.isin(frame["scenario"], TITLE_SCOPES["through_ten_seeds"]))
    tracks = np.full((len(rows), WIDTH), -1, dtype=np.int32)
    scores = np.full(tracks.shape, -np.inf, dtype=np.float32)
    ref, ref_values = tracks.copy(), scores.copy()
    contextual, contextual_scores = tracks.copy(), scores.copy()
    ref_context, ref_context_scores = tracks.copy(), scores.copy()
    for start in range(0, len(active), 128):
        indexes = active[start:start + 128]
        logits = model(torch.as_tensor(observed[indexes], device=text.device), text)
        values, result = logits.topk(WIDTH + 50)
        parent_tracks = frame["ids"][indexes]
        local = data.to_local[np.maximum(parent_tracks, 0)]
        active_parent = (parent_tracks >= 0) & (local >= 0)
        aligned = logits.gather(1, torch.as_tensor(np.maximum(local, 0), device=text.device).long()).cpu().numpy()
        ids = data.songs[result.cpu().numpy()]
        values = values.cpu().numpy()
        source = "test" if test else "holdout"
        for i, r in enumerate(indexes):
            lo, hi = frame["seed_ptr"][r:r + 2]
            visible = frame["seed_idx"][lo:hi]
            kept = np.flatnonzero(~np.isin(ids[i], visible))[:WIDTH]
            tracks[r], scores[r] = ids[i, kept], values[i, kept]
            native = data.knn[source][rows[r]]
            raw = data.knn_scores[source][rows[r]]
            valid = np.flatnonzero((native >= 0) & np.isfinite(raw) & ~np.isin(native, visible))
            order = valid[np.argsort(-raw[valid], kind="stable")]
            _, first = np.unique(native[order], return_index=True)
            keep = order[np.sort(first)[:WIDTH]]
            ref[r, :len(keep)], ref_values[r, :len(keep)] = native[keep], raw[keep]
            pos = np.flatnonzero(active_parent[i])
            by_title = pos[np.argsort(-aligned[i, pos], kind="stable")[:WIDTH]]
            contextual[r, :len(by_title)] = parent_tracks[i, by_title]
            contextual_scores[r, :len(by_title)] = aligned[i, by_title]
            seen = order[np.sort(first)]
            matched = seen[np.isin(native[seen], parent_tracks[i, parent_tracks[i] >= 0])][:WIDTH]
            ref_context[r, :len(matched)] = native[matched]
            ref_context_scores[r, :len(matched)] = raw[matched]
    return {"classifier": (tracks, scores), "title_knn": (ref, ref_values),
            "classifier_context": (contextual, contextual_scores), "title_knn_context": (ref_context, ref_context_scores)}


def ranked(frame, source, weight, scenario_codes):
    final = frame["final_ids"].copy()
    if not weight:
        return final
    for i in np.flatnonzero(np.isin(frame["scenario"], scenario_codes)):
        keep = source[0][i] >= 0
        proposal = source[0][i, keep]
        if not len(proposal):
            continue
        length = frame["lengths"][i]
        base, prior = frame["ids"][i, :length], frame["scores"][i, :length]
        # Use reciprocal rank with the same scale for the classifier and title-kNN.
        strength = 10. / (10. + np.arange(len(proposal)))
        ids, ix = np.unique(np.r_[base, proposal], return_inverse=True)
        values = np.full(len(ids), prior[min(95, len(prior) - 1)])
        values[ix[:len(base)]] = prior
        values[ix[len(base):]] += weight * max(prior[0] - prior[49], 1e-5) * strength
        priority = np.full(len(ids), len(base))
        priority[ix[:len(base)]] = np.arange(len(base))
        order = np.lexsort((ids, priority, -values))
        ids, values = ids[order], values[order]
        if frame["near_weights"][i]:
            present = frame["near_ids"][i] >= 0
            ids = rank_candidates(ids, values, frame["near_ids"][i, present], frame["near_scores"][i, present],
                                  [frame["near_weights"][i]])[0]
        final[i] = ids[:50]
    return final


def run(args):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True, exist_ok=False)
    data = Data(args.root, args.vocabulary)
    model, text = train(data, args)
    dev = parent_panel(args, "development_60000_65000")
    sources = retrieve(data, model, text, dev)
    sections = {"selection": np.arange(2000, 3500), "confirmation": np.arange(3500, 5000)}
    scores = {}
    for name, source in sources.items():
        scores[name] = {}
        for label, scenario_codes in TITLE_SCOPES.items():
            trial = {}
            for weight in GRID:
                rec = ranked(dev, source, weight, scenario_codes)
                trial[weight] = {key: quality(dev, rec, rows)["overall"]["score"] for key, rows in sections.items()}
            scores[name][label] = trial
    options = [(source, label, w) for source in ("classifier", "classifier_context") for label in TITLE_SCOPES for w in GRID]
    arm, chosen_scope, best = max(options, key=lambda case: (
        scores[case[0]][case[1]][case[2]]["selection"], -case[2], case[1] == "sparse_titles"))
    control = "title_knn_context" if arm == "classifier_context" else "title_knn"
    cls, knn = scores[arm][chosen_scope], scores[control][chosen_scope]
    approved = best > 0. and all(cls[best][s] > max(knn[best][s], cls[0.][s]) for s in sections)
    scope_codes = TITLE_SCOPES[chosen_scope]
    frozen = best if approved else 0.
    report = {"source": "https://www.kdd.org/kdd2020/accepted-papers/view/taming-pretrained-transformers-for-extreme-multi-label-text-classification.html",
              "train_count": args.fit, "epochs": args.epochs, "vocabulary": args.vocabulary,
              "label_initialization": "random projection of frozen B+C embeddings, trainable",
              "selection": scores, "proposed_weight": best, "frozen_weight": frozen, "title_scope": chosen_scope,
              "selected_arm": arm, "matched_control": control}
    for name in ("validation", "reserve_65000_70000"):
        frame = parent_panel(args, name)
        sources = retrieve(data, model, text, frame)
        top = ranked(frame, sources[arm], frozen, scope_codes)
        scope = np.arange(len(frame["rows"]))
        report[name] = {"parent": quality(frame, frame["final_ids"], scope), "selected": quality(frame, top, scope),
                        "knn_control": quality(frame, ranked(frame, sources[control], best, scope_codes), scope)}
        if name == "validation":
            if abs(report[name]["parent"]["overall"]["score"] - args.parent_score) > 1e-10:
                raise ValueError("Frozen parent score differs from the requested checkpoint")
            np.savez_compressed(args.out / "validation_top50.npz", rows=frame["rows"], top50=top)
    fixed = report["validation"]
    report["promoted"] = approved and fixed["selected"]["overall"]["score"] > max(args.parent_score, fixed["knn_control"]["overall"]["score"])
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2))
    if report["promoted"]:
        test = parent_panel(args, "test")
        tracks = ranked(test, retrieve(data, model, text, test, test=True)[arm], frozen, scope_codes)
        catalog = pq.ParquetFile(args.root / "proc/track_ids.parquet")
        report["submission_sha256"] = write_submission(args.root, args.out / "submission.csv", SimpleNamespace(masks=test),
                                                        catalog, test["playlist_ids"].tolist(), tracks)
        (args.out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"parent": args.parent_score, "proposal": best, "frozen": frozen,
                      "selected": fixed["selected"]["overall"], "promoted": report["promoted"]}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "dz")
    p.add_argument("--panels", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--parent-score", type=float, required=True)
    p.add_argument("--fit", type=int, default=220000)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--vocabulary", type=int, default=49152)
    p.add_argument("--device", default="cuda")
    p.add_argument("--wait-for-panels", type=int, default=0, help="Seconds to allow the parent publisher per input.")
    run(p.parse_args())
