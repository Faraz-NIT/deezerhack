"""Replay archived out-of-fold xenc2/3 scores and inventory their required inputs."""

import argparse
import gc
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch


def main(out):
    root = Path.home() / "dz"
    sys.path.insert(0, str(root / "xenc"))
    import xenc

    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    rows = np.arange(60100, 60132)
    result = {}
    for run, feature, folder in (("x2a", "xenc2", "feat"), ("x3a", "xenc3", "xenc")):
        stem = f"v3_{run}_f2of5_s0"
        ck = torch.load(
            root / "xenc" / (stem + ".pt"), map_location="cpu", weights_only=False
        )
        cfg = SimpleNamespace(**ck["args"])
        tab = xenc.load_tables(cfg)
        sampler = xenc.QSet(cfg, "holdout")
        assert list(sampler.fn) == list(ck["features"])
        # The x2a checkpoint predates optional within-query tab statistics and
        # scenario-specific heads. Recover these options from trainable shapes.
        width = ck["state"]["tab.0.weight"].shape[1]
        if width not in (2 * sampler.F, 4 * sampler.F):
            raise ValueError("Unrecognized tabular width")
        inferred = dict(
            qnorm=int(width == 4 * sampler.F),
            scond=int(any(k.startswith("film.") for k in ck["state"])),
        )
        for k, v in inferred.items():
            if k in ck["cfg"] and ck["cfg"][k] != v:
                raise ValueError(k)
            ck["cfg"][k] = v
        model = xenc.XEnc(ck["cfg"], tab, sampler.F, sampler.S, ck["norm"]).cuda()
        model.load_state_dict(ck["state"])
        pred = xenc.predict(model.eval(), sampler, rows, bs=16)
        target = np.load(
            root / folder / ("v3_holdout_" + feature + ".npy"), mmap_mode="r"
        )[rows, :, 0]
        valid = (sampler.cand[rows] >= 0) & np.isfinite(target)
        delta = np.abs(pred.astype(float) - target.astype(float))[valid]
        rr = np.corrcoef(pred[valid], target[valid])[0, 1]
        feature_map = {}
        for b in sampler.blocks:
            path = (
                root
                / "feat"
                / ("v3_" + ("" if b == "X" else b + "_") + "features.json")
            )
            feature_map[b] = json.loads(path.read_text())
        result[feature] = dict(
            source=stem,
            rows=rows.tolist(),
            pairs=int(valid.sum()),
            columns=sampler.F,
            features=feature_map,
            qnorm=int(ck["cfg"]["qnorm"]),
            notab=int(ck["cfg"]["notab"]),
            qdot=int(ck["cfg"]["qdot"]),
            logit_correlation=float(rr),
            median_abs_error=float(np.median(delta)),
            max_abs_error=float(np.max(delta)),
            exact_fraction=float(np.mean(delta == 0)),
        )
        print(feature, sampler.F, rr, np.max(delta), flush=True)
        (out / "native_replay.json").write_text(json.dumps(result, indent=2))
        del tab, model, sampler, ck
        gc.collect()
        torch.cuda.empty_cache()
        if rr < 0.997:
            raise ValueError("Archived fold has insufficient agreement")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
