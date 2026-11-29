"""Matched standalone contrastive retrieval and conditional native-score diversity."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def donor_index(root, donors, catalog):
    ptr = np.load(root / "proc/train_indptr.npy", mmap_mode="r")
    songs = np.load(root / "proc/train_indices.npy", mmap_mode="r")
    encoded = []
    for i, d in enumerate(donors):
        part = songs[ptr[d] : ptr[d + 1]]
        known = np.unique(part[(part >= 0) & (part < catalog)]).astype(np.int64)
        encoded.append(i * catalog + known)
    keys = np.concatenate(encoded)
    freq = np.bincount(keys % catalog, minlength=catalog)
    return torch.as_tensor(keys, device="cuda"), torch.as_tensor(
        np.log1p(freq).astype(np.float32), device="cuda"
    )


def train_global(args, views, native, bias, content, specialist, catalog, names, write):
    models, opts, history = {}, {}, {}
    keys, prior = donor_index(args.root, np.load(args.out / "donors.npy"), catalog)
    # Approximate the in-batch positive sampler by the counts of label slots
    # divided by the number of positive labels on that specific masked query.
    empirical = torch.zeros(catalog, device="cuda", dtype=torch.float32)
    for v in views:
        labels = v["candidates"][v["scene"] > 0, :12].long()
        good = labels >= 0
        weights = good.float() / good.sum(1, keepdim=True).clamp_min(1)
        empirical.scatter_add_(0, labels[good], weights[good])
    empirical /= empirical.sum()
    for arm in names:
        torch.manual_seed(2909)
        model = specialist().cuda()
        model.prior_weight = nn.Parameter(torch.tensor(0.30, device="cuda"))
        models[arm] = model
        opts[arm] = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        history[arm] = []
    for epoch in range(4):
        v = views[epoch % 2]
        rng = torch.Generator(device="cuda").manual_seed(5530 + epoch)
        active = torch.where(v["scene"] > 0)[0]
        order = active[torch.randperm(len(active), generator=rng, device="cuda")]
        stats = {arm: [] for arm in names}
        for ix in order.split(256):
            q, seed, sc, pool = [
                v[k][ix] for k in ("query", "seed", "scene", "candidates")
            ]
            positive = pool[:, :12] >= 0
            pick = (
                torch.rand(len(ix), device="cuda", generator=rng) * positive.sum(1)
            ).long()
            own = pool[torch.arange(len(ix), device="cuda"), pick].long()
            uniform = torch.randint(catalog, (768,), generator=rng, device="cuda")
            bank = torch.unique(torch.cat((own, uniform)))
            packed = ix[:, None] * catalog + bank[None]
            offset = torch.searchsorted(keys, packed).clamp_max(len(keys) - 1)
            ins = keys[offset] == packed
            observed = (bank[None, :, None] == seed[:, None, :]).any(2)
            target = ins & ~observed
            if not target.any(1).all():
                raise ValueError("Missing true donor track in standalone batch")
            chance = (
                (len(ix) * empirical[bank] + len(uniform) / catalog).clamp(max=1).log()
            )
            features = content[bank].float()
            track = pool.clamp_min(0).long()
            teacher = (native[track] @ q.to(native.dtype)[:, :, None]).squeeze(
                2
            ).float() + bias[track]
            fixed = teacher[:, 12:]
            t = F.normalize(fixed - fixed.mean(1, keepdim=True), dim=1)
            for arm in names:
                m = models[arm]
                vector = 3.0 * m(q, content, seed, sc)
                alpha = m.prior_weight.clamp(0, 2)
                raw = vector @ features.T + alpha * prior[bank]
                # The bank contains every row's deliberately sampled positive.
                # Correct the sampled negatives by their approximate inclusion probability.
                corrected = (
                    raw - torch.where(target, 0.0, chance[None, :])
                ).masked_fill(observed, -1e4)
                global_ce = -(corrected.log_softmax(1) * target).sum(1) / target.sum(1)
                extra = (
                    torch.bmm(content[track].float(), vector[:, :, None]).squeeze(2)
                    + alpha * prior[track]
                )
                compound = ((teacher + 0.35 * extra) / 1.4).masked_fill(pool < 0, -1e4)
                local_ce = -(compound.log_softmax(1)[:, :12] * positive).sum(
                    1
                ) / positive.sum(1)
                s = extra[:, 12:]
                corr = (F.normalize(s - s.mean(1, keepdim=True), dim=1) * t).sum(1)
                loss = (
                    global_ce.mean()
                    + 0.20 * local_ce.mean()
                    + (
                        0.65 * corr.relu().square().mean()
                        if arm == "decorrelated"
                        else 0
                    )
                )
                opts[arm].zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opts[arm].step()
                stats[arm].append(
                    torch.stack(
                        (
                            global_ce.mean().detach(),
                            local_ce.mean().detach(),
                            corr.mean().detach(),
                        )
                    )
                )
        for arm in names:
            history[arm].append(torch.stack(stats[arm]).mean(0).cpu().tolist())
        print(
            "Standalone epoch",
            epoch + 1,
            {k: v[-1] for k, v in history.items()},
            flush=True,
        )
    torch.save({k: v.state_dict() for k, v in models.items()}, args.out / "models.pt")
    np.save(args.out / "prior.npy", prior.half().cpu().numpy())
    write(args.out / "training.json", history)
    return models, prior
