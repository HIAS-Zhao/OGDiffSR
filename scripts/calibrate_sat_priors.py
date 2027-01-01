"""Refit the training-only LR router, difficulty model and conditional envelope."""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ogdiffsr.data import entries, read, tensor
from ogdiffsr.sat import DIMS, bands, components, descriptors, edges, features, patches


def enlarged(lp):
    with Image.open(lp) as im:
        return tensor(im.resize((600, 600), Image.Resampling.BICUBIC), "cpu")


def codebook(classes, out):
    from sklearn.cluster import MiniBatchKMeans

    samples = []
    for category, items in classes.items():

        def key(item, category=category):
            return f"HR/{category}/{item[1].name}"

        for lp, hp in sorted(
            items,
            key=lambda q: hashlib.sha256(("group-v1/" + key(q)).encode()).digest(),
        )[:8]:
            v = descriptors(enlarged(lp))[0].numpy()
            seed = int.from_bytes(
                hashlib.sha256(key((lp, hp)).encode()).digest()[:8], "big"
            )
            samples.append(
                v[np.random.default_rng(seed).choice(len(v), 128, replace=False)]
            )
    x = np.concatenate(samples)
    mean = x.mean(0)
    sd = x.std(0).clip(0.001)
    model = MiniBatchKMeans(n_clusters=32, batch_size=1024, n_init=5, random_state=123)
    model.fit((x - mean) / sd)
    centers = model.cluster_centers_
    np.savez(out / "lr_codebook.npz", mean=mean, sd=sd, centers=centers)

    def classify(up):
        v = (descriptors(up) - torch.from_numpy(mean)) / torch.from_numpy(sd)
        return torch.cdist(v, torch.from_numpy(centers)[None]).argmin(-1)

    return classify


def cohorts(groups):
    sets = [[] for _ in range(3)]
    # Check content hashes across partitions to avoid duplicate calibration images.
    seen = set()
    for cls, items in sorted(groups.items()):
        kept = []
        for l, h in sorted(
            items,
            key=lambda pair: hashlib.sha256(
                ("lr-uncertainty/v1/" + pair[0].name).encode()
            ).digest(),
        ):
            with Image.open(h) as im:
                key = hashlib.sha256(im.convert("RGB").tobytes()).digest()
            if key in seen:
                continue
            kept.append((l, h))
            seen.add(key)
            if len(kept) == 18:
                break
        assert len(kept) == 18
        for i in range(3):
            sets[i].extend(kept[i * 6 : (i + 1) * 6])
    return sets


def examples(pairs):
    for lp, hp in pairs:
        lr, hr = read(lp, "cuda"), read(hp, "cuda")
        p = patches(lr)
        # Predict spatial Haar coefficients, keeping signed phase and channel.
        coeffs = [
            F.unfold(v, k, stride=k).transpose(1, 2)
            for v, k in zip(bands(hr).values(), (4, 4, 4, 2))
        ]
        y = torch.cat(coeffs, -1)[0]
        sample = torch.arange(
            int(hashlib.sha256(lp.name.encode()).hexdigest()[:6], 16) % 4,
            len(y),
            4,
            device=lr.device,
        )
        yield p[:, sample], y[sample], lr, sample


def linear_x(p):
    x = p.flatten(-3)[0]
    return torch.cat((x, torch.ones_like(x[:, :1])), 1)


def regress(groups, out):
    fit, cal, _ = groups
    xx = xy = None
    for p, y, _, _ in examples(fit):
        x = linear_x(p).double()
        if xx is None:
            xx = x.T @ x
            xy = x.T @ y.double()
        else:
            xx += x.T @ x
            xy += x.T @ y.double()
    ridge = 1.0e-4 * xx.diag().mean()
    reg = torch.eye(len(xx), device="cuda", dtype=xx.dtype) * ridge
    reg[-1, -1] = 0
    coef = torch.linalg.solve(xx + reg, xy).float()

    def target(p, y):
        return ((linear_x(p) @ coef - y).square().mean(-1) + 1.0e-6).log()

    xs = []
    ys = []
    for p, y, _, _ in examples(cal):
        xs.append(features(p)[0])
        ys.append(target(p, y))
    x, y = torch.cat(xs), torch.cat(ys)
    mean, std = x.mean(0), x.std(0).clamp_min(0.001)
    x = (x - mean) / std
    model = torch.nn.Sequential(
        torch.nn.Linear(x.shape[-1], 24), torch.nn.SiLU(), torch.nn.Linear(24, 1)
    ).cuda()
    ymean, ystd = y.mean(), y.std()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    for i in range(1200):
        j = torch.randint(len(x), (1024,), device="cuda")
        pred = model(x[j]).flatten()
        loss = F.mse_loss(pred, (y[j] - ymean) / ystd)
        opt.zero_grad()
        loss.backward()
        opt.step()

    def arr(t):
        return t.detach().cpu().numpy()

    with torch.no_grad():
        cuts = torch.quantile(
            model(x).flatten(), torch.arange(1, 100, device="cuda") / 100
        )
    assert torch.all(cuts[1:] > cuts[:-1])
    np.savez(
        out / "predictability_mlp.npz",
        **{
            k: arr(t)
            for k, t in {
                "mean": mean,
                "std": std,
                "w1": model[0].weight,
                "b1": model[0].bias,
                "w2": model[2].weight,
                "b2": model[2].bias,
                "cuts": cuts,
            }.items()
        },
    )

    return coef


@torch.no_grad()
def envelope(groups, coef, classify, output):
    def collect(rows):
        ids, values = [], []
        for (lp, _), (p, y, _, j) in zip(rows, examples(rows), strict=True):
            ids.append(classify(enlarged(lp)).cuda()[0, j])
            values.append(y - linear_x(p) @ coef)
        return torch.cat(ids), torch.cat(values)

    tab = {"coef": coef}
    ci, ce = collect(groups[1])
    qi, qe = collect(groups[2])
    for b, (a, z) in DIMS.items():
        params = {k: [] for k in ("bias", "axes", "eig", "tail", "qsph", "qell")}
        for group in range(32):
            x = ce[ci == group, a:z]
            assert len(x) > 60
            bias = x.mean(0)
            c = x - bias
            E, V = torch.linalg.eigh(c.T @ c / len(c))
            floor = E.mean() * 0.05 + 1.0e-8
            eig = E[-4:].clamp_min(floor)
            axes = V[:, -4:].T
            tail = E[:-4].mean().clamp_min(floor)
            err = qe[qi == group, a:z] - bias
            assert len(err) > 60
            norm = err.square().sum(1)
            pr = (err @ axes.T).square()
            ell = (pr / eig).sum(1) + (norm - pr.sum(1)).clamp_min(0) / tail
            for key, value in zip(
                params,
                [
                    bias,
                    axes,
                    eig,
                    tail,
                    torch.quantile(norm, 0.9),
                    torch.quantile(ell, 0.9),
                ],
            ):
                params[key].append(value)
        tab.update({b + "_" + key: torch.stack(v) for key, v in params.items()})

    np.savez(
        output / "mahalanobis_envelope.npz",
        **{k: v.cpu().numpy() for k, v in tab.items()},
    )


def risk(root, reference, relaxed, classify, output):
    """The two pilot directories must contain paired PNGs for the same 300 train IDs."""
    samples = {"fit": [], "check": []}
    for side, records in samples.items():
        for name in entries("risk_" + side):
            native = read(root / "lr" / name, "cpu")
            up = enlarged(root / "lr" / name)
            gt = read(root / "hr" / name, "cpu")

            def error(folder, name=name, gt=gt):
                return F.avg_pool2d(
                    (read(folder / name, "cpu") - gt).square(), 8, 8
                ).mean(1)

            base = error(reference)
            delta = (error(relaxed) - base) / base.mean().clamp_min(1e-8)
            edge, cls = edges(native), classify(up)
            labels = components(cls, edge)[0]
            count = torch.bincount(labels)[labels]
            tier = (count > 1).long() + (count > 8).long()
            m = ~edge.flatten()
            columns = (cls, descriptors(up)[..., -1], tier, delta)
            records.append(np.column_stack([v.flatten()[m].numpy() for v in columns]))
    fit = np.concatenate(samples["fit"])
    cl = fit[:, 0].astype(int)
    cuts = np.array(
        [np.quantile(fit[cl == k, 1], [0.25, 0.5, 0.75]) for k in range(32)],
        dtype="float32",
    )

    def bins(row):
        cls = row[:, 0].astype(int)
        return (cls * 4 + (row[:, 1, None] > cuts[cls]).sum(1)) * 3 + row[:, 2].astype(
            int
        )

    ix = bins(fit)
    n = np.bincount(ix, minlength=384)
    total = np.bincount(ix, weights=fit[:, 3], minlength=384)
    parent = total.reshape(32, 12).sum(1) / n.reshape(32, 12).sum(1).clip(1)
    estimate = (total + 256 * np.repeat(parent, 12)) / (n + 256)
    order = np.argsort(-estimate)
    mass = estimate[order].clip(0) * n[order]
    assert mass.sum() > 0
    mask = np.zeros(384, dtype=bool)
    mask[order[: np.searchsorted(mass.cumsum(), 0.8 * mass.sum()) + 1]] = True

    table = output / "risk_table.npz"
    np.savez(
        table,
        cuts=cuts,
        protect=mask.reshape(32, 4, 3),
        predicted=estimate.reshape(32, 4, 3),
    )
    summary = {}
    for side, rows in samples.items():
        protected, rest, fractions = [], [], []
        for row in rows:
            yes = mask[bins(row)]
            if yes.any() and (~yes).any():
                protected.append(row[yes, 3].mean())
                rest.append(row[~yes, 3].mean())
                fractions.append(yes.mean())
        differences = np.array(protected) - rest
        draws = np.random.default_rng(123).integers(
            0, len(differences), (4000, len(differences))
        )
        summary[side] = {
            "images": len(rows),
            "comparable_images": len(differences),
            "protected_fraction": float(np.mean(fractions)),
            "protected_mse_delta": float(np.mean(protected)),
            "other_mse_delta": float(np.mean(rest)),
            "risk_gap": float(differences.mean()),
            "interval": np.quantile(
                differences[draws].mean(1), [0.025, 0.975]
            ).tolist(),
        }

    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Position-preserving pilot PNGs")
    parser.add_argument(
        "--relaxed", type=Path, help="Correspondence-relaxed pilot PNGs"
    )
    args = parser.parse_args()
    if bool(args.reference) != bool(args.relaxed):
        parser.error("Supply both pilot directories together")
    root = args.data / "aid_train"
    args.out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(1234)
    torch.set_num_threads(2)
    classes = defaultdict(list)
    for text in entries("aid_train"):
        name = Path(text).stem + ".png"
        classes[Path(text).parent.name].append((root / "lr" / name, root / "hr" / name))
    classify = codebook(classes, args.out)
    if args.reference:
        risk(root, args.reference, args.relaxed, classify, args.out)
    else:
        print("Risk refit skipped. It requires both pilot reconstructions.")
    groups = cohorts(classes)
    coef = regress(groups, args.out)
    envelope(groups, coef, classify, args.out)


if __name__ == "__main__":
    main()
