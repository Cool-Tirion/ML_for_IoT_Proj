"""Federated and local gesture classification on recorded IMU windows."""

import csv, hashlib, json
from pathlib import Path
from functools import lru_cache
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
folder = ROOT / "output"
config = json.loads((ROOT / "config.json").read_text())
seed = config["seed"]


def recording(u, split):
    return ROOT / "data" / str(u) / (split.lower() + ".csv")


@lru_cache(None)
def source(u, split):
    """Return angular rates, class indices and event IDs. Right events use an offset of 64."""
    with recording(u, split).open() as stream:
        rows = list(csv.DictReader(stream))
    if len({r["segment"] for r in rows}) != 1:
        raise ValueError("Expected one continuous segment")
    assert np.all(np.diff([int(x["t_ms"]) for x in rows]) == 20)
    g = np.array([[float(x["g" + k + "_dps"]) for k in "xyz"] for x in rows], "f")
    y = np.array([["LEFT", "RIGHT", "NONE"].index(x["label"]) for x in rows])
    starts = (y != 2) & (y != np.r_[2, y[:-1]])
    ev = np.cumsum(starts)
    assert ev[-1] == (21 if u == 3 else 20)
    return g, y, np.where(y == 2, 0, ev + y * 64)


def init(seed, n, h):
    rng = np.random.default_rng(seed)

    def mat(a, b):
        return rng.normal(0, np.sqrt(2 / a), (a, b)).astype("f")

    return [mat(n, h), np.zeros(h, "f"), mat(h, 3), np.zeros(3, "f")]


def predict(w, x):
    W, b, V, d = w
    h = x @ W + b
    h = np.maximum(h, 0.1 * h)
    a = h @ V + d
    p = np.exp(a - a.max(-1, keepdims=True))
    return h, p / p.sum(-1, keepdims=True)


def conv(w, x):
    """Pointwise convolution over pooled frames, then two dense layers."""
    a = x @ w[0] + w[1]
    z = np.maximum(a, 0.1 * a).reshape(len(x), -1)
    return a, z, *predict(w[2:], z)


def counts(p, ids):
    q = p.argmax(1)
    t = np.flatnonzero((q != 2) & (q != np.r_[[2] * 5, q[:-5]]))
    ok = (ids[t] > 0) & (ids[t] // 64 == q[t])
    hits = [len(set((ids[t] * 5 + t % 5)[ok & (q[t] == k)])) for k in range(2)]
    return np.array(
        hits
        + [
            int(sum(ids[t] == 0)),
            int(sum((ids[t] != 0) & ~ok)),
            int(sum(ok) - sum(hits)),
        ]
    )


def score(c, n=100):
    t = sum(c[:2])
    return 2 * t / (n + sum(c))


@lru_cache(None)
def meta(u, s):
    g, y, _ = source(u, s)
    t = np.arange(len(y))
    active = np.flatnonzero(y != 2)
    j = active.searchsorted(t)
    dist = np.minimum(
        abs(t - active[j - 1]), abs(t - active[j.clip(max=len(active) - 1)])
    )
    # Diagnostic only: NONE far from labels, negative rotation followed by positive on same axis.
    v = np.lib.stride_tricks.sliding_window_view(g[:, :2], 40, axis=0)
    neg = np.maximum(-v, 0).cumsum(-1)
    pos = np.maximum(v, 0)[:, :, ::-1].cumsum(-1)[:, :, ::-1]
    rev = ((neg[:, :, :-1] >= 500) & (pos[:, :, 1:] >= 500)).any((1, 2))
    return dist, rev


@lru_cache(None)
def inputs(u, s, kind, length, k):
    g, y, ids = source(u, s)
    x = g / 180
    if kind.endswith("p"):
        x = np.column_stack([np.maximum(x, 0), np.maximum(-x, 0)])
    z = np.lib.stride_tricks.sliding_window_view(x, length, axis=0).transpose(0, 2, 1)
    path = recording(u, s)
    a = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(2, 3, 4), dtype="f")
    aw = np.lib.stride_tricks.sliding_window_view(a, length, axis=0).transpose(0, 2, 1)
    # Subtract each axis' own mean over this observed window. No absolute gravity vector.
    dynamic = (aw - aw.mean(axis=1, keepdims=True)) * float(kind[0:3])
    # Pool sign-specific angular travel in short subintervals.
    a = np.concatenate([z, dynamic], axis=2).reshape(len(z), length // k, k, -1)
    return a.mean(2)


def trainset(u, kind, length, k, hard, cw):
    g, y, _ = source(u, "Train")
    end = np.linspace(length - 1, len(g) - 1, 2048).round().astype(int)
    far = meta(u, "Train")[0][end] > 10
    moving = np.linalg.norm(g[end[:, None] - np.arange(12)], axis=2).max(1) > 70
    # X negative travel in a NONE window can include upward motion and its return.
    up = np.maximum(-g[end[:, None] - np.arange(length), 0], 0).sum(1) >= 500
    weight = np.where(
        y[end] != 2,
        np.where(y[end] == 1, cw, 1.5),
        np.where(far & moving, np.where(up, hard * 2, hard), np.where(up, 2, 1)),
    ).astype("f")
    return inputs(u, "Train", kind, length, k)[end - length + 1], y[end], weight


def fit(kind, length, k, hard, cw, lr, rounds, smooth, users=(1, 2)):
    ds = [trainset(u, kind, length, k, hard, cw) for u in users]
    x = ds[0][0]
    w = init(seed, x.shape[2], 8)[:2] + init(seed + 1, 8 * x.shape[1], 16)
    states = [[[np.zeros_like(a) for a in w] for _ in range(2)] for u in users]
    rng = np.random.default_rng(seed + 71)
    for r in range(rounds):
        order = rng.permutation(2048).reshape(-1, 32)
        local = []
        for (X, Y, wt), (m, v) in zip(ds, states):
            q = [a.copy() for a in w]
            for t, idx in enumerate(order, 64 * r + 1):
                x, y = X[idx], Y[idx]
                a, z, h, p = conv(q, x)
                p[np.arange(len(y)), y] -= 1
                p *= (wt[idx] / wt[idx].sum())[:, None]
                dh = (p @ q[4].T) * np.where(h > 0, 1.0, 0.1).astype("f")
                da = (dh @ q[2].T).reshape(a.shape) * np.where(a > 0, 1.0, 0.1).astype(
                    "f"
                )
                da = da.reshape(-1, da.shape[-1])
                grads = [
                    x.reshape(len(da), -1).T @ da,
                    da.sum(0),
                    z.T @ dh,
                    dh.sum(0),
                    h.T @ p,
                    p.sum(0),
                ]
                for i, g in enumerate(grads):
                    m[i] = 0.9 * m[i] + 0.1 * g
                    v[i] = 0.999 * v[i] + 0.001 * g * g
                    q[i] -= (
                        lr
                        * (m[i] / (1 - 0.9**t))
                        / (np.sqrt(v[i] / (1 - 0.999**t)) + 1e-7)
                    )
                # Regularize neighboring temporal weights during training only.
                dense = q[2].reshape(-1, 8, 16)
                change = smooth * np.diff(dense, axis=0)
                dense[:-1] += change
                dense[1:] -= change
            local.append(q)
        w = [np.mean(a, axis=0) for a in zip(*local)]
        yield r + 1, w


def evaluate(w, kind, length, k, u, s):
    _, y, ids = source(u, s)
    y, ids = y[39:], ids[39:]
    dist, rev = meta(u, s)
    far = dist[39:] > 10

    x = inputs(u, s, kind, length, k)[40 - length :]
    p = conv(w, x)[-1]
    q = p.argmax(1)
    cm = np.bincount(y * 3 + q, minlength=9).reshape(3, 3)
    f = 2 * cm.diagonal() / (cm.sum(0) + cm.sum(1))
    c = counts(p, ids)
    static = (
        np.lib.stride_tricks.sliding_window_view(
            np.linalg.norm(source(u, s)[0], axis=1), 40
        ).max(1)
        < 25
    ) & (y == 2)
    up = (
        np.maximum(
            -np.lib.stride_tricks.sliding_window_view(source(u, s)[0][:, 0], 40), 0
        ).sum(1)
        >= 500
    )
    broken = holes = missR = 0
    for event in np.unique(ids[ids >= 64]):
        right = q[ids == event] == 1
        gaps = (
            right.cumsum().astype(bool)
            & right[::-1].cumsum()[::-1].astype(bool)
            & ~right
        )
        broken += int(gaps.any())
        holes += sum(gaps)
        missR += int(not right.any())
    return dict(
        user=u,
        up_n=sum(up & far),
        up_left=sum(up & far & (q == 0)),
        far_left=sum(far & (q == 0)),
        left_fp=cm[2, 0],
        broken=broken,
        holes=holes,
        missR=missR,
        static_n=sum(static),
        static_fp=sum(static & (q != 2)),
        macro=f.mean(),
        accuracy=np.mean(q == y),
        fp=cm[2, :2].sum(),
        far_fp=sum(far & (q != 2)),
        rev_fp=sum(far & rev & (q != 2)),
        rev_n=sum(far & rev),
        miss=cm[:2, 2].sum(),
        wrong=cm[0, 1] + cm[1, 0],
        edge=score(c, 5 * len(set(ids) - {0})),
        duplicate=c[4],
        cm=cm.tolist(),
    )


def summary(rows):
    return {
        k: (np.mean if k in ["macro", "accuracy", "edge"] else np.sum)(
            [r[k] for r in rows]
        ).item()
        for k in rows[0]
        if k not in ("cm", "user")
    }


def save(name, rows):
    with (folder / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def search():
    """Optional validation sweep. The test data never enter the ranking function."""
    rows = []
    top = -1
    for kind in ["0.5xp", "1.0xp", "0.7xg"]:
        for length, k in [(40, 2), (40, 4), (40, 5)]:
            for hard, cw, smooth in [
                (h, c, b) for h, c in [(3, 4), (5, 5), (3, 6)] for b in [0, 0.025]
            ]:
                lr = 0.003
                for r, w in fit(kind, length, k, hard, cw, lr, 16, smooth):
                    if r % 4:
                        continue
                    a = summary(
                        [evaluate(w, kind, length, k, u, "Validation") for u in (1, 2)]
                    )
                    cfg = dict(
                        kind=kind,
                        length=length,
                        k=k,
                        hard=hard,
                        cw=cw,
                        lr=lr,
                        rounds=r,
                        smooth=smooth,
                    )
                    objective = (
                        a["macro"]
                        - 0.00065 * a["far_fp"]
                        - 0.001 * a["rev_fp"]
                        + 0.2 * a["edge"]
                        - 0.002 * a["up_left"]
                        - 0.003 * a["broken"]
                        - 0.0003 * a["left_fp"]
                        - 0.001 * a["far_left"]
                    )
                    rows.append(dict(**cfg, **a, objective=objective))
                    if objective > top:
                        top, params = objective, cfg
        print(kind, top, params, flush=True)
    save("validation.csv", rows)

    return params


def phases(name, w, spec, u):
    """Check all five possible start offsets of the 100 ms prediction interval."""
    ids = source(u, "Test")[2][39:]
    q = conv(w, inputs(u, "Test", *spec))[-1].argmax(1)
    for phase in range(5):
        events = ids[phase::5]
        breaks = miss = 0
        for ev in np.unique(ids[ids >= 64]):
            right = q[phase::5][events == ev] == 1
            miss += int(not right.any())
            breaks += int(sum(np.diff(np.r_[False, right, False].astype(int)) == 1) > 1)
        yield dict(name=name, user=u, phase=phase, breaks=breaks, miss=miss)


def verify_csv(name, reference=None):
    with (ROOT / "results" / (reference or name)).open() as expected, (
        folder / name
    ).open() as actual:
        ref = list(csv.DictReader(expected))
        rows = list(csv.DictReader(actual))
    if len(rows) != len(ref):
        raise ValueError(f"Row count mismatch in {name}")
    for i, (r, t) in enumerate(zip(rows, ref)):
        for key, val in t.items():
            if r[key] == val:
                continue
            if not np.isclose(float(r[key]), float(val), rtol=0, atol=1e-6):
                raise ValueError(f"{name} row {i+2}, {key}: {r[key]} vs {val}")


def run(sweep=False, check=True):
    for path, digest in json.loads((ROOT / "data/hashes.json").read_text()).items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {path}")
    folder.mkdir(exist_ok=True)
    params = {k: v for k, v in config.items() if k != "seed"}
    if sweep:
        winner = search()
        if check and winner != params:
            raise ValueError(f"Different validation winner: {winner}")
        if check:
            try:
                verify_csv("validation.csv")
                print("Validation matched the MKL reference.")
            except ValueError:
                verify_csv("validation.csv", "validation_openblas.csv")
                print("Validation matched the OpenBLAS reference.")
    spec = [params[j] for j in ("kind", "length", "k")]
    tests, offsets = [], []
    for name, users in [("FedAvg", (1, 2)), ("Local1", (1,)), ("Local2", (2,))]:
        for _, w in fit(**params, users=users):
            pass
        np.savez(folder / (name + ".npz"), *w)
        rows = [evaluate(w, *spec, u, "Test") for u in (1, 2, 3)]
        tests.extend(dict(model=name, **m) for m in rows)
        for u in (1, 2, 3):
            offsets.extend(phases(name, w, spec, u))
        print(
            name,
            "Macro F1",
            *[f"{r['macro']:.4%}" for r in rows],
            "mean",
            f"{summary(rows)['macro']:.4%}",
        )
    save("test.csv", tests)
    save("phases.csv", offsets)
    if check:
        for name in ("FedAvg", "Local1", "Local2"):
            with np.load(ROOT / "models" / (name + ".npz")) as ref, np.load(
                folder / (name + ".npz")
            ) as current:
                for key in ref.files:
                    np.testing.assert_allclose(
                        current[key], ref[key], atol=1e-5, rtol=1e-5
                    )
        for name in ("test.csv", "phases.csv"):
            verify_csv(name)
        print("Weights, window metrics and phase diagnostics match the reference.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sweep", action="store_true", help="Also run the full validation search"
    )
    parser.add_argument(
        "--no-check",
        action="store_true",
        help="Skip model and result comparisons for exploratory runs",
    )
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.sweep, not args.no_check)
