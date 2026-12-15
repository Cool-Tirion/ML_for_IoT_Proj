"""Generate two self-contained sketches from the checked study recordings."""

from pathlib import Path
import numpy as np
import hashlib, json
import train

base = Path(__file__).resolve().parent
out = base.parent / "output" / "hardware"
out.mkdir(parents=True, exist_ok=True)
assert train.config == dict(
    seed=20261233,
    kind="1.0xp",
    length=40,
    k=2,
    hard=3,
    cw=4,
    lr=0.003,
    rounds=16,
    smooth=0,
)
for path, digest in json.loads((train.ROOT / "data/hashes.json").read_text()).items():
    assert hashlib.sha256((train.ROOT / path).read_bytes()).hexdigest() == digest


def array(name, x, typ="float"):
    fmt = (lambda a: f"{a:.9e}f") if typ == "float" else (lambda a: str(int(a)))
    a = x.ravel()
    return (
        f"const {typ} {name}[]={{\n"
        + "".join(
            ",".join(map(fmt, a[i : i + 24])) + ",\n" for i in range(0, len(a), 24)
        )
        + "};\n"
    )


seed = train.seed
initial = np.concatenate(
    [a.ravel() for a in train.init(seed, 9, 8)[:2] + train.init(seed + 1, 160, 16)]
)
assert initial.size == 2707
(out / "seed.bin").write_bytes(initial.tobytes())
rng = np.random.default_rng(seed + 71)
order = np.array([rng.permutation(2048) for _ in range(16)])
for u in (1, 2):
    d = out / f"Client{u}"
    d.mkdir(exist_ok=True)
    s = f'const int Participant={u}; const char DeviceName[]="WristFL{u}";\n'
    s += array("initial", initial) + array("orders", order, "uint16_t")
    for prefix, user, split in [
        ("train", u, "Train"),
        ("valid", u, "Validation"),
        ("test", u, "Test"),
        ("unseen", 3, "Test"),
    ]:
        g, y, _ = train.source(user, split)
        a = np.loadtxt(
            train.recording(user, split),
            delimiter=",",
            skiprows=1,
            usecols=(2, 3, 4),
            dtype="f",
        )
        s += array(prefix + "X", np.column_stack([g, a]))
        if prefix == "train":
            ends = np.linspace(39, len(g) - 1, 2048).round().astype(int)
            _, labels, weights = train.trainset(user, "1.0xp", 40, 2, 3, 4)
            s += array("ends", ends, "uint16_t") + array(
                "scale2", 2 * weights, "uint8_t"
            )
            y = labels
        s += array(prefix + "Y", y, "uint8_t")
    (d / "samples.h").write_text(s)
    (d / "engine.cpp").write_bytes((base / "engine.cpp").read_bytes())
    (d / (d.name + ".ino")).write_text("// See engine.cpp\n")
