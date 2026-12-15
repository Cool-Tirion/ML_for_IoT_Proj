"""Verify the Arduino run and package it without overwriting the simulation."""

from pathlib import Path
import argparse
import ast
import csv
import hashlib
import json
import shutil
import zlib

import numpy as np
import train
from export import generate

ROOT = train.ROOT
MODELS = ("FedAvg", "Local1", "Local2")
PARAMS = {k: v for k, v in train.config.items() if k != "seed"}
SPEC = tuple(PARAMS[k] for k in ("kind", "length", "k"))


def tensors(path):
    with np.load(path) as f:
        return [f[f"arr_{i}"].copy() for i in range(6)]


def pack(weights):
    return np.concatenate([a.ravel() for a in weights]).astype("<f")


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def audit(run):
    records = [
        json.loads(line) for line in (run / "validation.jsonl").read_text().splitlines()
    ]
    assert len(records) == 32
    assert [r["epoch"] for r in records] == list(range(1, 17)) * 2
    assert [r["mode"] for r in records] == ["FedAvg"] * 16 + ["Local"] * 16
    assert records[0]["crc"] == records[16]["crc"]
    assert all(r["us"][0] > 0 and r["us"][1] > 0 for r in records)
    val = []
    for r in records:
        i = r["epoch"]
        if r["mode"] == "FedAvg":
            raw = [pack(tensors(run / f"Client{u}_{i}.npz")) for u in (1, 2)]
            assert [zlib.crc32(x.tobytes()) for x in raw] == r["crc"]
            glob = tensors(run / f"Global_{i}.npz")
            np.testing.assert_array_equal((raw[0] + raw[1]) * 0.5, pack(glob))
        for u in (1, 2):
            m = r["scores"][u - 1]
            counts = np.bincount(train.source(u, "Validation")[1][39:])
            assert np.array_equal(np.sum(m["cm"], axis=1), counts)
            if r["mode"] == "FedAvg":
                replay = train.evaluate(glob, *SPEC, u, "Validation")
                if replay["cm"] != m["cm"]:
                    print("Validation confusion count difference", i, u)
            val.append(
                dict(
                    mode=r["mode"],
                    epoch=i,
                    participant=u,
                    macro=m["macro"],
                    accuracy=m["accuracy"],
                    train_ms=r["us"][u - 1] / 1000,
                    round_seconds=r["seconds"],
                    local_crc=r["crc"][u - 1],
                )
            )
    write_csv(run / "validation.csv", val)
    np.testing.assert_array_equal(
        pack(tensors(run / "Global_16.npz")), pack(tensors(run / "FedAvg.npz"))
    )
    for u in (1, 2):
        assert (
            zlib.crc32(pack(tensors(run / f"Local{u}.npz")).tobytes())
            == records[-1]["crc"][u - 1]
        )
    result = read_csv(run / "test.csv")
    assert len(result) == 9
    check = []
    timing = []
    for name in MODELS:
        w = tensors(run / (name + ".npz"))
        for u in (1, 2, 3):
            (saved,) = [r for r in result if r["model"] == name and int(r["user"]) == u]
            measured = np.array(ast.literal_eval(saved["cm"]))
            assert np.array_equal(
                measured.sum(axis=1), np.bincount(train.source(u, "Test")[1][39:])
            )
            f = 2 * measured.diagonal() / (measured.sum(0) + measured.sum(1))
            assert abs(float(saved["macro"]) - f.mean()) < 1.0e-10
            replay = train.evaluate(w, *SPEC, u, "Test")
            diff = int(np.abs(measured - np.array(replay["cm"])).sum() // 2)
            check.append(
                dict(
                    model=name,
                    participant=u,
                    board_macro=float(saved["macro"]),
                    replay_macro=replay["macro"],
                    confusion_count_distance=diff,
                    edge=replay["edge"],
                    duplicate=replay["duplicate"],
                    broken=replay["broken"],
                    static_fp=replay["static_fp"],
                    false_active=replay["fp"],
                    miss=replay["miss"],
                )
            )
            timing.extend(train.phases(name, w, SPEC, u))
        print(
            name,
            "board macro",
            [round(r["board_macro"], 6) for r in check[-3:]],
            "mean",
            np.mean([r["board_macro"] for r in check[-3:]]),
        )
    write_csv(run / "host_replay.csv", check)
    write_csv(run / "host_phases.csv", timing)
    errors = {}
    for name, clients in [("Client1", (1,)), ("Client2", (2,)), ("Global", (1, 2))]:
        _, w = next(train.fit(**PARAMS, users=clients))
        error = np.abs(pack(w) - pack(tensors(run / (name + "_1.npz"))))
        errors[name] = dict(maximum=float(error.max()), mean=float(error.mean()))
        assert error.max() < 1e-4
    stats = dict(
        first_epoch_abs_error=errors,
        total_round_seconds=sum(r["seconds"] for r in records),
        mean_client_ms=np.mean([r["us"] for r in records], axis=0).tolist(),
        fedavg_round_seconds=float(np.mean([r["seconds"] for r in records[:16]])),
        independent_round_seconds=float(np.mean([r["seconds"] for r in records[16:]])),
        confusion_count_distance=sum(r["confusion_count_distance"] for r in check),
    )
    stats["mean_client_ms"] = [x / 1000 for x in stats["mean_client_ms"]]
    (run / "audit.json").write_text(json.dumps(stats, indent=2))
    print(stats)
    d = run / "gesture"
    d.mkdir(exist_ok=True)
    shutil.copyfile(ROOT / "firmware/gesture/gesture.ino", d / "gesture.ino")
    (d / "weights.h").write_text(
        generate(run / "FedAvg.npz"), encoding="ascii", newline="\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    audit(parser.parse_args().run)
