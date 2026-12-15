"""Coordinate two Nano 33 BLE clients. No host gradients or host inference."""

import asyncio, json, struct, time, zlib, math, csv
from contextlib import AsyncExitStack
from pathlib import Path
from datetime import datetime
import numpy as np
from bleak import BleakClient, BleakScanner

ROOT = Path(__file__).resolve().parents[1]
TX = "cc37f201-7c00-4e58-a242-1cd56189ee30"
RX = "cc37f202-7c00-4e58-a242-1cd56189ee30"
WEIGHTS = struct.Struct("<2707f")
NAMES = ("WristFL1", "WristFL2")


class Board:
    def __init__(self, name, client):
        self.name = name
        self.client = client
        self.queue = asyncio.Queue()
        self.chunk = min(196, client.mtu_size - 7)
        self.traffic = 0

    async def request(self, op, epoch, offset=0, data=b""):
        header = struct.pack("<cBH", op.encode(), epoch, offset)
        for attempt in range(3):
            self.traffic += len(header) + len(data)
            await self.client.write_gatt_char(TX, header + data, response=True)
            try:
                async with asyncio.timeout(45 if op in "QVXZ" else 5):
                    while True:
                        msg = await self.queue.get()
                        self.traffic += len(msg)
                        if msg[:4] == header:
                            return msg[4:]
            except TimeoutError:
                print(self.name, "timeout", op, epoch, offset, flush=True)
        raise RuntimeError(f"{self.name}: missing ACK for {op} {epoch} at {offset}")

    async def read_vector(self, op, epoch, crc):
        raw = bytearray()
        for pos in range(0, WEIGHTS.size, self.chunk):
            part = await self.request(op, epoch, pos, bytes([self.chunk]))
            raw.extend(part)
        if len(raw) != WEIGHTS.size or zlib.crc32(raw) != crc:
            raise ValueError(f"{self.name}: checksum mismatch on {op}")
        values = WEIGHTS.unpack(raw)
        if not all(map(math.isfinite, values)):
            raise ValueError("Nonfinite model values")
        return values

    async def sync(self, epoch, raw):
        for pos in range(0, len(raw), self.chunk):
            await self.request("W", epoch, pos, raw[pos : pos + self.chunk])
        crc = struct.pack("<I", zlib.crc32(raw))
        ack = await self.request("C", epoch, data=crc)
        if ack != crc:
            raise ValueError(f"{self.name}: global model commit failed")


BASE = ROOT / "output" / "hardware"
import argparse


async def checked_score(b, op, r):
    expected = {
        "V": [(355, 360, 3675), (366, 417, 3524)],
        "X": [(331, 338, 2680), (351, 411, 3848)],
        "Z": [(276, 366, 2807)] * 2,
    }[op][NAMES.index(b.name)]
    for attempt in range(4):
        raw = await b.request(op, r, attempt)
        if (
            len(raw) == 18
            and tuple(np.array(struct.unpack("<9H", raw)).reshape(3, 3).sum(1))
            == expected
        ):
            return raw
        log("invalid matrix, repeating", b.name, op, r, raw.hex())
    raise ValueError("Invalid confusion matrix")


def log(*a):
    print(*a, flush=True)
    with (out / "run.log").open("a") as f:
        print(*a, file=f)


def save(name, raw):
    w = np.frombuffer(raw, "<f")
    assert w.size == 2707 and np.isfinite(w).all()
    np.savez(
        out / (name + ".npz"),
        w[:72].reshape(9, 8),
        w[72:80],
        w[80:2640].reshape(160, 16),
        w[2640:2656],
        w[2656:2704].reshape(16, 3),
        w[2704:],
    )


async def connect(i):
    c = await stack.enter_async_context(
        BleakClient(devices[NAMES[i]], timeout=25, winrt={"use_cached_services": False})
    )
    b = Board(NAMES[i], c)
    await c.start_notify(RX, lambda _, data: b.queue.put_nowait(bytes(data)))
    log("connected", b.name, b.chunk)
    return b


async def pair(fn):
    for attempt in range(4):
        for i, b in enumerate(boards):
            if not b.client.is_connected:
                boards[i] = await connect(i)
        replies = await asyncio.gather(*(fn(b) for b in boards), return_exceptions=True)
        errors = [x for x in replies if isinstance(x, Exception)]
        if not errors:
            return replies
        log("retry", repr(errors[0]))
        if attempt == 3:
            raise errors[0]
        await asyncio.sleep(2)


async def train(b, r, local):
    done, version, crc, us = struct.unpack("<4I", await b.request("Q", r))
    if done == r - 1 and version == r - 1:
        await b.request("T", r)
        await asyncio.sleep(0.2)
        done, version, crc, us = struct.unpack("<4I", await b.request("Q", r))
    assert done == r and version in (r - 1, r)
    raw = None
    if not local or r in (1, 16):
        raw = WEIGHTS.pack(*await b.read_vector("G", r, crc))
    if local:
        assert struct.unpack("<I", await b.request("L", r))[0] == crc
    return raw, us, crc


def metric(raw, n):
    cm = np.array(struct.unpack("<9H", raw)).reshape(3, 3)
    assert cm.sum() == n, (cm, n)
    f = 2 * cm.diagonal() / (cm.sum(0) + cm.sum(1))
    return dict(macro=float(f.mean()), accuracy=float(cm.trace() / n), cm=cm.tolist())


async def main():
    global boards, devices, stack
    log("results", out.name)
    devices = {}
    for _ in range(6):
        for d, adv in (
            await BleakScanner.discover(timeout=4, return_adv=True)
        ).values():
            if adv.local_name in NAMES:
                devices[adv.local_name] = d
        log("found", list(devices))
        if len(devices) == 2:
            break
    models = {}
    seed = (BASE / "seed.bin").read_bytes()
    async with AsyncExitStack() as stack:
        boards = [await connect(i) for i in range(2)]
        if args.local_from:

            def packed(path):
                with np.load(path) as z:
                    return b"".join(z[key].tobytes() for key in z.files)

            models["FedAvg"] = packed(args.local_from / "FedAvg.npz")
            first = [packed(args.local_from / f"Client{i}_1.npz") for i in [1, 2]]
            for file in args.local_from.glob("*.npz"):
                import shutil

                shutil.copyfile(file, out / file.name)
            lines = (args.local_from / "validation.jsonl").read_text().splitlines()[:16]
            assert len(lines) == 16 and json.loads(lines[-1])["mode"] == "FedAvg"
            (out / "validation.jsonl").write_text("\n".join(lines) + "\n")
            log(
                "Restored completed FedAvg from",
                args.local_from.name,
                "restarting local controls",
            )
        for mode in ["Local"] if args.local_from else ["FedAvg", "Local"]:
            info = await pair(lambda b: b.request("I", 0))
            for i, raw in enumerate(info):
                assert struct.unpack("<IIBB", raw) == (
                    zlib.crc32(seed),
                    2048,
                    i + 1,
                    40,
                )
            log(mode, "initial model CRC verified", zlib.crc32(seed))
            for r in range(1, 17):
                start = time.monotonic()
                updates = await pair(lambda b: train(b, r, mode == "Local"))
                raw = [x[0] for x in updates]
                if r == 1:
                    if mode == "FedAvg":
                        first = raw
                    else:
                        assert raw == first
                if mode == "FedAvg":
                    for i, v in enumerate(raw):
                        save(f"Client{i+1}_{r}", v)
                    avg = (
                        (np.frombuffer(raw[0], "<f") + np.frombuffer(raw[1], "<f"))
                        * 0.5
                    ).tobytes()
                    save(f"Global_{r}", avg)
                    await pair(lambda b: b.sync(r, avg))
                    models[mode] = avg
                elif r == 16:
                    models.update(Local1=raw[0], Local2=raw[1])
                scores = await pair(lambda b: checked_score(b, "V", r))
                val = [metric(v, n) for v, n in zip(scores, [4390, 4307])]
                entry = dict(
                    mode=mode,
                    epoch=r,
                    us=[x[1] for x in updates],
                    crc=[x[2] for x in updates],
                    scores=val,
                    seconds=time.monotonic() - start,
                )
                with (out / "validation.jsonl").open("a") as f:
                    print(json.dumps(entry), file=f)
                log(
                    mode,
                    r,
                    "validation",
                    [round(v["macro"], 4) for v in val],
                    "train ms",
                    [round(u / 1000) for u in entry["us"]],
                    "s",
                    round(entry["seconds"], 1),
                )
            for key, raw in models.items():
                save(key, raw)
        results = []
        for name, raw in models.items():
            await pair(lambda b: b.sync(16, raw))
            test = await pair(lambda b: checked_score(b, "X", 16))
            unseen = await pair(lambda b: checked_score(b, "Z", 16))
            assert unseen[0] == unseen[1]
            scores = [
                metric(v, n) for v, n in zip(test + [unseen[0]], [3349, 4610, 3449])
            ]
            log(
                name,
                [m["macro"] for m in scores],
                np.mean([m["macro"] for m in scores]),
            )
            results.extend(
                dict(model=name, user=i + 1, **m) for i, m in enumerate(scores)
            )
            with (out / "test.csv").open("w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=results[0])
                wr.writeheader()
                wr.writerows(results)
        log("complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--local-from",
        type=Path,
        help="Reuse a completed FedAvg run and restart the independent controls",
    )
    args = parser.parse_args()
    out = BASE / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir()
    asyncio.run(main())
