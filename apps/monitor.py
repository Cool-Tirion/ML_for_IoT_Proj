"""Live USB viewer for on-board gesture predictions."""

from collections import deque
import time
import tkinter as tk
from tkinter import ttk

import numpy as np
import serial
from serial.tools.list_ports import comports


LABELS = ("LEFT", "RIGHT", "NONE")
CAPTIONS = ("Left click", "Right click", "No gesture")
COLORS = ("#1563c3", "#9043bb", "#007968")
INK, MUTED, BG = "#172b43", "#526983", "#eff4fa"


class Stream:
    """Parse complete prediction lines from arbitrary USB chunks."""

    mode = "CNN  |  0.8 s  |  100 ms"

    def __init__(self):
        self.buffer = b""

    def feed(self, chunk):
        lines = (self.buffer + chunk).split(b"\n")
        self.buffer = lines.pop()
        if len(self.buffer) > 512:
            self.buffer = b""
        for line in lines:
            try:
                f = line.strip().decode("ascii").split(",")
                if f[:2] == ["ERR", "IMU"]:
                    raise RuntimeError("IMU error. Check the sensor and firmware.")
                if len(f) != 7 or f[0] != "PRED" or f[2] not in LABELS:
                    continue
                p = np.array(f[3:6], dtype=float)
                if not (
                    np.all(p >= 0)
                    and abs(p.sum() - 1) < 1e-5
                    and p[LABELS.index(f[2])] == max(p)
                ):
                    continue
                yield int(f[1]), p, LABELS.index(f[2])
            except (ValueError, OverflowError):
                continue


class Monitor:
    def __init__(self, root):
        self.root = root

        self.port = None
        self.history = deque(maxlen=60)
        root.title("Gesture Monitor")
        root.configure(bg=BG, padx=24, pady=18)
        root.resizable(False, False)

        def label(parent, text, size, fg=INK, bg=BG, bold=False):
            return tk.Label(
                parent,
                text=text,
                font=("Segoe UI", size, "bold" if bold else "normal"),
                bg=bg,
                fg=fg,
                anchor="w",
            )

        label(root, "Live gesture recognition", 17, bold=True).pack(fill="x")
        label(
            root,
            "USB serial    /    50 Hz    /    Preview only, mouse clicks disabled",
            10,
            MUTED,
        ).pack(fill="x", pady=(3, 14))
        row = tk.Frame(root, bg=BG)
        row.pack(fill="x")
        self.ports = ttk.Combobox(
            row, width=17, state="readonly", font=("Segoe UI", 11)
        )
        self.ports.pack(side="left")
        self.refresh = ttk.Button(row, text="Refresh ports", command=self.scan)
        self.refresh.pack(side="left", padx=10)
        self.button = tk.Button(
            row,
            text="Connect",
            command=self.toggle,
            bg="#154e87",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            width=14,
            relief="flat",
        )
        self.button.pack(side="right")
        self.status = label(root, "Select the Arduino serial port.", 10, MUTED)
        self.status.pack(fill="x", pady=10)
        panel = tk.Frame(root, bg="white", padx=18, pady=12)
        panel.pack(fill="x")
        self.hero = label(panel, "Disconnected", 24, INK, "white", True)
        self.hero.pack(pady=(0, 12))
        self.bars = []
        for i, name in enumerate(CAPTIONS):
            line = tk.Frame(panel, bg="white")
            line.pack(fill="x", pady=6)
            label(line, name, 10, COLORS[i], "white", True).pack(side="left")
            value = label(line, "—", 11, INK, "white")
            value.config(width=7, anchor="e")
            value.pack(side="right")
            bar = tk.Canvas(
                line, width=265, height=11, bg="#e7eef5", highlightthickness=0
            )
            bar.pack(side="right", padx=10)
            self.bars.append((bar, value))
        label(root, "Last 60 predictions", 10, MUTED).pack(fill="x", pady=(16, 4))
        self.graph = tk.Canvas(
            root, width=480, height=32, highlightthickness=0, bg="#e0e9f2"
        )
        self.graph.pack()
        self.scan()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(20, self.poll)

    def scan(self):
        devices = sorted(comports(), key=lambda d: (d.vid is None, d.device))
        self.ports.config(values=[d.device for d in devices])
        self.ports.set(devices[0].device if devices else "")

    def clear(self, msg):
        self.hero.config(text=msg, fg=MUTED)
        self.graph.delete("all")
        self.history.clear()
        for bar, value in self.bars:
            bar.delete("all")
            value.config(text="—")

    def stop(self, msg):
        if self.port:
            self.port.close()
        self.port = None
        self.button.config(text="Connect")
        self.ports.config(state="readonly")
        self.refresh.config(state="normal")
        self.clear("Disconnected")
        self.status.config(text=msg)

    def toggle(self):
        if self.port:
            return self.stop("Disconnected")
        if not self.ports.get():
            self.status.config(text="Connect the USB cable and refresh ports.")
            return
        try:
            self.port = serial.Serial(self.ports.get(), 115200, timeout=0)
            self.port.reset_input_buffer()
        except OSError:
            return self.stop("Port unavailable. Close the recorder or serial monitor.")
        self.stream = Stream()
        self.last = time.monotonic()
        self.button.config(text="Disconnect")
        self.refresh.config(state="disabled")
        self.ports.config(state="disabled")
        self.clear("Waiting for data")
        self.status.config(text="Waiting for a full inference window...")

    def show(self, ms, p, k):
        self.last = time.monotonic()
        self.hero.config(text=CAPTIONS[k], fg=COLORS[k])
        self.status.config(
            text=f"{self.ports.get()}    ·    {self.stream.mode}    ·    Board time {ms/1000:.1f} s"
        )
        for i, (bar, value) in enumerate(self.bars):
            bar.delete("all")
            bar.create_rectangle(0, 0, 265 * p[i], 11, fill=COLORS[i], outline="")
            value.config(text=f"{p[i]:.1%}")
        self.history.append(k)
        self.graph.delete("all")
        for j, index in enumerate(reversed(self.history)):
            x = 472 - j * 8
            self.graph.create_rectangle(x, 0, x + 7, 32, fill=COLORS[index], outline="")

    def poll(self):
        if self.port:
            try:
                for ms, p, k in self.stream.feed(self.port.read(self.port.in_waiting)):
                    self.show(ms, p, k)
                if time.monotonic() - self.last > 3:
                    self.clear("Data timeout")
                    self.status.config(
                        text="Check the port and upload the gesture sketch."
                    )
                    self.last = time.monotonic()
            except (OSError, RuntimeError) as exc:
                self.stop(
                    str(exc)
                    if isinstance(exc, RuntimeError)
                    else "Port disconnected. Refresh and reconnect."
                )
        self.root.after(20, self.poll)

    def close(self):
        self.stop("")
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    Monitor(root)
    root.mainloop()
