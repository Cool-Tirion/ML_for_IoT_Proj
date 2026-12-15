"""Keyboard labels sent back to the IMU so every row has one board timestamp."""

from pathlib import Path
from datetime import datetime
import csv, math, time
import tkinter as tk
from tkinter import ttk, simpledialog
import serial
from serial.tools.list_ports import comports

DATA = Path(__file__).resolve().parents[1] / "recordings"
LABELS = {"A": "LEFT", "D": "RIGHT", "N": "NONE", "P": "PAUSED"}
AXES = "ax_g ay_g az_g gx_dps gy_dps gz_dps".split()


def decode(line):
    if line == b"ERR,IMU":
        raise RuntimeError("IMU error. Check the board and sensor.")
    f = line.decode("ascii", "ignore").split(",")
    if len(f) != 10 or f[0] != "IMU" or f[3] not in LABELS:
        return
    try:
        ms, seg = int(f[1]), int(f[2])
        if ms >= 0 and seg >= 0 and all(math.isfinite(float(x)) for x in f[4:]):
            return ms, seg, f[3], f[4:]
    except ValueError:
        pass


class Capture:
    def __init__(self, path):
        path.mkdir(parents=True, exist_ok=True)
        self.path = path / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".csv")
        self.file = self.path.open("x", newline="")
        self.csv = csv.writer(self.file)
        self.csv.writerow(["segment", "t_ms", *AXES, "label"])
        self.prev = None
        self.n = self.segment = self.left = self.right = 0

    def append(self, ms, seg, key, axes):
        if key == "P":
            self.prev = None
            return
        if not self.prev or seg != self.prev[1] or not 0 < ms - self.prev[0] <= 35:
            self.segment += 1
            self.prev = None
        if not self.prev or self.prev[2] != key:
            self.left += int(key == "A")
            self.right += int(key == "D")
        self.csv.writerow([self.segment, ms, *axes, LABELS[key]])
        self.prev = (ms, seg, key)
        self.n += 1
        if self.n % 25 == 0:
            self.file.flush()


def participants():
    names = {"1", "2", "3"}
    if DATA.exists():
        names.update(
            d.name
            for d in DATA.iterdir()
            if d.is_dir()
            and any((d / k).is_dir() for k in ("Train", "Validation", "Test"))
        )
    return sorted(names, key=str.casefold)


def create_user(raw):
    name = raw.strip()
    if (
        not (
            name.isascii()
            and 1 <= len(name) <= 20
            and name[0].isalnum()
            and all(c.isalnum() or c in "_-" for c in name)
        )
        or Path(name).is_reserved()
    ):
        raise ValueError(
            "Use 1-20 letters, digits, hyphens or underscores. Start with a letter or digit and avoid reserved names."
        )
    if name.casefold() in {x.casefold() for x in participants()}:
        raise ValueError(
            "This participant already exists. Select the ID from the list."
        )
    folder = DATA / name
    folder.mkdir(parents=True, exist_ok=False)
    for k in ("Train", "Validation", "Test"):
        (folder / k).mkdir()
    return name


class Recorder:
    def __init__(self, root):
        self.root = root
        root.title("IMU Gesture Recorder")
        root.configure(bg="#eff4fa", padx=24, pady=20)
        root.resizable(False, False)

        def label(text, size, color="#203555"):
            obj = tk.Label(
                root, text=text, font=("Segoe UI", size), bg="#eff4fa", fg=color
            )
            obj.pack(fill="x", pady=6)
            return obj

        label("Gesture recorder     /     50 Hz", 18)
        row = ttk.Frame(root)
        row.pack(pady=8)
        self.fields = []
        for vals in ([], participants(), ["Train", "Validation", "Test"]):
            box = ttk.Combobox(row, values=vals, width=12, state="readonly")
            box.pack(side="left", padx=4)
            if vals:
                box.current(0)
            self.fields.append(box)
        self.port, self.user, self.split = self.fields
        self.add = ttk.Button(row, text="Add participant", command=self.add_user)
        self.add.pack(side="left", padx=4)
        self.refresh = ttk.Button(row, text="Refresh ports", command=self.scan)
        self.refresh.pack(side="left")
        self.scan()
        self.banner = label("Disconnected", 25)
        self.stats = label("Left 0     Right 0     Recorded 0.0 s", 12)
        label(
            "Hold A for LEFT     Hold D for RIGHT     Release for NONE\nSpace to start, pause or resume     Esc to save and stop",
            11,
        )
        self.btn = ttk.Button(root, text="Connect", command=self.toggle)
        self.btn.pack(ipadx=35, ipady=6, pady=10)
        self.note = label("Choose a port, participant and split, then connect.", 10)
        self.note.config(wraplength=490)
        self.link = self.cap = None
        self.active = self.ready = False
        self.held = set()
        root.bind("<KeyPress>", self.press)
        root.bind("<KeyRelease>", lambda e: self.release(e.keysym.lower()))
        root.bind("<FocusOut>", lambda e: root.after_idle(self.focus_check))
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(10, self.poll)

    def add_user(self):
        if self.link:
            return
        raw = simpledialog.askstring(
            "Add participant", "Participant ID (e.g. P04)", parent=self.root
        )
        if raw is None:
            return
        try:
            name = create_user(raw)
        except (ValueError, OSError) as exc:
            self.note.config(text=str(exc))
            return
        self.user.config(values=participants())
        self.user.set(name)
        self.split.set("Train")
        self.note.config(text=f"Selected {name}. Check the port and split.")
        self.root.focus_set()

    def scan(self):
        names = [p.device for p in comports()]
        self.port.config(values=names)
        self.port.set(names[0] if len(names) == 1 else "")

    def toggle(self):
        if self.link:
            self.stop()
            return
        if not self.port.get():
            self.note.config(text="Select a serial port.")
            return
        try:
            self.link = serial.Serial(
                self.port.get(), 115200, timeout=0, write_timeout=0.2
            )
            self.link.reset_input_buffer()
            self.buf = b""
            self.last = time.monotonic()
            self.btn.config(text="Save and stop")
            self.banner.config(text="Waiting for board", fg="#203555")
            self.note.config(text="Waiting for the recording firmware...")
            self.stats.config(text="Left 0     Right 0     Recorded 0.0 s")
            for c in self.fields + [self.refresh, self.add]:
                c.config(state="disabled")
            self.root.focus_set()
        except OSError as exc:
            self.stop(str(exc))

    def send(self, key):
        try:
            self.link.write(key.encode())
        except OSError as exc:
            self.stop(str(exc))

    def focus_check(self):
        if self.active and not self.root.focus_displayof():
            self.pause()
        if not self.root.focus_displayof():
            self.held.clear()

    def pause(self):
        self.active = False
        self.held.clear()
        self.send("P")

    def press(self, e):
        k = e.keysym.lower()
        if not self.link or k in self.held:
            return
        if k == "escape":
            self.stop()
            return "break"
        if not self.ready:
            return
        if k == "space":
            if self.active:
                self.pause()
            else:
                self.active = True
                self.send("N")
            self.held.add(k)
            return "break"
        if self.active and k in ("a", "d"):
            if self.held & {"a", "d"}:
                self.pause()
                return
            self.held.add(k)
            self.send(k.upper())

    def release(self, k):
        if self.active and k in self.held and k in ("a", "d"):
            self.send("N")
        self.held.discard(k)

    def consume(self, row):
        ms, seg, key, axes = row
        self.last = time.monotonic()
        if not self.ready:
            if key != "P":
                self.send("P")
                return
            self.ready = True
        if key != "P" and not self.cap:
            self.cap = Capture(DATA / self.user.get() / self.split.get())
        if self.cap:
            c = self.cap
            c.append(*row)
            self.stats.config(
                text=f"Left {c.left}     Right {c.right}     Recorded {c.n/50:.1f} s"
            )
        self.banner.config(
            text={"P": "Paused", "A": "←  LEFT", "D": "RIGHT  →", "N": "NONE"}[key],
            fg={"A": "#1861be", "D": "#8139ba", "N": "#087d69", "P": "#536681"}[key],
        )
        self.note.config(
            text=(
                "Press Space to start or resume. Switching windows pauses recording."
                if key == "P"
                else "Recording. Hold the key throughout the gesture and release after returning."
            )
        )

    def poll(self):
        if self.link:
            try:
                self.buf += self.link.read(self.link.in_waiting)
                while b"\n" in self.buf:
                    line, self.buf = self.buf.split(b"\n", 1)
                    row = decode(line.strip())
                    if row:
                        self.consume(row)
                    if not self.link:
                        break
                if len(self.buf) > 4096 or time.monotonic() - self.last > 4:
                    self.stop("No IMU data. Check the port and recording sketch.")
            except (OSError, RuntimeError) as exc:
                self.stop(str(exc))
        self.root.after(10, self.poll)

    def stop(self, msg=""):
        if self.link:
            try:
                if self.ready:
                    self.link.write(b"P")
            except OSError:
                pass
            self.link.close()
        if self.cap:
            self.cap.file.close()
            msg += f"  Saved recordings/{self.cap.path.relative_to(DATA).as_posix()}"
        self.link = self.cap = None
        self.held.clear()
        self.active = self.ready = False
        self.banner.config(text="Disconnected", fg="#203555")
        self.btn.config(text="Connect")
        self.note.config(text=msg or "No samples recorded.")
        for c in self.fields:
            c.config(state="readonly")
        self.refresh.config(state="normal")
        self.add.config(state="normal")

    def close(self):
        self.stop()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    Recorder(root)
    root.mainloop()
