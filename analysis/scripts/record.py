"""record one labelled MyoLight session from the band's usb serial.

    python scripts/record.py --port /dev/ttyACM0 --pid P03 --day 2 --session 1
    python scripts/record.py --port COM5 --pid P03 --day 2 --session 1 --only typing lift

no names, ages or anything else personal goes in the file - just the
pseudonymous id you give it (P01..P10). the key linking ids to people should
live on paper / somewhere separate, not next to the data.
files are written to ./recordings/ locally, nothing is uploaded anywhere.

everything the band sends is written verbatim. the recorder adds its own lines
in the same checksummed format:
  L,<tick>,<label>,start|stop     activity block boundaries
  K,<tick>,<cue>,<n>              the moment a cue ("clench now") was shown
<tick> is the last device tick received, so labels are in device time.
"""
import argparse
import datetime as dt
import random
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from myo.mlog import checksum_ok, make_line

try:
    import serial
except ImportError:
    serial = None

PROTOCOL = "v1"
# (block, seconds or count, instructions). order matters a bit: rest first so
# there's clean baseline before the participant gets tired
BLOCKS = [
    ("rest", 60, "sit still, arm relaxed on the table"),
    ("clench", 25, "clench your fist briefly when you see CLENCH, then relax"),
    ("hold", 10, "when you see HOLD: clench and keep it, twist your wrist slowly, relax on RELAX"),
    ("clench", 25, "same again, brief clench on each CLENCH"),
    ("typing", 120, "type normally (copy the text on the sheet)"),
    ("lift", 120, "pick up the bag by the handle, hold it a few seconds, put it down, repeat"),
    ("bright_imu", 6, "clench and HOLD, twist to put the bar on the target, keep it there"),
    ("bright_emg", 6, "clench and HOLD, squeeze harder/softer to put the bar on the target, keep it there"),
]


class Link:
    def __init__(self, port, out):
        self.s = serial.Serial(port, 115200, timeout=0.2)
        self.out = out
        self.tick = 0
        self.env = 0.0
        self.bright = 0
        self.cal = None
        self.lock = threading.Lock()
        self.bad = 0
        self.alive = True
        self.th = threading.Thread(target=self._rx, daemon=True)
        self.th.start()

    def _rx(self):
        buf = b""
        while self.alive:
            buf += self.s.read(4096)
            *lines, buf = buf.split(b"\n")
            for raw in lines:
                line = raw.decode("ascii", "replace").strip()
                if not line:
                    continue
                with self.lock:
                    self.out.write(line + "\n")
                if line.startswith("#"):
                    continue
                if not checksum_ok(line):
                    self.bad += 1
                    continue
                p = line.split("*")[0].split(",")
                if p[0] == "T" and len(p) == 14:
                    self.tick = int(p[1])
                    self.env = float(p[7])
                    self.bright = int(p[13])
                elif p[0] == "C" and p[7] == "1":
                    self.cal = (float(p[2]), float(p[4]), float(p[5]))   # rest_mu, contr, on

    def mark(self, body):
        with self.lock:
            self.out.write(make_line(f"{body[0]},{self.tick},{body[1]}") + "\n")
            self.out.flush()

    def send(self, b):
        self.s.write(b)

    def close(self):
        self.alive = False
        self.th.join(1)
        self.s.close()


def bar(v, target=None, width=50):
    n = int(v / 255 * width)
    s = ["#" if i < n else "." for i in range(width)]
    if target is not None:
        s[min(width - 1, int(target / 255 * width))] = "|"
    return "[" + "".join(s) + f"] {v:3d}"


def emg_level(link):
    # what the brightness WOULD be if it came from emg amplitude. same idea as
    # myo/brightness.py: 0 at the on threshold, 255 at the calibrated clench
    if not link.cal:
        return 0
    mu, contr, on = link.cal
    a = (link.env - mu) / max(contr - mu, 1e-6)
    return int(np.clip((a - on) / (1 - on), 0, 1) * 255)


def countdown(msg, secs):
    for k in range(secs, 0, -1):
        print(f"\r{msg} {k} ", end="", flush=True)
        time.sleep(1)
    print("\r" + " " * 60 + "\r", end="")


def run_block(link, name, n, rng):
    if name in ("rest", "typing", "lift"):
        link.mark(("L", f"{name},start"))
        t_end = time.time() + n
        while time.time() < t_end:
            print(f"\r{name.upper()}  {t_end - time.time():5.0f}s left ", end="", flush=True)
            time.sleep(0.2)
        link.mark(("L", f"{name},stop"))
        print()
        return
    link.mark(("L", f"{name},start"))
    for i in range(1, n + 1):
        time.sleep(1.5 + 2.0 * rng.random())   # random gap so they can't anticipate the cue
        if name == "clench":
            link.mark(("K", f"clench,{i}"))
            print(f"\a\r  >>> CLENCH <<<  ({i}/{n})   ", end="", flush=True)
            time.sleep(0.8)
            print("\r" + " " * 40, end="")
        elif name == "hold":
            link.mark(("K", f"hold,{i}"))
            print(f"\a\r  >>> HOLD + TWIST <<<  ({i}/{n}) ", end="", flush=True)
            time.sleep(3.0)
            link.mark(("K", f"relax,{i}"))
            print("\r  relax" + " " * 30, end="", flush=True)
        else:  # bright_imu / bright_emg tracking tasks
            target = int(rng.choice([40, 90, 140, 190, 240]))
            link.mark(("K", f"target{target},{i}"))
            t_end = time.time() + 6.0
            while time.time() < t_end:
                v = link.bright if name == "bright_imu" else emg_level(link)
                print("\r" + bar(v, target), end="", flush=True)
                time.sleep(0.05)
            link.mark(("K", f"relax,{i}"))
            print("\r  relax" + " " * 60, end="", flush=True)
            time.sleep(1.5)
    print()
    link.mark(("L", f"{name},stop"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--pid", required=True, help="pseudonymous id like P03, NOT a name")
    ap.add_argument("--day", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--session", type=int, default=1)
    ap.add_argument("--only", nargs="*", help="run just these blocks")
    ap.add_argument("--out", default="recordings")
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    if serial is None:
        sys.exit("needs pyserial (pip install pyserial)")
    if not (a.pid[0].upper() == "P" and a.pid[1:].isdigit()):
        sys.exit("pid should look like P01 - don't use names")

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{a.pid}_d{a.day}_s{a.session}_{stamp}.log"
    seed = a.seed if a.seed is not None else int(time.time())
    rng = random.Random(seed)

    with open(path, "w", newline="\n") as f:
        f.write(f"# recorder protocol={PROTOCOL} pid={a.pid} day={a.day} session={a.session} "
                f"started={stamp} seed={seed}\n")
        link = Link(a.port, f)
        try:
            time.sleep(1)
            print("recalibrating the band - follow the prompts:")
            link.send(b"c")
            print("  REST: arm relaxed (3s)")
            time.sleep(3.2)
            print("  CLENCH: three firm clenches (4s)")
            time.sleep(4.2)
            print("  TWIST: clench and turn the way you want BRIGHTER to be (4s)")
            time.sleep(4.5)
            if not link.cal:
                print("!! band didn't report a good calibration, check the log / electrode and rerun")
            blocks = [b for b in BLOCKS if not a.only or b[0] in a.only]
            for name, n, instr in blocks:
                print(f"\n== {name}: {instr}")
                input("   press enter when ready ")
                countdown("starting in", 3)
                run_block(link, name, n, rng)
        except KeyboardInterrupt:
            print("\nstopped early - file kept, the block that was running has no stop mark")
        finally:
            link.close()
    print(f"saved {path}  ({link.bad} bad lines seen live)")
    print(f"check it with: python scripts/validate_logs.py {path}")


if __name__ == "__main__":
    import numpy as np   # only needed for emg_level, kept out of the import time for --help
    main()
