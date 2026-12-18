"""SYNTHETIC MyoLight logs, for testing the analysis code before real recordings
exist. every file gets `synthetic=1` in its header and the analysis refuses to
mix them with real data. nothing made by this script is a result.

    python scripts/make_synthetic_logs.py --out /tmp/synth --people 4 --days 3

the fake participant does the same blocks as record.py (shortened). emg is
gaussian noise whose level follows the activity; typing gets small bursts,
lifting gets slow strong ramps. gyro is bias + noise + twist during holds.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from myo.mlog import make_line
from myo import sig


def person(rng):
    return dict(rest=rng.uniform(4, 9), gain=rng.uniform(60, 160), offset=rng.uniform(1950, 2150),
                bias=rng.normal(0, 1.5, 3), axis=_unit(rng.normal(0, 1, 3)))


def _unit(v):
    return v / np.linalg.norm(v)


def session(p, rng, short=True):
    """returns amplitude (1kHz), twist rate (200Hz), label marks, cue marks"""
    amp, rate, marks, cues = [], [], [], []

    def add(ms, a, w=0.0):
        amp.extend([a] * ms)
        rate.extend([w] * (ms // 5))

    def tick():
        return len(amp) // 5

    phases = []
    add(1000, 0)                                  # settle
    phases.append((tick(), "REST"))
    add(3000, 0)                                  # cal rest
    phases.append((tick(), "CLENCH"))
    for _ in range(3):
        add(900, p["gain"]); add(435, 0)          # cal clench, 3 x 1335ms ~ 4s like the band
    phases.append((tick(), "TWIST"))
    add(4000, p["gain"] * 0.8, 40)                # cal twist (one direction)
    phases.append((tick(), "RUN"))

    sc = 0.4 if short else 1.0
    blocks = [("rest", int(60 * sc)), ("clench", 25), ("hold", 10), ("clench", 25),
              ("typing", int(120 * sc)), ("lift", int(120 * sc)), ("bright_imu", 6), ("bright_emg", 6)]
    for name, n in blocks:
        marks.append((tick(), name, "start"))
        if name in ("rest",):
            add(n * 1000, 0)
        elif name == "typing":
            t_end = len(amp) + n * 1000
            while len(amp) < t_end:
                add(int(rng.uniform(80, 400)), 0)
                add(int(rng.uniform(30, 90)), p["gain"] * rng.uniform(0.05, 0.25))
        elif name == "lift":
            t_end = len(amp) + n * 1000
            while len(amp) < t_end:
                add(int(rng.uniform(1500, 3000)), 0)
                ramp = int(rng.uniform(500, 1200))
                top = p["gain"] * rng.uniform(0.6, 1.1)
                for i in range(0, ramp, 5):
                    add(5, top * i / ramp)
                add(int(rng.uniform(1500, 4000)), top)
                for i in range(0, 400, 5):
                    add(5, top * (1 - i / 400))
        else:
            for i in range(1, n + 1):
                add(int(rng.uniform(1500, 3500)), 0)
                target = int(rng.choice([40, 90, 140, 190, 240]))
                kind = {"clench": "clench", "hold": "hold"}.get(name, f"target{target}")
                cues.append((tick(), kind, i))
                add(int(rng.normal(300, 60)), 0)          # reaction time
                if name == "clench":
                    add(int(np.clip(rng.normal(260, 60), 120, 450)), p["gain"] * rng.uniform(0.7, 1.2))
                elif name == "bright_emg":
                    # squeeze to a level that maps to the target, with a slow wobble
                    lvl = 0.35 + 0.65 * target / 255
                    for j in range(0, 6000, 5):
                        add(5, p["gain"] * lvl * (1 + 0.08 * np.sin(j / 300) + 0.05 * rng.standard_normal()))
                else:
                    w = rng.choice([-1, 1]) * rng.uniform(25, 60)
                    add(3000, p["gain"] * rng.uniform(0.6, 1.0), w)
                cues.append((tick(), "relax", i))
        marks.append((tick(), name, "stop"))
    add(1000, 0)
    return np.array(amp), np.array(rate), marks, cues, phases


def write(path, p, rng, pid, day, sess):
    amp, rate, marks, cues, phases = session(p, rng)
    # day to day drift: electrode gain changes a bit
    g = rng.uniform(0.8, 1.25)
    n = len(amp) // 5 * 5
    raw = p["offset"] + (p["rest"] + amp[:n] * g) * rng.standard_normal(n)
    raw = np.clip(np.round(raw), 0, 4095).astype(int)
    env = sig.envelope(sig.highpass(raw, x0=2048))
    nt = n // 5
    rate = np.resize(rate, nt)
    gyro = p["bias"][None, :] + rate[:, None] * p["axis"][None, :] + rng.normal(0, 0.4, (nt, 3))
    with open(path, "w") as f:
        f.write(f"# recorder protocol=v1 pid={pid} day={day} session={sess} synthetic=1\n")
        f.write("# myolight fw=1 fs=1000 tick_hz=200 adc_bits=12 imu=ok\n")
        mk = {m[0]: [] for m in marks}
        for m in marks:
            mk.setdefault(m[0], []).append(make_line(f"L,{m[0]},{m[1]},{m[2]}"))
        for c in cues:
            mk.setdefault(c[0], []).append(make_line(f"K,{c[0]},{c[1]},{c[2]}"))
        for t, ph in phases:
            mk.setdefault(t, []).append(make_line(f"P,{t},{ph}"))
        for t in range(nt):
            s = raw[5 * t:5 * t + 5]
            body = (f"T,{t},{s[0]},{s[1]},{s[2]},{s[3]},{s[4]},{env[5 * t + 4]:.2f},"
                    f"{gyro[t, 0]:.2f},{gyro[t, 1]:.2f},{gyro[t, 2]:.2f},0,0.0,0")
            f.write(make_line(body) + "\n")
            for extra in mk.get(t, []):
                f.write(extra + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--people", type=int, default=4)
    ap.add_argument("--days", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    for k in range(1, a.people + 1):
        p = person(rng)
        for d in range(1, a.days + 1):
            write(out / f"P{k:02d}_d{d}_s1_synthetic.log", p, rng, f"P{k:02d}", d, 1)
    print("wrote", len(list(out.glob("*.log"))), "synthetic logs to", out)


if __name__ == "__main__":
    main()
