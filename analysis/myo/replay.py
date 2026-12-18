# runs a recording through firmware/host_tests/replay (the real firmware C++),
# so the "state machine" in every comparison is exactly the code on the band
import subprocess
from pathlib import Path

import numpy as np

from . import sig

FW = Path(__file__).resolve().parents[2] / "firmware" / "host_tests"
# keep in step with cfg.h
CAL_PCTL, MIN_SNR, ON_FRAC, OFF_FRAC, ON_MIN_SD, OFF_MIN_SD = 0.95, 5.0, 0.30, 0.15, 4.0, 2.0


def binary():
    b = FW / "replay"
    if not b.exists():
        subprocess.run(["make", "-s", "-C", str(FW), "replay"], check=True)
    return b


def offline_env(rec):
    # same as the replay binary: HP pre-loaded at 2048, then rectify + LP
    return sig.envelope(sig.highpass(rec.emg, x0=2048))[4::5]


def calibrate(rec, env=None):
    """Calibrator::finish() in python, on the REST / CLENCH phases of the log.
    used when the log has no good C line (or to recompute one consistently)"""
    if env is None:
        env = offline_env(rec)
    ph = dict((p, t) for t, p in rec.phases)
    if not {"REST", "CLENCH"} <= set(ph):
        return None
    t2i = {int(t): i for i, t in enumerate(rec.tick)}
    i_rest, i_cl = t2i[ph["REST"]], t2i[ph["CLENCH"]]
    i_end = t2i.get(ph.get("TWIST", ph.get("RUN")), i_cl + 800)
    rest = env[i_rest:i_cl]
    cl = env[i_cl:i_end]
    mu, sd = rest.mean(), max(rest.std(), 0.5)
    contr = np.sort(cl)[int(CAL_PCTL * (len(cl) - 1))]
    rng = contr - mu
    if rng < MIN_SNR * sd:
        return None
    on = max(ON_FRAC, ON_MIN_SD * sd / rng)
    off = min(max(OFF_FRAC, OFF_MIN_SD * sd / rng), 0.8 * on)
    return dict(rest_mu=mu, rest_sd=sd, contr=contr, on=on, off=off)


def get_cal(rec, prefer_device=True):
    if prefer_device:
        good = [c for c in rec.cals if c["ok"]]
        if good:
            return good[-1]
    return calibrate(rec)


def run(rec, cal, dump=False):
    """-> events [(tick, name, out)], and if dump an array (tick, a, state, angle, out)"""
    lines = [f"cal {cal['rest_mu']} {cal['rest_sd']} {cal['contr']} {cal['on']} {cal['off']}"]
    # one contiguous block at a time would be more exact; the replay restarts its
    # filters only at the start, so gaps just look like a step. logs with gaps
    # are flagged by validate_logs.py
    for t, s, g in zip(rec.tick, rec.raw, rec.gyro):
        lines.append(f"t {t} {s[0]} {s[1]} {s[2]} {s[3]} {s[4]} {g[0]:.2f} {g[1]:.2f} {g[2]:.2f}")
    args = [str(binary())] + (["--dump"] if dump else [])
    p = subprocess.run(args, input="\n".join(lines) + "\n", capture_output=True, text=True, check=True)
    evs, d = [], []
    for ln in p.stdout.splitlines():
        q = ln.split()
        if q[0] == "ev":
            evs.append((int(q[1]), q[2], int(q[3])))
        elif q[0] == "d":
            d.append([float(x) for x in q[1:]])
    return (evs, np.array(d)) if dump else evs
