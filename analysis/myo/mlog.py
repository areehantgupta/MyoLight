"""MyoLight serial log parser.

one file = one recording. things that go wrong in real logs and are handled:
 - lines cut short / corrupted (usb buffer) -> bad checksum, dropped, counted
 - lines from before the header / partial first line -> dropped
 - device reset mid-file (tick goes back to 0) -> new block
 - missing ticks (dropped lines) -> gap, new block. windows never cross a block
every dropped line ends up in rec.problems with its line number
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

T_FIELDS = 14     # T,tick,s0..s4,env,gx,gy,gz,state,angle,bright
STATE_NAMES = {0: "REST", 1: "ONSET", 2: "ACTIVE", 3: "HOLD", 4: "REFRACT", 5: "IGNORE",
               10: "CAL_REST", 11: "CAL_CLENCH", 12: "CAL_TWIST"}


@dataclass
class Rec:
    path: str
    meta: dict = field(default_factory=dict)
    tick: np.ndarray = None      # (n,) device tick of each 200Hz row
    raw: np.ndarray = None       # (n, 5) adc samples, 1kHz
    env: np.ndarray = None
    gyro: np.ndarray = None      # (n, 3) dps
    state: np.ndarray = None
    angle: np.ndarray = None
    bright: np.ndarray = None
    block: np.ndarray = None     # contiguous-tick block id
    events: list = field(default_factory=list)   # (tick, name, arg)
    cals: list = field(default_factory=list)     # dicts
    phases: list = field(default_factory=list)   # (tick, phase)
    labels: list = field(default_factory=list)   # (tick, label, start/stop)
    cues: list = field(default_factory=list)     # (tick, kind, n)
    decoder: list = field(default_factory=list)  # (tick, class)
    problems: list = field(default_factory=list) # (line_no, reason)
    n_lines: int = 0

    @property
    def emg(self):
        return self.raw.reshape(-1)          # 1kHz

    def sample_tick(self):
        return np.repeat(self.tick, 5)

    def label_intervals(self):
        """[(label, start_tick, stop_tick)] from L start/stop pairs"""
        out, open_ = [], {}
        for t, lab, what in self.labels:
            if what == "start":
                open_[lab] = t
            elif what == "stop" and lab in open_:
                out.append((lab, open_.pop(lab), t))
        for lab, t in open_.items():      # recording ended mid-block
            out.append((lab, t, int(self.tick[-1]) if len(self.tick) else t))
        return sorted(out, key=lambda x: x[1])


def checksum_ok(line):
    if "*" not in line:
        return False
    body, cs = line.rsplit("*", 1)
    c = 0
    for ch in body:
        c ^= ord(ch)
    try:
        return int(cs[:2], 16) == c
    except ValueError:
        return False


def make_line(body):
    # used by the recorder for its own L / K lines, same checksum as the firmware
    c = 0
    for ch in body:
        c ^= ord(ch)
    return f"{body}*{c:02X}"


def parse(path):
    rec = Rec(path=str(path))
    rows = []
    with open(path, "r", errors="replace") as f:
        for no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            rec.n_lines += 1
            if line.startswith("#"):
                for tok in line[1:].split():
                    if "=" in tok:
                        k, v = tok.split("=", 1)
                        rec.meta[k] = v
                continue
            if not checksum_ok(line):
                rec.problems.append((no, "checksum"))
                continue
            p = line.rsplit("*", 1)[0].split(",")
            kind = p[0]
            try:
                if kind == "T":
                    if len(p) != T_FIELDS:
                        rec.problems.append((no, f"T with {len(p)} fields"))
                        continue
                    rows.append([float(x) for x in p[1:]])
                elif kind == "E":
                    rec.events.append((int(p[1]), p[2], int(p[3])))
                elif kind == "C":
                    rec.cals.append(dict(tick=int(p[1]), rest_mu=float(p[2]), rest_sd=float(p[3]),
                                         contr=float(p[4]), on=float(p[5]), off=float(p[6]),
                                         ok=p[7] == "1", why=",".join(p[8:])))
                elif kind == "P":
                    rec.phases.append((int(p[1]), p[2]))
                elif kind == "L":
                    rec.labels.append((int(p[1]), p[2], p[3]))
                elif kind == "K":
                    rec.cues.append((int(p[1]), p[2], int(p[3])))
                elif kind == "D":
                    rec.decoder.append((int(p[1]), int(p[2])))
                else:
                    rec.problems.append((no, f"unknown record {kind!r}"))
            except (ValueError, IndexError) as e:
                rec.problems.append((no, f"{kind}: {e}"))

    a = np.array(rows, float) if rows else np.zeros((0, T_FIELDS - 1))
    rec.tick = a[:, 0].astype(np.int64)
    rec.raw = a[:, 1:6].astype(np.int16)
    rec.env = a[:, 6]
    rec.gyro = a[:, 7:10]
    rec.state = a[:, 10].astype(np.int16)
    rec.angle = a[:, 11]
    rec.bright = a[:, 12].astype(np.int16)
    # new block wherever the tick doesn't go up by exactly 1
    brk = np.ones(len(rec.tick), bool)
    brk[1:] = np.diff(rec.tick) != 1
    rec.block = np.cumsum(brk) - 1
    n_gap = int(brk[1:].sum())
    if n_gap:
        rec.problems.append((0, f"{n_gap} tick gaps/resets, split into {n_gap + 1} blocks"))
    return rec


def summary(rec):
    dur = len(rec.tick) / 200
    s = (f"{Path(rec.path).name}: {dur:.1f}s, {len(rec.events)} events, {len(rec.cals)} cal, "
         f"{len(rec.labels)} label marks, {len(rec.cues)} cues, {len(rec.problems)} problems")
    ids = {k: rec.meta.get(k) for k in ("pid", "day", "session")}
    if any(ids.values()):
        s += f"  [{ids['pid']} d{ids['day']} s{ids['session']}]"
    return s
