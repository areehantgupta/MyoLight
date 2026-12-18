# sanity check recordings before analysing them. prints one line per file and
# a table of what's there per participant/day. exit code 1 if anything is bad.
#   python scripts/validate_logs.py recordings/
#   python scripts/validate_logs.py recordings/ --export recordings_index.csv
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from myo import mlog, replay

NEEDED = ["rest", "clench", "hold", "typing", "lift"]


def check(path):
    r = mlog.parse(path)
    issues = []
    for k in ("pid", "day", "session"):
        if k not in r.meta:
            issues.append(f"no {k} in header")
    if len(r.tick) == 0:
        issues.append("no tick lines at all")
    bad = [p for p in r.problems if p[1] == "checksum"]
    if len(bad) > 0.001 * max(r.n_lines, 1):
        issues.append(f"{len(bad)} corrupt lines ({100 * len(bad) / r.n_lines:.2f}%)")
    if r.block.max(initial=0) > 0:
        issues.append(f"{r.block.max()} tick gaps")
    if replay.get_cal(r) is None:
        issues.append("no usable calibration")
    have = {iv[0] for iv in r.label_intervals()}
    miss = [b for b in NEEDED if b not in have]
    if miss:
        issues.append("missing blocks: " + ",".join(miss))
    ncl = sum(1 for c in r.cues if c[1] == "clench")
    return r, issues, ncl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--export", help="write an index csv of the recordings")
    a = ap.parse_args()
    files = []
    for p in a.paths:
        p = Path(p)
        files += sorted(p.glob("*.log")) if p.is_dir() else [p]
    rows, nbad = [], 0
    for f in files:
        r, issues, ncl = check(f)
        print(("OK   " if not issues else "WARN ") + mlog.summary(r))
        for i in issues:
            print("       -", i)
        nbad += bool(issues)
        rows.append(dict(file=f.name, pid=r.meta.get("pid"), day=r.meta.get("day"),
                         session=r.meta.get("session"), seconds=len(r.tick) / 200, clench_cues=ncl,
                         synthetic=r.meta.get("synthetic", "0"), issues="; ".join(issues)))
    if rows:
        import pandas as pd
        df = pd.DataFrame(rows)
        print("\nrecordings per participant and day:")
        print(df.pivot_table(index="pid", columns="day", values="file", aggfunc="count", fill_value=0))
        if a.export:
            df.to_csv(a.export, index=False)
    sys.exit(1 if nbad else 0)


if __name__ == "__main__":
    main()
