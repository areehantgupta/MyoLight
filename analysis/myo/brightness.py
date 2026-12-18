"""EMG amplitude vs IMU wrist angle as the brightness control signal.

    python -m myo.brightness recordings/ --out ../results/myolight

both signals are rebuilt offline from the raw log, through the firmware code
for the IMU one (replay --dump), so firmware changes are picked up:
  imu: lamp output while holding, from the integrated, bias-corrected twist angle
  emg: 255 * clip((a - on) / (1 - on), 0, 1), a = normalised envelope

each is scored on its own tracking task (bright_imu / bright_emg blocks): from
1 s after the target appears to the relax cue.
  roughness  = rms of the >2 Hz part of the brightness signal (brightness units).
               the decision metric - lower is smoother
  steadiness = sd over the last 2 s of each target (trying to hold still)
  error      = mean |brightness - target| over the last 2 s

DECISION RULE (fixed before any real data):
  "EMG smoother" only if the median per-participant roughness is lower for EMG
  AND a one-sided Wilcoxon signed-rank test across participants gives p < 0.05.
  then the gyro is dropped for brightness. otherwise keep the gyro, with EMG only
  deciding when to read it.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from scipy.stats import wilcoxon

from . import mlog, replay


def emg_brightness(a, on):
    return 255 * np.clip((a - on) / (1 - on), 0, 1)


def hf_rms(x, fs=200, fc=2.0):
    if len(x) < 30:
        return np.nan
    b, a = butter(2, fc / (fs / 2), "high")
    return float(np.sqrt(np.mean(filtfilt(b, a, x) ** 2)))


def trials(rec, block):
    t2i = {int(t): i for i, t in enumerate(rec.tick)}
    ivs = [iv for iv in rec.label_intervals() if iv[0] == block]
    out = []
    for _, t0, t1 in ivs:
        cs = [c for c in rec.cues if t0 <= c[0] <= t1]
        for k, c in enumerate(cs):
            if not c[1].startswith("target"):
                continue
            rel = next((d for d in cs[k + 1:] if d[1] == "relax" and d[2] == c[2]), None)
            if rel is None or c[0] not in t2i or rel[0] not in t2i:
                continue
            out.append((int(c[1][6:]), t2i[c[0]] + 200, t2i[rel[0]]))
    return out


def score_recording(path):
    rec = mlog.parse(path)
    cal = replay.get_cal(rec)
    if cal is None:
        return []
    _, d = replay.run(rec, cal, dump=True)
    # dump rows: tick, a, state, angle, out. replay skips the first 200 ticks
    imu = np.full(len(rec.tick), np.nan)
    a = np.full(len(rec.tick), np.nan)
    idx = {int(t): i for i, t in enumerate(rec.tick)}
    for row in d:
        i = idx[int(row[0])]
        a[i] = row[1]
        imu[i] = row[4]
    emg = emg_brightness(a, cal["on"])
    rows = []
    for method, block, sigl in (("imu", "bright_imu", imu), ("emg", "bright_emg", emg)):
        for target, i0, i1 in trials(rec, block):
            x = sigl[i0:i1]
            x = x[~np.isnan(x)]
            if len(x) < 400:
                continue
            last = x[-400:]
            rows.append(dict(pid=rec.meta.get("pid"), day=rec.meta.get("day"), method=method,
                             target=target, roughness=hf_rms(x), steadiness=float(last.std()),
                             error=float(np.mean(np.abs(last - target)))))
    return rows


def decide(df):
    per = df.groupby(["pid", "method"]).roughness.median().unstack()
    per = per.dropna()
    res = dict(participants=len(per))
    if len(per) == 0 or not {"imu", "emg"} <= set(per.columns):
        res.update(decision="not enough data for both methods", keep_gyro=True)
        return res
    res["median_roughness_imu"] = float(per.imu.median())
    res["median_roughness_emg"] = float(per.emg.median())
    p = np.nan
    if len(per) >= 5:
        p = float(wilcoxon(per.emg, per.imu, alternative="less").pvalue)
    res["wilcoxon_p_emg_smoother"] = p
    emg_better = res["median_roughness_emg"] < res["median_roughness_imu"] and p < 0.05
    res["keep_gyro"] = not emg_better
    res["decision"] = ("EMG amplitude is smoother: drop the gyro for brightness" if emg_better else
                       "keep the gyro for brightness, EMG only gates when it is read")
    if len(per) < 5:
        res["decision"] += " (fewer than 5 participants, test not run, default kept)"
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", default="results/myolight")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args(argv)
    rows = []
    for p in sorted(Path(a.folder).glob("*.log")):
        if "synthetic=1" in open(p).readline() and not a.synthetic:
            raise SystemExit(f"{p.name} is synthetic, pass --synthetic for test runs")
        rows += score_recording(p)
    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "brightness_trials.csv", index=False)
    if len(df):
        print(df.groupby("method")[["roughness", "steadiness", "error"]].median().round(2))
    res = decide(df) if len(df) else dict(decision="no brightness trials found", keep_gyro=True)
    pd.Series(res).to_json(out / "brightness_decision.json", indent=1)
    print(res["decision"])
    if a.synthetic:
        print("*** SYNTHETIC DATA - not a result ***")


if __name__ == "__main__":
    main()
