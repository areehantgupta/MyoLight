"""state machine vs learned decoders on MyoLight's own recordings.

    python -m myo.devcompare recordings/ --out ../results/myolight

the question is about the DEVICE, so everything is scored as events, not windows:
  trigger      = anything that would change the light. state machine: CLICK or
                 HOLD_START. learned: start of a run of >=2 windows predicted
                 clench, or >=4 predicted hold (300 ms refractory)
  detected     = a cued clench with a CLICK / clench trigger between its onset
                 -100 ms and its offset +1 s (holds: HOLD_START / hold trigger)
  false trig.  = any trigger inside a rest, typing or lift block, per minute
  latency      = trigger time - contraction onset (onset from the envelope,
                 found the same way for every decoder)

learned decoders are trained without the test recording's day (across-day:
leave-one-day-out within a person) or without its person (loso). the state
machine needs no training, only that recording's own calibration, so its
numbers are the same under both protocols.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import mlog, myodata, replay

FALSE_BLOCKS = ("rest", "typing", "lift")
RUN_CLENCH, RUN_HOLD, REFRACT_T = 2, 4, 60


def load_all(folder, zc_thresh, allow_synthetic=False):
    recs = []
    for p in sorted(Path(folder).glob("*.log")):
        r = mlog.parse(p)
        if r.meta.get("synthetic") == "1" and not allow_synthetic:
            raise SystemExit(f"{p.name} is synthetic - pass --synthetic if that's intended (test runs only)")
        cal = replay.get_cal(r)
        if cal is None:
            print(f"skip {p.name}: no usable calibration")
            continue
        wt = myodata.window_table(r, zc_thresh, cal)
        recs.append(dict(rec=r, cal=cal, wt=wt, pid=r.meta.get("pid", "?"), day=int(r.meta.get("day", 0))))
    return recs


def learned_events(pred, end_i):
    """window predictions (class idx, time ordered) -> [(row, kind)]"""
    out = []
    last = -10 ** 9
    ci, hi = myodata.CLASSES.index("clench"), myodata.CLASSES.index("hold")
    run_c = run_h = 0
    for p, e in zip(pred, end_i):
        run_c = run_c + 1 if p == ci else 0
        run_h = run_h + 1 if p == hi else 0
        if e - last < REFRACT_T:
            continue
        if run_c == RUN_CLENCH:
            out.append((e, "clench")); last = e
        elif run_h == RUN_HOLD:
            out.append((e, "hold")); last = e
    return out


def sm_events(r):
    t2i = {int(t): i for i, t in enumerate(r["rec"].tick)}
    ev = replay.run(r["rec"], r["cal"])
    m = {"CLICK": "clench", "HOLD_START": "hold"}
    return [(t2i[t], m[n]) for t, n, _ in ev if n in m and t in t2i]


def score(r, events):
    rec = r["rec"]
    t2i = {int(t): i for i, t in enumerate(rec.tick)}
    res = {}
    for kind in ("clench", "hold"):
        found = r["wt"]["contr"].get(kind, [])
        hits, lat = 0, []
        for _, on, off in found:
            if on is None:
                continue
            cand = [e for e, k in events if k == kind and on - 20 <= e <= off + 200]
            if cand:
                hits += 1
                lat.append((cand[0] - on) * 5.0)
        res[f"{kind}_n"] = sum(1 for f in found if f[1] is not None)
        res[f"{kind}_hit"] = hits
        res[f"{kind}_lat_ms"] = float(np.median(lat)) if lat else np.nan
    for name, t0, t1 in rec.label_intervals():
        if name not in FALSE_BLOCKS or t0 not in t2i or t1 not in t2i:
            continue
        i0, i1 = t2i[t0], t2i[t1]
        n = sum(1 for e, _ in events if i0 <= e < i1)
        mins = (i1 - i0) / 200 / 60
        res[f"fp_{name}_n"] = res.get(f"fp_{name}_n", 0) + n
        res[f"fp_{name}_min"] = res.get(f"fp_{name}_min", 0) + mins
    for b in FALSE_BLOCKS:
        if f"fp_{b}_min" in res:
            res[f"fp_{b}_per_min"] = res[f"fp_{b}_n"] / max(res[f"fp_{b}_min"], 1e-9)
    return res


def make_model(name, n_feat, cfg):
    if name == "lda":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    if name == "logreg":
        return LogisticRegression(C=1.0, max_iter=500)
    raise ValueError(name)


def fit_predict_cnn(train, test, cfg, seed):
    from . import cnn
    Xtr = np.vstack([r["wt"]["X"] for r in train])
    sc = StandardScaler().fit(Xtr)
    # one big array: train recordings then the test recording, segment ids made unique
    X, y, gseg, owner = [], [], [], []
    off = 0
    for k, r in enumerate(train + [test]):
        wt = r["wt"]
        X.append(sc.transform(wt["X"]))
        y.append(wt["y"])
        gseg.append(wt["seg"] + off)
        owner.append(np.full(len(wt["y"]), k))
        off += wt["seg"].max() + 1
    X, y, gseg, owner = map(np.concatenate, (X, y, gseg, owner))
    pos = np.concatenate([r["wt"]["pos"] for r in train + [test]])
    L = cfg["seq_len"]
    ok = pos >= L - 1
    tr_all = np.flatnonzero(ok & (owner < len(train)))
    # validation: every 5th training group
    g = np.concatenate([r["wt"]["grp"] + 10 ** 6 * k for k, r in enumerate(train + [test])])
    va_mask = (g[tr_all] % 5) == 0
    te = np.flatnonzero(ok & (owner == len(train)))
    pred_te, _ = cnn.fit_predict(X, y, gseg, tr_all[~va_mask], tr_all[va_mask], te,
                                 len(myodata.CLASSES), cfg, seed)
    # windows without a full sequence behind them get "rest" (the device would
    # have no output yet either)
    full = np.zeros(len(test["wt"]["y"]), int)
    full[np.flatnonzero(test["wt"]["pos"] >= L - 1)] = pred_te
    return full


def run(recs, models, cfg, seed=0):
    rows = []
    for i, r in enumerate(recs):
        base = dict(pid=r["pid"], day=r["day"], rec=Path(r["rec"].path).name)
        ev = sm_events(r)
        rows.append(dict(base, decoder="state_machine", protocol="none(calibrated)", **score(r, ev)))
        for proto in ("across_day", "loso"):
            if proto == "across_day":
                train = [q for q in recs if q["pid"] == r["pid"] and q["day"] != r["day"]]
            else:
                train = [q for q in recs if q["pid"] != r["pid"]]
            if not train:
                continue
            ntr = sum(len(q["wt"]["y"]) for q in train)
            for m in models:
                if m == "cnn":
                    if ntr < cfg.get("min_cnn_windows", 20000):
                        continue   # not enough to train it honestly, skip rather than report noise
                    pred = fit_predict_cnn(train, r, cfg, seed + i)
                else:
                    Xtr = np.vstack([q["wt"]["X"] for q in train])
                    ytr = np.concatenate([q["wt"]["y"] for q in train])
                    sc = StandardScaler().fit(Xtr)
                    clf = make_model(m, Xtr.shape[1], cfg).fit(sc.transform(Xtr), ytr)
                    pred = clf.predict(sc.transform(r["wt"]["X"]))
                order = np.argsort(r["wt"]["end_i"], kind="stable")
                evs = learned_events(pred[order], r["wt"]["end_i"][order])
                rows.append(dict(base, decoder=m, protocol=proto, n_train_windows=ntr, **score(r, evs)))
    return pd.DataFrame(rows)


def summarise(df):
    g = df.groupby(["decoder", "protocol"])
    out = pd.DataFrame({
        "recordings": g.size(),
        "clench_detected": g.clench_hit.sum().astype(str) + "/" + g.clench_n.sum().astype(str),
        "clench_rate": g.clench_hit.sum() / g.clench_n.sum(),
        "hold_rate": g.hold_hit.sum() / g.hold_n.sum(),
        "fp_rest_per_min": g.fp_rest_n.sum() / g.fp_rest_min.sum(),
        "fp_typing_per_min": g.fp_typing_n.sum() / g.fp_typing_min.sum(),
        "fp_lift_per_min": g.fp_lift_n.sum() / g.fp_lift_min.sum(),
        "latency_ms_median": g.clench_lat_ms.median(),
    })
    return out.round(3)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", default="results/myolight")
    ap.add_argument("--zc", type=float, default=8.0, help="zc threshold in adc counts")
    ap.add_argument("--models", nargs="+", default=["lda", "logreg", "cnn"])
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args(argv)
    cfg = dict(seq_len=5, epochs=15, patience=4, batch=256, lr=2e-3, width=32, dropout=0.2,
               min_cnn_windows=20000)
    recs = load_all(a.folder, a.zc, a.synthetic)
    df = run(recs, a.models, cfg)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "device_compare_per_recording.csv", index=False)
    s = summarise(df)
    s.to_csv(out / "device_compare_summary.csv")
    print(s.to_string())
    print("\nper recording rows in", out / "device_compare_per_recording.csv")
    if a.synthetic:
        print("\n*** SYNTHETIC DATA - pipeline check only, not a result ***")


if __name__ == "__main__":
    main()
