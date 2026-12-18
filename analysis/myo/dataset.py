# turns recordings (DB6 or MyoLight) into a flat window table + caches it.
# a "recording" here is any dict with emg (n, ch), y, rep, fs and some ids.
import json
import zipfile
import tempfile
from pathlib import Path

import numpy as np

from . import features as F


def window_table(rec, win_ms=200, hop_ms=100, zc_thresh=0.0):
    fs = rec["fs"]
    win = int(round(win_ms * fs / 1000))
    hop = int(round(hop_ms * fs / 1000))
    starts, stops = F.segments(rec["y"], rec["rep"])
    ws, si, pos = F.window_starts(starts, stops, win, hop)
    X = F.td_features(rec["emg"], ws, win, zc_thresh)
    return dict(
        X=X.astype(np.float32),
        y=rec["y"][ws].astype(np.int16),
        rep=rec["rep"][ws].astype(np.int16),
        seg=si.astype(np.int32),
        pos=pos.astype(np.int32),
        t0=ws.astype(np.int64),
        win=win,
        hop=hop,
    )


def rest_calibration(rec, wt, cal_rest_s):
    """mean feature vector over windows of *cued* rest, until cal_rest_s seconds
    of cued rest have gone by. returns (rest_mean, cal_end_sample)"""
    cue = rec["cue"]
    fs = rec["fs"]
    is_rest = cue == 0
    n_rest = np.cumsum(is_rest)
    need = int(cal_rest_s * fs)
    if n_rest[-1] < need:
        raise ValueError("recording has less cued rest than cal_rest_s")
    cal_end = int(np.searchsorted(n_rest, need)) + 1

    # windows lying fully inside cued rest and fully before cal_end.
    # built from the cue, so the refined labels of this recording never enter it
    starts, stops = F.segments(cue)
    ws, _, _ = F.window_starts(starts, stops, wt["win"], max(1, wt["win"] // 2))
    ok = (cue[ws] == 0) & (ws + wt["win"] <= cal_end)
    ws = ws[ok]
    if len(ws) < 5:
        raise ValueError("too few calibration windows")
    return ws, cal_end


def build_recording(rec, cfg, seed_base):
    w = cfg["windows"]
    wt = window_table(rec, w["win_ms"], w["hop_ms"], w["zc_thresh"])
    cws, cal_end = rest_calibration(rec, wt, cfg["calibration"]["cal_rest_s"])
    rest_feat = F.td_features(rec["emg"], cws, wt["win"], w["zc_thresh"]).mean(0)

    seq_len = cfg["cnn"]["seq_len"]
    # evaluation mask, identical for every model / protocol / normalisation:
    #  - after the calibration stretch
    #  - a full CNN sequence fits behind the window (pos >= seq_len-1), so LDA,
    #    logreg and the CNN are all scored on the same windows
    first_ok = wt["t0"] - (seq_len - 1) * wt["hop"]
    keep = (wt["pos"] >= seq_len - 1) & (first_ok >= cal_end)

    if cfg["balance"]["rest_to_class_mean"]:
        mv = wt["y"] != 0
        counts = [np.sum(keep & (wt["y"] == c)) for c in np.unique(wt["y"][mv])]
        n_rest = int(round(np.mean(counts)))
        ridx = np.flatnonzero(keep & (wt["y"] == 0))
        rng = np.random.default_rng(seed_base)
        if len(ridx) > n_rest:
            drop = rng.choice(ridx, len(ridx) - n_rest, replace=False)
            keep[drop] = False

    wt["keep"] = keep
    wt["rest_feat"] = rest_feat.astype(np.float32)
    wt["cal_end"] = cal_end
    return wt


def _cache_name(s, d, t):
    return f"S{s}_D{d}_T{t}.npz"


def build_db6_cache(cfg, only=None, verbose=True):
    """features for every DB6 recording -> cache_dir/*.npz. works straight off
    the zips (extracting one .mat at a time) so the 25GB of .mat files never all
    sit on disk at once"""
    from . import db6
    cache = Path(cfg["data"]["cache_dir"])
    cache.mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]

    def do(rec):
        s, d, t = rec["subject"], rec["day"], rec["time"]
        wt = build_recording(rec, cfg, seed_base=seed + 1000 * s + 10 * d + t)
        np.savez(cache / _cache_name(s, d, t), subject=s, day=d, time=t,
                 **{k: v for k, v in wt.items()})
        if verbose:
            k = wt["keep"]
            print(f"S{s} D{d} T{t}: {len(k)} windows, {k.sum()} kept, cal_end {wt['cal_end'] / rec['fs']:.1f}s",
                  flush=True)

    mat_dir = Path(cfg["data"]["mat_dir"])
    done = {p.name for p in cache.glob("*.npz")}
    if mat_dir.exists():
        for s, d, t, p in db6.find_files(mat_dir):
            if _cache_name(s, d, t) in done or (only and s not in only):
                continue
            do(db6.load(p))
            done.add(_cache_name(s, d, t))

    zdir = Path(cfg["data"].get("zip_dir", ""))
    for z in sorted(zdir.glob("DB6_s*.zip")) if zdir.exists() else []:
        # fetch.sh touches X.zip.done once a zip is complete. if there are no
        # markers at all the zips were put there by hand, so use them all
        if any(zdir.glob("*.done")) and not (zdir / (z.name + ".done")).exists():
            continue
        with zipfile.ZipFile(z) as zf:
            for name in zf.namelist():
                m = db6.FNAME.search(name)
                if not m or "__MACOSX" in name:
                    continue
                s, d, t = int(m[1]), int(m[2]), int(m[3])
                if _cache_name(s, d, t) in done or (only and s not in only):
                    continue
                with tempfile.TemporaryDirectory() as td:
                    p = Path(zf.extract(name, td))
                    do(db6.load(p))
                done.add(_cache_name(s, d, t))


def load_cache(cache_dir, subjects=None):
    """all cached recordings -> one big table (dict of arrays)"""
    parts = []
    files = sorted(Path(cache_dir).glob("S*_D*_T*.npz"))
    if not files:
        raise FileNotFoundError(f"no feature cache in {cache_dir}, run scripts/db6_features.py first")
    for rid, f in enumerate(files):
        z = np.load(f)
        if subjects and int(z["subject"]) not in subjects:
            continue
        n = len(z["y"])
        parts.append(dict(
            X=z["X"], y=z["y"], rep=z["rep"], seg=z["seg"], pos=z["pos"], keep=z["keep"],
            subject=np.full(n, int(z["subject"]), np.int16),
            day=np.full(n, int(z["day"]), np.int16),
            time=np.full(n, int(z["time"]), np.int16),
            rec=np.full(n, rid, np.int32),
            rest_feat=np.repeat(z["rest_feat"][None, :], n, axis=0),
        ))
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    names = [f.stem.replace("_", "") for f in files]   # indexed by rec id
    out["rec_name"] = np.array(names)     # stable names, rec ids shift as files get added
    # globally unique segment id so sequences can't run across recordings
    out["gseg"] = out["rec"].astype(np.int64) * 100000 + out["seg"]
    return out


def select_channels(X, ch_idx, n_feat=4):
    cols = []
    for c in ch_idx:
        cols += list(range(c * n_feat, c * n_feat + n_feat))
    return X[:, cols]


def rest_normalise(X, rest_feat):
    """amplitude feats (rms, mav, wl) divided by that session's rest value, zc
    has the rest value subtracted (it's a count, a ratio of near-zero counts blows up)"""
    Xn = X.astype(np.float64).copy()
    nch = X.shape[1] // 4
    for c in range(nch):
        for j in range(3):
            k = 4 * c + j
            Xn[:, k] = X[:, k] / np.maximum(rest_feat[:, k], 1e-12)
        Xn[:, 4 * c + 3] = X[:, 4 * c + 3] - rest_feat[:, 4 * c + 3]
    return Xn


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=str)
