
import re
import sys
from pathlib import Path

import numpy as np

FS = 2000
FNAME = re.compile(r"S(\d+)_D(\d+)_T(\d+)\.mat$", re.I)
# columns 8, 9 are the unused slots of the 16 channel Delsys base (all zeros)
LIVE_COLS = (0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15)

# grasp names in the order of the official DB6 movement figure
# (ninapro.hevs.ch/figures/DB6_movements1.jpg). the files only hold numbers,
# and nothing official says figure order == ascending label order, so this
# mapping is an ASSUMPTION and only used for plot labels. results are keyed on
# the numbers.
FIGURE_NAMES = ["Large Diameter", "Adducted Thumb", "Index Finger Extension",
                "Medium Wrap", "Writing Tripod", "Power Sphere", "Precision Sphere"]
EXPECTED_LABELS = (0, 1, 3, 4, 6, 9, 10, 11)


def label_name(v):
    v = int(v)
    if v == 0:
        return "rest"
    if v in EXPECTED_LABELS:
        k = EXPECTED_LABELS.index(v) - 1
        return f"{v}:{FIGURE_NAMES[k]}?"   # ? = assumed name
    return str(v)


def find_files(root):
    out = []
    for p in sorted(Path(root).rglob("*.mat")):
        if p.name.startswith("._"):   # macOS resource forks inside the zips
            continue
        m = FNAME.search(p.name)
        if m:
            out.append((int(m[1]), int(m[2]), int(m[3]), p))
    out.sort()
    return out


def _get(d, *names):
    low = {k.lower(): k for k in d}
    for n in names:
        if n.lower() in low:
            return d[low[n.lower()]]
    return None


def load(path, cols=LIVE_COLS):
    """one recording -> dict. only reads the variables we use (acc is huge)"""
    want = ["emg", "stimulus", "restimulus", "repetition", "rerepetition",
            "subj", "daytesting", "time"]
    try:
        import scipy.io as sio
        d = sio.loadmat(str(path), variable_names=want)
    except NotImplementedError:
        # v7.3 files are hdf5. DB6 ones aren't, but just in case
        import h5py
        d = {}
        with h5py.File(path, "r") as f:
            for k in want:
                if k in f:
                    d[k] = np.array(f[k]).T

    emg = _get(d, "emg")
    if emg is None:
        raise ValueError(f"{path}: no emg variable")
    lab = _get(d, "restimulus")
    if lab is None:
        print(f"warning: {path.name} has no restimulus, using stimulus", file=sys.stderr)
        lab = _get(d, "stimulus")
    rep = _get(d, "rerepetition")
    if rep is None:
        rep = _get(d, "repetition")

    emg = np.asarray(emg, np.float32)
    if emg.shape[1] > max(cols):
        emg = emg[:, list(cols)]
    m = FNAME.search(Path(path).name)
    rec = dict(
        emg=emg,
        y=np.asarray(lab).ravel().astype(np.int16),
        rep=np.asarray(rep).ravel().astype(np.int16),
        cue=np.asarray(_get(d, "stimulus")).ravel().astype(np.int16),
        subject=int(m[1]) if m else int(np.ravel(_get(d, "subj"))[0]),
        day=int(m[2]) if m else int(np.ravel(_get(d, "daytesting"))[0]),
        time=int(m[3]) if m else int(np.ravel(_get(d, "time"))[0]),
        fs=FS,
        path=str(path),
    )
    if len(rec["y"]) != len(emg):
        raise ValueError(f"{path}: label length {len(rec['y'])} != emg {len(emg)}")
    return rec


def inspect(root):
    files = find_files(root)
    print(f"{len(files)} recordings under {root}")
    import scipy.io as sio
    for s, dday, t, p in files:
        d = sio.loadmat(str(p), variable_names=["emg", "restimulus", "rerepetition"])
        emg = d["emg"]
        sd = emg.std(0)
        dead = np.flatnonzero(sd == 0).tolist()
        y = d["restimulus"].ravel()
        reps = sorted(set(np.unique(d["rerepetition"][y.ravel() > 0])))
        print(f"S{s} D{dday} T{t}: {emg.shape[0] / FS:6.1f}s  cols={emg.shape[1]} dead={dead}"
              f"  labels={np.unique(y).tolist()} reps={reps[0]}..{reps[-1]}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "inspect":
        inspect(sys.argv[2])
    else:
        print(__doc__)
