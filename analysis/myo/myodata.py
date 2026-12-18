"""MyoLight recordings -> labelled windows, same features as DB6.

classes: rest, clench, hold, typing, lift
 - rest / typing / lift: whole block gets the block's label
 - clench / hold blocks: the contraction after each cue (found on the envelope,
   like NinaPro's restimulus refinement) gets clench / hold, the gaps get rest
 - brightness blocks and calibration: not used for decoders

groups (for splitting): cue number inside clench/hold blocks, 5 s chunks inside
the continuous blocks. windows never cross a group, label or tick gap.
"""
import numpy as np

from . import features as F
from . import replay, sig

CLASSES = ["rest", "clench", "hold", "typing", "lift"]
CONTINUOUS = ("rest", "typing", "lift")
CHUNK_TICKS = 1000        # 5 s groups in continuous blocks


def find_contractions(a, cues, t2i, kind, onset_lvl=0.05, hi_lvl=None, search_s=3.0, end_lvl=0.10):
    """per cue: (cue_tick, onset_idx, offset_idx) on the normalised envelope a.
    onset = last point under onset_lvl before the envelope first reaches hi_lvl.
    None where nothing happened after the cue (missed / no response)"""
    out = []
    for t, k, n in cues:
        if k != kind or t not in t2i:
            continue
        i0 = t2i[t]
        seg = a[i0:i0 + int(search_s * 200)]
        hit = np.flatnonzero(seg >= hi_lvl)
        if not len(hit):
            out.append((t, None, None))
            continue
        j = i0 + hit[0]
        on = j
        while on > i0 and a[on] >= onset_lvl:
            on -= 1
        off = j
        below = 0
        while off < len(a) - 1 and below < 10:      # 50 ms under end_lvl = released
            off += 1
            below = below + 1 if a[off] < end_lvl else 0
        out.append((t, on, off - 10))
    return out


def label_recording(rec, cal=None):
    """per-tick label array (strings, '' = unused) + group id + contraction list"""
    if cal is None:
        cal = replay.get_cal(rec)
    env = replay.offline_env(rec)
    a = (env - cal["rest_mu"]) / (cal["contr"] - cal["rest_mu"])
    n = len(rec.tick)
    lab = np.array([""] * n, dtype=object)
    grp = np.full(n, -1)
    t2i = {int(t): i for i, t in enumerate(rec.tick)}
    contr = {}
    gid = 0
    for name, t0, t1 in rec.label_intervals():
        if t0 not in t2i or t1 not in t2i:
            continue
        i0, i1 = t2i[t0], t2i[t1]
        if name in CONTINUOUS:
            lab[i0:i1] = name
            for c in range(i0, i1, CHUNK_TICKS):
                grp[c:min(i1, c + CHUNK_TICKS)] = gid
                gid += 1
        elif name in ("clench", "hold"):
            lab[i0:i1] = "rest"
            cues = [c for c in rec.cues if t0 <= c[0] < t1]
            found = find_contractions(a, cues, t2i, name, hi_lvl=cal["on"])
            contr.setdefault(name, []).extend(found)
            # group = from one cue to the next, so the rest around a clench
            # stays with it
            ci = [t2i[c[0]] for c in cues if c[1] == name and c[0] in t2i] + [i1]
            grp[i0:ci[0]] = gid
            gid += 1
            for k in range(len(ci) - 1):
                grp[ci[k]:ci[k + 1]] = gid
                gid += 1
            for _, on, off in found:
                if on is not None:
                    lab[on:off] = name
    return lab, grp, contr, a


def window_table(rec, zc_thresh, cal=None, win_ms=200, hop_ms=100):
    lab, grp, contr, a = label_recording(rec, cal)
    # sample level (1kHz) arrays
    lab_s = np.repeat(lab, 5)
    grp_s = np.repeat(grp, 5)
    blk_s = np.repeat(rec.block, 5)
    code = np.array([CLASSES.index(x) if x in CLASSES else -1 for x in lab])
    code_s = np.repeat(code, 5)
    x = sig.highpass(rec.emg, x0=2048)
    starts, stops = F.segments(code_s, grp_s, blk_s)
    win, hop = win_ms, hop_ms        # fs = 1000 so ms == samples
    ws, si, pos = F.window_starts(starts, stops, win, hop)
    ok = code_s[ws] >= 0
    ws, si, pos = ws[ok], si[ok], pos[ok]
    X = F.td_features(x, ws, win, zc_thresh)
    return dict(X=X, y=code_s[ws], grp=grp_s[ws], seg=si, pos=pos, t0=ws,
                end_i=(ws + win) // 5 - 1, contr=contr, a=a, lab=lab)   # end_i = tick row of the window end
