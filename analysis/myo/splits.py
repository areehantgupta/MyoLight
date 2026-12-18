"""train/test splits. never at window level - neighbouring windows overlap by
100ms so a random split would put near-copies on both sides.

within  : one recording, folds over repetitions. all windows of a repetition
          (grasp AND the rest around it, rest carries the rep number in DB6)
          stay on one side
across  : train on one recording, test on every recording of the same person
          from a different day (whole days held out)
same_day: train on one recording, test on the other session of the same day.
          not one of the three main protocols, kept because it costs nothing
          and shows how much of the "day" effect is already there within a day
loso    : leave one subject out, train on all recordings of the other nine

each split also returns a validation subset of the TRAINING side (for CNN
early stopping), chosen the same way the test side is, so validation never
sees test data.
"""
import numpy as np

# interleaved rep groups, like NinaPro's usual "train 1,3,4,6 / test 2,5" but
# using all 12 reps. fold k tests reps where (rep-1) % 3 == k
N_WITHIN_FOLDS = 3


def _rep_fold(rep):
    return (rep.astype(int) - 1) % N_WITHIN_FOLDS


def within(T):
    for r in np.unique(T["rec"]):
        inr = (T["rec"] == r) & T["keep"]
        fold = _rep_fold(T["rep"])
        for k in range(N_WITHIN_FOLDS):
            te = inr & (fold == k)
            tr_all = inr & (fold != k)
            # validation = highest-numbered training rep. rep 0 doesn't exist in
            # kept windows (DB6 rest gets a rep number), so this is always 1..12
            vrep = T["rep"][tr_all].max()
            va = tr_all & (T["rep"] == vrep)
            tr = tr_all & ~va
            s = int(T["subject"][inr][0])
            nm = T["rec_name"][r]
            yield dict(protocol="within", subject=s, train=nm, test=f"{nm}/f{k}",
                       tr=tr, va=va, te=te)


def across(T, include_same_day=True):
    recs = np.unique(T["rec"])
    info = {r: (int(T["subject"][T["rec"] == r][0]), int(T["day"][T["rec"] == r][0])) for r in recs}
    for r in recs:
        s, d = info[r]
        tr_all = (T["rec"] == r) & T["keep"]
        # validation: the last 2 reps of the training recording (11, 12 in DB6)
        va = tr_all & (T["rep"] >= T["rep"][tr_all].max() - 1)
        tr = tr_all & ~va
        others = [q for q in recs if info[q][0] == s and q != r]
        for q in others:
            te = (T["rec"] == q) & T["keep"]
            proto = "across" if info[q][1] != d else "same_day"
            if proto == "same_day" and not include_same_day:
                continue
            yield dict(protocol=proto, subject=s, train=T["rec_name"][r], test=T["rec_name"][q],
                       day_gap=abs(info[q][1] - d), tr=tr, va=va, te=te)


def lodo(T):
    """ADDED AFTER SEEING THE MAIN RESULTS (not pre-specified, not scored against
    the predictions). leave-one-day-out within a person: train on the other 4
    days (8 recordings), validate on one of them, test the held-out day. there to
    separate the day effect from the training-set-size effect, since 'across'
    trains on 1 recording but loso trains on 80"""
    for s in np.unique(T["subject"]):
        ins = (T["subject"] == s) & T["keep"]
        days = np.unique(T["day"][ins])
        for i, d in enumerate(days):
            te = ins & (T["day"] == d)
            rest = ins & (T["day"] != d)
            if len(days) >= 3:
                vd = days[(i + 1) % len(days)]
                va = rest & (T["day"] == vd)
            else:   # only happens with test data, DB6 has 5 days
                va = rest & (T["rep"] >= T["rep"][rest].max() - 1)
            tr = rest & ~va
            yield dict(protocol="lodo", subject=int(s), train=f"S{s} not D{d}", test=f"S{s}D{d}",
                       tr=tr, va=va, te=te)


def loso(T):
    subs = np.unique(T["subject"])
    for i, s in enumerate(subs):
        te = (T["subject"] == s) & T["keep"]
        vs = subs[(i + 1) % len(subs)]    # next subject round = validation
        va = (T["subject"] == vs) & T["keep"]
        tr = (T["subject"] != s) & (T["subject"] != vs) & T["keep"]
        yield dict(protocol="loso", subject=int(s), train=f"not S{s}", test=f"S{s}",
                   tr=tr, va=va, te=te)


def check_no_overlap(sp, T):
    # belt and braces: no (recording, segment) may appear in both train and test,
    # and no window index either. cheap so it runs on every split
    a = set(np.unique(T["gseg"][sp["tr"] | sp["va"]]).tolist())
    b = set(np.unique(T["gseg"][sp["te"]]).tolist())
    bad = a & b
    if bad:
        raise AssertionError(f"{sp['protocol']} {sp['test']}: {len(bad)} segments on both sides")
    if np.any(sp["tr"] & sp["te"]) or np.any(sp["va"] & sp["te"]):
        raise AssertionError("window in train and test")
