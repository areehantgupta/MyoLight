"""DB6 experiment: 3 decoders x 3 protocols x {14 ch, 1 ch} x {no norm, session-rest norm}

    python -m myo.run_db6 --config configs/db6.toml --out ../results/db6
    python -m myo.run_db6 --models lda logreg          # quick pass first

rows go to folds.csv one per (model, channels, norm, split) and are appended as
they finish, so a killed run picks up where it stopped. confusion matrices
are summed per condition into confusion.npz
"""
import argparse
import json
import sys
import time
import tomllib
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

from . import dataset as D
from . import splits as S


def make_linear(name, cfg):
    if name == "lda":
        
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    return LogisticRegression(C=cfg["logreg"]["C"], max_iter=cfg["logreg"]["max_iter"])


def run(cfg, out, models, protocols, chan_sets, norms, log=print):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    T = D.load_cache(cfg["data"]["cache_dir"])
    labels = np.unique(T["y"])
    lab2i = {int(v): i for i, v in enumerate(labels)}
    yi = np.array([lab2i[int(v)] for v in T["y"]])
    log(f"{len(T['y'])} windows, {T['keep'].sum()} in evaluation, labels {labels.tolist()}, "
        f"{len(np.unique(T['rec']))} recordings")

    fold_csv = out / "folds.csv"
    done = set()
    if fold_csv.exists():
        old = pd.read_csv(fold_csv)
        done = set(zip(old.model, old.chans, old.norm, old.protocol, old.test, old.train))
    cm_path = out / "confusion.npz"
    cms = dict(np.load(cm_path)) if cm_path.exists() else {}

    nch = T["X"].shape[1] // 4
    single = cfg["channels"]["single"]
    chan_idx = {"all": list(range(nch)), "single": [single]}
    info = dict(labels=labels.tolist(), single_channel=single,
                single_reason=cfg["channels"]["single_reason"], cfg=cfg,
                n_windows=int(len(T["y"])), n_eval=int(T["keep"].sum()))
    D.save_json(info, out / "run_info.json")

    for chans in chan_sets:
        Xc = D.select_channels(T["X"], chan_idx[chans])
        Rc = D.select_channels(T["rest_feat"], chan_idx[chans])
        for norm in norms:
            X = D.rest_normalise(Xc, Rc) if norm == "rest" else Xc.astype(np.float64)
            gens = {"within": S.within, "across": S.across, "loso": S.loso, "lodo": S.lodo}
            for proto in protocols:
                t_proto = time.time()
                rows = []
                fitted = {}     # model name -> (train key, fitted thing), reused across test sets
                for sp in gens[proto](T):
                    S.check_no_overlap(sp, T)
                    todo = [m for m in models
                            if (m, chans, norm, sp["protocol"], sp["test"], sp["train"]) not in done]
                    if not todo:
                        continue
                    tr = np.flatnonzero(sp["tr"])
                    va = np.flatnonzero(sp["va"])
                    te = np.flatnonzero(sp["te"])
                    tkey = (sp["protocol"] != "within", sp["train"])
                    for m in todo:
                        t0 = time.time()
                        old = fitted.get(m)
                        reuse = old is not None and old[0] == tkey and sp["protocol"] != "within"
                        if m == "cnn":
                            from . import cnn
                            if reuse:
                                Xs, model = old[1]
                                pred = cnn.predict_idx(model, Xs, T["gseg"], te, cfg["cnn"]["seq_len"])
                            else:
                                # scaler sees training windows only
                                Xs = StandardScaler().fit(X[tr]).transform(X)
                                # crc32 not hash(): python salts str hashes per process,
                                # which would make the seeds different every run
                                seed = cfg["seed"] + zlib.crc32(f"{chans}{norm}{sp['train']}".encode()) % 10000
                                pred, model = cnn.fit_predict(Xs, yi, T["gseg"], tr, va, te, len(labels),
                                                              cfg["cnn"], seed)
                                fitted[m] = (tkey, (Xs, model))
                        else:
                            if reuse:
                                sc, clf = old[1]
                            else:
                                # linear models get train+val, they have nothing to early-stop
                                trv = np.concatenate([tr, va])
                                sc = StandardScaler().fit(X[trv])
                                clf = make_linear(m, cfg).fit(sc.transform(X[trv]), yi[trv])
                                fitted[m] = (tkey, (sc, clf))
                            pred = clf.predict(sc.transform(X[te]))
                        yt = yi[te]
                        row = dict(model=m, chans=chans, norm=norm, protocol=sp["protocol"],
                                   subject=sp["subject"], train=sp["train"], test=sp["test"],
                                   day_gap=sp.get("day_gap", 0), n=len(te),
                                   acc=accuracy_score(yt, pred),
                                   bal_acc=balanced_accuracy_score(yt, pred),
                                   f1=f1_score(yt, pred, average="macro"),
                                   secs=round(time.time() - t0, 2))
                        rows.append(row)
                        key = f"{m}|{chans}|{norm}|{sp['protocol']}"
                        cm = confusion_matrix(yt, pred, labels=range(len(labels)))
                        cms[key] = cms.get(key, 0) + cm
                    if len(rows) >= 40:
                        _flush(rows, fold_csv, cms, cm_path)
                        rows = []
                _flush(rows, fold_csv, cms, cm_path)
                log(f"{chans}/{norm}/{proto} done in {time.time() - t_proto:.0f}s")


def _flush(rows, path, cms, cm_path):
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(path, mode="a", header=not path.exists(), index=False)
    np.savez(cm_path, **cms)


def main(argv=None):
    here = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(here / "configs/db6.toml"))
    ap.add_argument("--out", default=str(here.parent / "results/db6"))
    ap.add_argument("--models", nargs="+", default=["lda", "logreg", "cnn"])
    ap.add_argument("--protocols", nargs="+", default=["within", "across", "loso"])
    ap.add_argument("--chans", nargs="+", default=["all", "single"])
    ap.add_argument("--norms", nargs="+", default=["none", "rest"])
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(argv)
    cfg = tomllib.load(open(a.config, "rb"))
    try:
        import torch
        torch.set_num_threads(a.threads)
    except ImportError:
        if "cnn" in a.models:
            sys.exit("cnn needs pytorch")
    run(cfg, a.out, a.models, a.protocols, a.chans, a.norms,
        log=lambda s: print(time.strftime("%H:%M:%S"), s, flush=True))


if __name__ == "__main__":
    main()
