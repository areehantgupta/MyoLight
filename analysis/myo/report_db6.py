"""results/db6/*/folds.csv -> tables, plots, prediction check, RESULTS.md

    python -m myo.report_db6 --res ../results/db6
"""
import argparse
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CHANCE = 12.5
MODELS = ["lda", "logreg", "cnn"]
MNAME = {"lda": "LDA", "logreg": "Logistic reg.", "cnn": "1D CNN"}
PROTO = ["within", "across", "loso"]
PNAME = {"within": "Within session", "across": "Across days", "loso": "Across people",
         "same_day": "Other session, same day", "lodo": "Across days, trained on 4 days (post hoc)"}
EXTRA = ["same_day", "lodo"]   # reported, never scored against the predictions
CNAME = {"all": "14 channels", "single": "1 channel"}
ROOT = Path(__file__).resolve().parents[2]


def load(res):
    parts = sorted(Path(res).rglob("folds.csv"))
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df = df.drop_duplicates(["model", "chans", "norm", "protocol", "train", "test"])
    return df


def per_subject(df, col="acc"):
    # folds -> one number per subject, so every subject counts equally
    return (df.groupby(["model", "chans", "norm", "protocol", "subject"])[col].mean() * 100).reset_index()


def boot_ci(x, n=5000, seed=0):
    x = np.asarray(x)
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (n, len(x))).mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def summary_table(df):
    rows = []
    ps = {c: per_subject(df, c) for c in ("acc", "bal_acc", "f1")}
    for (m, ch, nm, pr), g in ps["acc"].groupby(["model", "chans", "norm", "protocol"]):
        lo, hi = boot_ci(g.acc)
        sel = lambda c: ps[c][(ps[c].model == m) & (ps[c].chans == ch) & (ps[c].norm == nm) & (ps[c].protocol == pr)][c]
        rows.append(dict(model=m, chans=ch, norm=nm, protocol=pr, subjects=len(g),
                         acc=g.acc.mean(), acc_sd=g.acc.std(), ci_lo=lo, ci_hi=hi,
                         bal_acc=sel("bal_acc").mean(), macro_f1=sel("f1").mean(),
                         folds=int(((df.model == m) & (df.chans == ch) & (df.norm == nm) & (df.protocol == pr)).sum())))
    return pd.DataFrame(rows)


def load_predictions():
    pf = ROOT / "predictions/predictions.toml"
    with open(pf, "rb") as f:
        return tomllib.load(f)


def why_note(proto, ch, measured, lo, hi):
    """cautious, generic possible reasons. NOT conclusions - things to check"""
    if lo <= measured <= hi:
        return ""
    high = measured > hi
    notes = {
        ("within", "all"): ("rest windows were balanced to the grasp count and windows are 'pure' (one label), "
                            "which makes within-session easier than in papers using all rest or every 10 ms window"
                            if high else
                            "only 2/3 of each session trains each fold; Palermo et al. used random forests"),
        ("within", "single"): ("the chosen channel may sit over muscles that do differ between these grasps"
                               if high else "the channel may carry little grasp-specific information"),
        ("across", "all"): ("training on a whole recording (12 reps) gives more data than the within folds; "
                            "electrode positions were pen-marked between days in DB6, which may limit shift"
                            if high else "the model saw ONE recording; a 14-channel model fitted to one session's exact "
                            "electrode/skin state may overfit it (compare the 4-day-training row). day-to-day "
                            "shift may also simply be larger than assumed"),
        ("across", "single"): ("effort level alone separates some grasps consistently across days"
                               if high else "one channel's amplitude scale drifts between days"),
        ("loso", "all"): ("these models trained on 80 recordings from 8 people, so they've already seen a lot of "
                          "session-to-session variation; the electrode ring is placed the same way on everyone"
                          if high else "anatomy and placement differ more between people than between days"),
        ("loso", "single"): ("rest vs grasp is separable from amplitude alone even across people, which is "
                             "1 of 8 classes for free" if high else ""),
    }
    return notes.get((proto, ch), "")


def predictions_table(summ, pred):
    acc = pred["db6"]["accuracy"]
    margin = pred["operational"]["chance_margin_pp"]
    s0 = summ[summ.norm == "none"]
    rows = []
    for m in MODELS:
        for pr in PROTO:
            for ch in ("all", "single"):
                key = f"{pr}_{ch}"
                g = s0[(s0.model == m) & (s0.protocol == pr) & (s0.chans == ch)]
                if not len(g):
                    continue
                v = float(g.acc.iloc[0])
                p = acc[key]
                if p == "chance":
                    lo, hi, ptxt = 0.0, CHANCE + margin, f"close to chance (<= {CHANCE + margin:.1f}%)"
                else:
                    lo, hi = p
                    ptxt = f"{lo:g}-{hi:g}%"
                ok = lo <= v <= hi
                diff = 0.0 if ok else (v - hi if v > hi else v - lo)
                rows.append(dict(decoder=MNAME[m], evaluation=PNAME[pr], channels=CNAME[ch], predicted=ptxt,
                                 measured=f"{v:.1f}% [{g.ci_lo.iloc[0]:.1f}, {g.ci_hi.iloc[0]:.1f}]",
                                 correct="yes" if ok else "NO",
                                 discrepancy="" if ok else f"{diff:+.1f} pp ({'above' if diff > 0 else 'below'} range)",
                                 possible_reasons=why_note(pr, ch, v, lo, hi)))
    return pd.DataFrame(rows)


def norm_table(summ, pred):
    nrm = pred["db6"]["normalisation"]
    rows = []
    for m in MODELS:
        for ch in ("all", "single"):
            g = summ[(summ.model == m) & (summ.chans == ch)].set_index(["protocol", "norm"]).acc
            try:
                w, a0, a1 = g[("within", "none")], g[("across", "none")], g[("across", "rest")]
                l0, l1 = g[("loso", "none")], g[("loso", "rest")]
            except KeyError:
                continue
            loss = w - a0
            frac = (a1 - a0) / loss if loss > 0 else np.nan
            f_lo, f_hi = nrm["across_recovered_fraction"]
            p_lo, p_hi = nrm["loso_recovered_pp"]
            rows.append(dict(decoder=MNAME[m], channels=CNAME[ch],
                             day_loss_pp=round(loss, 1), day_recovered_pp=round(a1 - a0, 1),
                             day_recovered_fraction=round(frac, 2), predicted_fraction="1/3-1/2",
                             day_correct="yes" if f_lo <= frac <= f_hi else "NO",
                             person_recovered_pp=round(l1 - l0, 1), predicted_pp="2-5",
                             person_correct="yes" if p_lo <= (l1 - l0) <= p_hi else "NO"))
    return pd.DataFrame(rows)


def plots(df, summ, out):
    out.mkdir(parents=True, exist_ok=True)
    cols = {"all": "#2f6db3", "single": "#e08a2c"}
    # 1. main comparison: protocol x model, 14 vs 1 channel, no normalisation
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, pr in zip(axes, PROTO):
        for k, ch in enumerate(("all", "single")):
            g = summ[(summ.protocol == pr) & (summ.chans == ch) & (summ.norm == "none")].set_index("model")
            g = g.reindex(MODELS)
            x = np.arange(3) + (k - 0.5) * 0.38
            ax.bar(x, g.acc, 0.36, color=cols[ch], label=CNAME[ch],
                   yerr=[g.acc - g.ci_lo, g.ci_hi - g.acc], capsize=3, error_kw=dict(lw=0.8))
        ax.axhline(CHANCE, color="k", ls="--", lw=0.8)
        ax.set_xticks(range(3), [MNAME[m] for m in MODELS])
        ax.set_title(PNAME[pr])
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("accuracy (%)  - mean of 10 subjects, 95% CI")
    axes[0].text(2.6, CHANCE + 1, "chance 12.5%", ha="right", fontsize=8)
    axes[-1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "accuracy_by_protocol.png", dpi=150)
    plt.close(fig)

    # 2. normalisation effect
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, ch in zip(axes, ("all", "single")):
        for j, m in enumerate(MODELS):
            g = summ[(summ.model == m) & (summ.chans == ch)].set_index(["protocol", "norm"]).acc
            for k, nm in enumerate(("none", "rest")):
                vals = [g.get((p, nm), np.nan) for p in PROTO]
                ax.plot(np.arange(3) + 0.08 * (j - 1), vals, marker="os"[k], ls="-" if nm == "none" else ":",
                        color=f"C{j}", label=f"{MNAME[m]}, {'no norm' if nm == 'none' else 'rest norm'}")
        ax.axhline(CHANCE, color="k", ls="--", lw=0.8)
        ax.set_xticks(range(3), [PNAME[p] for p in PROTO])
        ax.set_title(CNAME[ch])
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("accuracy (%)")
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "normalisation_effect.png", dpi=150)
    plt.close(fig)

    # 3. across-day accuracy vs day gap
    a = df[(df.protocol.isin(["across", "same_day"])) & (df.norm == "none")]
    if len(a):
        fig, ax = plt.subplots(figsize=(6, 4))
        for ch, ls in (("all", "-"), ("single", "--")):
            for j, m in enumerate(MODELS):
                g = a[(a.chans == ch) & (a.model == m)].groupby("day_gap").acc.mean() * 100
                if len(g):
                    ax.plot(g.index, g.values, ls=ls, marker="o", color=f"C{j}", label=f"{MNAME[m]} {CNAME[ch]}")
        ax.axhline(CHANCE, color="k", lw=0.8, ls=":")
        ax.set_xlabel("days between training and test recording (0 = other session same day)")
        ax.set_ylabel("accuracy (%)")
        ax.legend(frameon=False, fontsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / "across_day_gap.png", dpi=150)
        plt.close(fig)

    # 4. per subject spread
    ps = per_subject(df[df.norm == "none"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, ch in zip(axes, ("all", "single")):
        g = ps[ps.chans == ch]
        pos, labels, data = [], [], []
        for i, pr in enumerate(PROTO):
            for j, m in enumerate(MODELS):
                d = g[(g.protocol == pr) & (g.model == m)].acc.values
                if len(d):
                    data.append(d)
                    pos.append(i * 4 + j)
                    labels.append(f"{MNAME[m][:3]}\n{pr}")
        ax.boxplot(data, positions=pos, widths=0.7)
        ax.set_xticks(pos, labels, fontsize=7)
        ax.axhline(CHANCE, color="k", ls="--", lw=0.8)
        ax.set_title(f"{CNAME[ch]}: per-subject accuracy")
    axes[0].set_ylabel("accuracy (%)")
    fig.tight_layout()
    fig.savefig(out / "per_subject.png", dpi=150)
    plt.close(fig)


def confusion_plots(res, out, labels):
    from .db6 import label_name
    cms = {}
    for p in Path(res).rglob("confusion.npz"):
        for k, v in np.load(p).items():
            cms[k] = cms.get(k, 0) + v
    names = [label_name(v) for v in labels]
    rows = []
    for ch in ("all", "single"):
        fig, axes = plt.subplots(3, 3, figsize=(13, 12))
        for i, m in enumerate(MODELS):
            for j, pr in enumerate(PROTO):
                ax = axes[i, j]
                cm = cms.get(f"{m}|{ch}|none|{pr}")
                if cm is None:
                    ax.axis("off")
                    continue
                r = cm / np.maximum(cm.sum(1, keepdims=True), 1)
                ax.imshow(r, vmin=0, vmax=1, cmap="Blues")
                for a in range(len(r)):
                    for b in range(len(r)):
                        ax.text(b, a, f"{r[a, b] * 100:.0f}", ha="center", va="center", fontsize=6,
                                color="w" if r[a, b] > 0.5 else "k")
                ax.set_title(f"{MNAME[m]}, {PNAME[pr]}", fontsize=9)
                ax.set_xticks(range(len(names)), names, rotation=90, fontsize=6)
                ax.set_yticks(range(len(names)), names, fontsize=6)
                for k, lab in enumerate(names):
                    rows.append(dict(model=m, chans=ch, protocol=pr, cls=lab, recall=r[k, k]))
        fig.suptitle(f"row-normalised confusion (%), {CNAME[ch]}, no normalisation. "
                     "'?' names are the assumed figure order")
        fig.tight_layout()
        fig.savefig(out / f"confusion_{ch}.png", dpi=130)
        plt.close(fig)
    pc = pd.DataFrame(rows)
    if len(pc):
        pc = pc.pivot_table(index=["chans", "protocol", "cls"], columns="model", values="recall")
        pc.to_csv(out / "per_class_recall.csv")
    return pc


def md_table(df, floatfmt=".1f"):
    return df.to_markdown(index=False, floatfmt=floatfmt)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=str(ROOT / "results/db6"))
    a = ap.parse_args(argv)
    res = Path(a.res)
    out = res / "report"
    out.mkdir(parents=True, exist_ok=True)
    pred = load_predictions()
    df = load(res)
    summ = summary_table(df)
    summ.round(2).to_csv(out / "summary.csv", index=False)
    plots(df, summ, out)
    import json
    info = json.loads(next(res.rglob("run_info.json")).read_text())
    pc = confusion_plots(res, out, info["labels"])
    pt = predictions_table(summ, pred)
    pt.to_csv(out / "predictions_vs_results.csv", index=False)
    nt = norm_table(summ, pred)
    nt.to_csv(out / "normalisation_vs_prediction.csv", index=False)
    ps = per_subject(df)
    ps.round(2).to_csv(out / "per_subject.csv", index=False)

    s = summ.copy()
    s["label"] = s.model.map(MNAME) + " / " + s.chans.map(CNAME) + " / " + s.norm
    piv = s.pivot_table(index=["model", "chans", "norm"], columns="protocol", values="acc").reindex(columns=PROTO + EXTRA).reset_index()
    piv["model"] = piv.model.map(MNAME)
    piv["chans"] = piv.chans.map(CNAME)
    piv = piv.rename(columns={p: PNAME[p] + " (%)" for p in PROTO + EXTRA})
    full = s[["model", "chans", "norm", "protocol", "subjects", "folds", "acc", "acc_sd", "ci_lo", "ci_hi",
              "bal_acc", "macro_f1"]].copy()

    lines = [
        "# NinaPro DB6 results",
        "",
        f"Generated by `analysis/myo/report_db6.py` from `folds.csv`. Accuracy is the primary measure: "
        f"each subject's mean fold accuracy, then the mean over the {int(summ.subjects.max())} subjects, in % "
        "(square brackets: 95% bootstrap CI over subjects). Chance = 12.5% (8 classes, "
        "rest balanced to the mean grasp count).",
        "",
        f"Single channel used: live channel index {info['single_channel']} - {info['single_reason']}",
        "",
        "## Accuracy (%)",
        "",
        md_table(piv),
        "",
        "## Predictions vs measured (no normalisation)",
        "",
        "Predictions are copied from `predictions/predictions.toml`. "
        "'possible_reasons' are things worth checking, not established explanations.",
        "",
        md_table(pt),
        "",
        "## Session-rest normalisation vs prediction",
        "",
        "Rest normalisation uses the first 6 s of cued rest of each recording (its own calibration). "
        "This is a *calibrated* evaluation; the 'none' rows are fully uncalibrated. Both score exactly "
        "the same windows.",
        "",
        md_table(nt, "g"),
        "",
        "## All conditions",
        "",
        md_table(full, ".1f"),
        "",
        "Plots: `accuracy_by_protocol.png`, `normalisation_effect.png`, `across_day_gap.png`, "
        "`per_subject.png`, `confusion_all.png`, `confusion_single.png`. Per-class recall: "
        "`per_class_recall.csv`. Per-subject numbers: `per_subject.csv`.",
    ]
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))
    print(md_table(pt))
    print(md_table(nt, "g"))
    print("written to", out)


if __name__ == "__main__":
    main()
