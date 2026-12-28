"""Figures for the progress report. Every number is read from the project's result files.

    python reports/make_figures.py      # writes reports/fig/*.png and reports/fig/numbers.json
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, P)
from ensemble_config import ENSEMBLE, ensemble  # noqa: E402

FIG = os.path.join(P, "reports", "fig")
os.makedirs(FIG, exist_ok=True)
MODELS = ("xception", "capsnet", "mesonet")

# validated pairs (dataviz validator, light surface): version identity and class identity
C_V2, C_V3 = "#257de0", "#f47230"
C_REAL, C_FAKE = "#00b894", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 220, "savefig.bbox": "tight"})


def p(*a):
    return os.path.join(P, *a)


# ------------------------------------------------------------------ load video-level scores per dataset/version
def celeb(version):
    pat = "kaggle_v2/{m}/{m}_test_videos.csv" if version == "v2" else "kaggle_p1v3/results/{m}_v3_celebdf_test_videos.csv"
    d = None
    for m in MODELS:
        x = pd.read_csv(p(*pat.format(m=m).split("/")), dtype={"video": str})[["video", "label", "score"]].rename(columns={"score": m})
        d = x if d is None else d.merge(x, on=["video", "label"])
    return d


def dfdc(version):
    f = "kaggle_dfdc_result" if version == "v2" else "kaggle_dfdc_result_v3"
    d = pd.read_csv(p("evaluation", f, "dfdc_videos_shard0.csv"))
    return d[d.frames > 0]


ff = pd.read_csv(p("evaluation", "kaggle_ffpp_result", "ffpp_videos.csv"))
ff = ff[ff.frames > 0]


def ffpp(version):
    d = ff.copy()
    for m in MODELS:
        d[m] = d[f"{m}_{version}"]
    return d


DATA = {"Celeb-DF test": celeb, "DFDC part 5": dfdc, "FF++ C23": ffpp}
scores = {(ds, v): f(v).assign(ens=lambda d, v=v: ensemble(d, v)) for ds, f in DATA.items() for v in ("v2", "v3")}

summ = {"DFDC part 5": {v: json.load(open(p("evaluation", f, "dfdc_summary.json")))["results"]["ensemble"]
                        for v, f in (("v2", "kaggle_dfdc_result"), ("v3", "kaggle_dfdc_result_v3"))}}
ffs = json.load(open(p("evaluation", "kaggle_ffpp_result", "ffpp_summary.json")))["results"]
summ["FF++ C23"] = {v: ffs[f"ensemble_{v}"] for v in ("v2", "v3")}


def boot_ci(y, s, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            out.append(roc_auc_score(y[i], s[i]))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


numbers = {}
for (ds, v), d in scores.items():
    t = ENSEMBLE[v]["threshold"]
    pred = d.ens >= t
    y = d.label.values
    ci = summ[ds][v]["auc_95ci"] if ds in summ else boot_ci(y, d.ens.values)
    numbers[f"{ds}|{v}"] = dict(auc=float(roc_auc_score(y, d.ens)), ci=ci, acc=float(np.mean(pred == y)),
                                fakes=f"{int(pred[y == 1].sum())}/{int((y == 1).sum())}",
                                reals=f"{int((~pred[y == 0]).sum())}/{int((y == 0).sum())}", n=len(d),
                                per_model={m: float(roc_auc_score(y, d[m])) for m in MODELS})
    if ds in summ:   # the recomputation must equal the Kaggle summary
        assert abs(numbers[f"{ds}|{v}"]["auc"] - summ[ds][v]["auc"]) < 1e-6, (ds, v)

# ------------------------------------------------------------------ Fig 1: ensemble AUC, v2 vs v3, with 95% CI
fig, ax = plt.subplots(figsize=(6.6, 2.9))
xs = np.arange(len(DATA))
w = 0.34
for k, (v, c) in enumerate((("v2", C_V2), ("v3", C_V3))):
    vals = [numbers[f"{ds}|{v}"]["auc"] for ds in DATA]
    lo = [vals[i] - numbers[f"{ds}|{v}"]["ci"][0] for i, ds in enumerate(DATA)]
    hi = [numbers[f"{ds}|{v}"]["ci"][1] - vals[i] for i, ds in enumerate(DATA)]
    pos = xs + (k - 0.5) * (w + 0.02)
    ax.bar(pos, vals, w, color=c, label=f"{v}", zorder=2)
    ax.errorbar(pos, vals, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.9, capsize=3, zorder=3)
    for x_, v_, h in zip(pos, vals, hi):
        ax.text(x_, v_ + h + 0.012, f"{v_:.3f}", ha="center", va="bottom", fontsize=8.5, color=INK)
ax.axhline(0.5, color=INK2, lw=0.8, ls=(0, (3, 3)))
ax.text(len(DATA) - 0.03, 0.505, "chance\n(0.5)", ha="right", va="bottom", fontsize=7.5, color=INK2)
ax.set_xlim(-0.6, len(DATA))
ax.set_xticks(xs, list(DATA))
ax.set_ylim(0.4, 1.06)
ax.set_ylabel("Video-level AUC (ensemble)")
ax.legend(loc="upper right", ncol=2, fontsize=8.5, bbox_to_anchor=(1, 1.13))
ax.grid(axis="x", visible=False)
fig.savefig(os.path.join(FIG, "fig1_auc.png"))
plt.close(fig)

# ------------------------------------------------------------------ Fig 2: ROC curves
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
for ax, ds in zip(axs, DATA):
    for v, c in (("v2", C_V2), ("v3", C_V3)):
        d = scores[(ds, v)]
        fpr, tpr, _ = roc_curve(d.label, d.ens)
        ax.plot(fpr, tpr, color=c, lw=2, label=f"{v}  AUC {numbers[f'{ds}|{v}']['auc']:.3f}")
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax.set_title(ds, fontsize=9.5, color=INK)
    ax.set_xlabel("False-alarm rate (reals flagged)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=7.5, handlelength=1.4)
axs[0].set_ylabel("Fakes caught (rate)")
fig.tight_layout(w_pad=1.2)
fig.savefig(os.path.join(FIG, "fig2_roc.png"))
plt.close(fig)

# ------------------------------------------------------------------ Fig 3: DFDC score distributions
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
bins = np.linspace(0, 1, 26)
for ax, v in zip(axs, ("v2", "v3")):
    d = scores[("DFDC part 5", v)]
    ax.hist(d[d.label == 0].ens, bins=bins, histtype="step", color=C_REAL, lw=2, label="real videos")
    ax.hist(d[d.label == 1].ens, bins=bins, histtype="step", color=C_FAKE, lw=2, label="fake videos")
    t = ENSEMBLE[v]["threshold"]
    ax.axvline(t, color=INK, lw=1.0, ls=(0, (4, 2)))
    ax.text(t + 0.015, 255, f"threshold {t}", fontsize=7.5, color=INK, va="top")
    n = numbers[f"DFDC part 5|{v}"]
    ax.set_title(f"{v}: fakes caught {n['fakes']}, reals passed {n['reals']}", fontsize=9, color=INK)
    ax.set_xlabel("Ensemble P(fake)")
    ax.legend(loc="center right" if v == "v2" else "upper left", fontsize=7.5)
    ax.set_ylim(0, 300)
axs[0].set_ylabel("Videos")
fig.tight_layout(w_pad=1.5)
fig.savefig(os.path.join(FIG, "fig3_dfdc_scores.png"))
plt.close(fig)

# ------------------------------------------------------------------ Fig 4: FF++ fakes caught per method
methods = ["Deepfakes", "FaceSwap", "FaceShifter", "Face2Face", "NeuralTextures"]
fig, ax = plt.subplots(figsize=(6.6, 2.6))
xs = np.arange(len(methods))
for k, (v, c) in enumerate((("v2", C_V2), ("v3", C_V3))):
    by = ffs[f"ensemble_{v}"]["fakes_caught_by_method"]
    vals = [int(by[m].split("/")[0]) for m in methods]
    pos = xs + (k - 0.5) * (w + 0.02)
    ax.bar(pos, vals, w, color=c, label=v, zorder=2)
    for x_, v_ in zip(pos, vals):
        ax.text(x_, v_ + 0.6, str(v_), ha="center", va="bottom", fontsize=8.5, color=INK)
ax.set_xticks(xs, methods)
ax.set_ylim(0, 40)
ax.set_ylabel("Fakes caught (of 40)")
ax.legend(loc="upper right", ncol=2, fontsize=8.5)
ax.grid(axis="x", visible=False)
fig.savefig(os.path.join(FIG, "fig4_ffpp_methods.png"))
plt.close(fig)

json.dump(numbers, open(os.path.join(FIG, "numbers.json"), "w"), indent=1)
for k, v in numbers.items():
    print(f"{k:20s} AUC {v['auc']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}] acc {v['acc']:.3f} fakes {v['fakes']} reals {v['reals']}")
