"""Training curves of the v3 fine-tuning runs (train: Celeb-DF + DFDC parts 4/6/7; validation: Celeb-DF val + DFDC part 8).

Reads kaggle_p1v3/results/<model>_v3_metrics.json and writes reports/fig/fig5_v3_training_curves.png.
The v2 curves are saved by the v2 notebooks: kaggle_v2/<model>/<model>_training.png.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = [("xception", "XceptionNet"), ("mesonet", "MesoNet"), ("capsnet", "CapsNet")]
METRICS = [("auc", "AUC"), ("acc", "Accuracy"), ("loss", "Loss")]
TRAIN, VAL = "#257de0", "#f47230"

fig, axes = plt.subplots(len(MODELS), len(METRICS), figsize=(11, 8.2), sharex="row")
for r, (m, name) in enumerate(MODELS):
    h = json.load(open(os.path.join(P, "kaggle_p1v3", "results", f"{m}_v3_metrics.json")))["history"]
    ep = list(range(1, len(h["loss"]) + 1))
    for c, (k, label) in enumerate(METRICS):
        ax = axes[r, c]
        ax.plot(ep, h[k], color=TRAIN, lw=2, marker="o", ms=5, label="train (frames)")
        ax.plot(ep, h[f"val_{k}"], color=VAL, lw=2, marker="o", ms=5, label="validation (Celeb-DF val + DFDC part 8 frames)")
        ax.set_xticks(ep)
        ax.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if r == 0:
            ax.set_title(label, fontsize=11)
        if c == 0:
            ax.set_ylabel(name, fontsize=11)
        if r == len(MODELS) - 1:
            ax.set_xlabel("epoch")
h_, l_ = axes[0, 0].get_legend_handles_labels()
fig.legend(h_, l_, frameon=False, fontsize=9.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.955))
fig.suptitle("v3 fine-tuning: training vs validation per epoch (best validation epoch restored)", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.93))
out = os.path.join(P, "reports", "fig", "fig5_v3_training_curves.png")
fig.savefig(out, dpi=150)
print("wrote", out)
