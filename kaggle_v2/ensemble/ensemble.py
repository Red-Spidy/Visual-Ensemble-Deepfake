# %% [markdown]
# # Deepfake v2 – Ensemble of MesoNet, XceptionNet and CapsNet (honest numbers)
#
# Reads the per-video score CSVs written by the three v2 training notebooks (attached as inputs),
# so nothing is re-trained here. All scores are the probability of FAKE, computed on people who were
# never seen in training.
#
# - Weights and threshold are chosen on the **validation** people only, then applied once to the
#   **test** people.
# - The minor-project setting (XceptionNet 0.45, CapsNet 0.30, MesoNet 0.20, threshold 0.46) is
#   reported on the same test people for comparison.
# - No score is replaced or perturbed; the "noise anchoring" in the old demo pipeline is gone.
#
# **Run order:** the three training notebooks must have finished once; then run this notebook
# (Kaggle re-attaches their latest outputs automatically).

# %%
import os, glob, json, itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score, confusion_matrix

MODELS = ["mesonet", "xception", "capsnet"]
OLD_WEIGHTS = {"xception": 0.45, "capsnet": 0.30, "mesonet": 0.20}
OLD_THRESHOLD = 0.46
OUT_DIR = "/kaggle/working" if os.path.exists("/kaggle/input") else os.environ.get("OUT_DIR", "out")
SEARCH_ROOTS = ["/kaggle/input"] + [p for p in os.environ.get("SCORE_DIRS", "").split(":") if p]
os.makedirs(OUT_DIR, exist_ok=True)


def find_csv(name, split):
    for root in SEARCH_ROOTS:
        hits = glob.glob(f"{root}/**/{name}_{split}_videos.csv", recursive=True)
        if hits:
            return hits[0]
    return None


missing = [(m, s) for m in MODELS for s in ("val", "test") if find_csv(m, s) is None]
READY = not missing
if not READY:
    print("Score files not found yet:", missing)
    print("Run the three v2 training notebooks first, then run this notebook again.")

# %%
def load_split(split):
    tables = []
    for m in MODELS:
        t = pd.read_csv(find_csv(m, split))[["video", "label", "score"]].rename(columns={"score": m})
        tables.append(t)
    df = tables[0]
    for t in tables[1:]:
        df = df.merge(t, on=["video", "label"], how="inner")
    return df


def combine(df, w):
    return sum(w[m] * df[m] for m in MODELS)


def best_threshold(labels, scores):
    cands = np.unique(np.round(scores, 3))
    accs = [balanced_accuracy_score(labels, scores >= t) for t in cands]
    return float(cands[int(np.argmax(accs))])


def metrics(labels, scores, thr):
    pred = (scores >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    return dict(auc=float(roc_auc_score(labels, scores)), accuracy=float(accuracy_score(labels, pred)),
                balanced_accuracy=float(balanced_accuracy_score(labels, pred)), threshold=float(thr),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def evaluate_all(val, test):
    rows = []
    # single models, threshold chosen on val
    for m in MODELS:
        r = metrics(test.label, test[m], best_threshold(val.label, val[m])); r.update(setting=m, weights={m: 1.0}); rows.append(r)
    # weight search on validation (video-level AUC), threshold on validation
    grid = [w for w in itertools.product(np.round(np.arange(0, 1.0001, 0.05), 2), repeat=3) if abs(sum(w) - 1) < 1e-6]
    val_auc, best_w = max(((roc_auc_score(val.label, combine(val, dict(zip(MODELS, w)))), dict(zip(MODELS, w))) for w in grid),
                          key=lambda x: x[0])
    thr = best_threshold(val.label, combine(val, best_w))
    r = metrics(test.label, combine(test, best_w), thr); r.update(setting="ensemble (weights + threshold tuned on val)", weights=best_w); rows.append(r)
    print(f"Best validation weights {best_w} (val video AUC {val_auc:.3f}), threshold {thr:.3f}")
    # equal weights
    eq = {m: round(1 / 3, 4) for m in MODELS}
    r = metrics(test.label, combine(test, eq), best_threshold(val.label, combine(val, eq))); r.update(setting="ensemble (equal weights)", weights=eq); rows.append(r)
    # the minor-project setting on the same test people
    r = metrics(test.label, combine(test, OLD_WEIGHTS), OLD_THRESHOLD); r.update(setting="minor-project weights 0.45/0.30/0.20 @ 0.46", weights=OLD_WEIGHTS); rows.append(r)
    return pd.DataFrame(rows)[["setting", "auc", "accuracy", "balanced_accuracy", "threshold", "tn", "fp", "fn", "tp", "weights"]], best_w, thr, val_auc

# %%
if READY:
    val, test = load_split("val"), load_split("test")
    print(f"val: {len(val)} videos ({int(val.label.sum())} fake) | test: {len(test)} videos ({int(test.label.sum())} fake)")
    results, best_w, thr, val_auc = evaluate_all(val, test)
    pd.set_option("display.width", 200)
    print("\n===== TEST people (never seen in training), one score per video =====")
    print(results.drop(columns="weights").round(3).to_string(index=False))
    results.to_csv(f"{OUT_DIR}/ensemble_results.csv", index=False)
    json.dump({"weights": best_w, "threshold": thr, "score_means": "probability of FAKE", "models": MODELS,
               "val_video_auc": val_auc, "test": results.iloc[3].drop("weights").to_dict()},
              open(f"{OUT_DIR}/ensemble_config.json", "w"), indent=1)

# %%
if READY:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    lab = results.setting.str.replace("ensemble ", "ens.\n").str.replace("minor-project weights ", "old\n")
    ax[0].bar(lab, results.auc, color="#4472C4"); ax[0].set_ylim(0.4, 1); ax[0].set_title("Video-level AUC on unseen people (test)")
    ax[1].bar(lab, results.balanced_accuracy, color="#2F5597"); ax[1].set_ylim(0.4, 1); ax[1].set_title("Balanced accuracy (test)")
    for a in ax:
        a.tick_params(axis="x", labelsize=8)
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/ensemble_test.png", dpi=120); plt.show()

    # Agreement between the models: if all three are near-identical, the ensemble adds nothing.
    print("Correlation of per-video scores on test:")
    print(test[MODELS].corr().round(3))
