"""Collects the evaluation results shown on the app's Results page.

Every number comes from a file produced by a Kaggle run (copied into the project). Missing files are
skipped, so new results (FF++, v3) appear as soon as their files are copied in.
  v2 Celeb-DF test  kaggle_v2/<model>/<model>_test_videos.csv
  v2 DFDC part 5    evaluation/kaggle_dfdc_result/dfdc_summary.json
  v3 DFDC part 5    evaluation/kaggle_dfdc_result_v3/dfdc_summary.json
  FF++ (v2 and v3)  evaluation/kaggle_ffpp_result/ffpp_summary.json
  v3 Celeb-DF test  kaggle_p1v3/results/<model>_v3_celebdf_test_videos.csv
  own phone videos  kaggle_v2/whatsapp_real_check.csv (real only; v2)
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ensemble_config import ENSEMBLE, ensemble

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = ("xception", "capsnet", "mesonet")
NAMES = {"ensemble": "Ensemble (app)", "xception": "XceptionNet", "capsnet": "CapsNet", "mesonet": "MesoNet"}


def _p(*a):
    return os.path.join(HERE, *a)


def _row(y, s, thr=0.5):
    y, s = np.asarray(y), np.asarray(s)
    p = s >= thr
    return dict(auc=float(roc_auc_score(y, s)), accuracy=float(np.mean(p == y)),
                fakes=f"{int(p[y == 1].sum())}/{int((y == 1).sum())}", reals=f"{int((~p[y == 0]).sum())}/{int((y == 0).sum())}",
                fake_rate=float(p[y == 1].mean()), real_rate=float((~p[y == 0]).mean()))


def _from_video_csvs(pattern, version):
    """Per-model video CSVs (video, label, score) -> rows for each model (at 0.5) and the version's ensemble."""
    dfs = {}
    for m in MODELS:
        f = _p(*pattern.format(m=m).split("/"))
        if os.path.exists(f):
            dfs[m] = pd.read_csv(f, dtype={"video": str})[["video", "label", "score"]].rename(columns={"score": m})
    if not dfs:
        return None
    rows = {m: _row(d.label, d[m]) for m, d in dfs.items()}
    if len(dfs) == 3:
        d = dfs["xception"].merge(dfs["capsnet"], on=["video", "label"]).merge(dfs["mesonet"], on=["video", "label"])
        rows["ensemble"] = _row(d.label, ensemble(d, version), ENSEMBLE[version]["threshold"])
        rows["_n"] = f"{(d.label == 0).sum()} real + {(d.label == 1).sum()} fake videos"
    return rows


def _from_summary(path, key=lambda m: m):
    f = _p(*path.split("/"))
    if not os.path.exists(f):
        return None
    d = json.load(open(f))
    rows = {}
    for m in ("ensemble",) + MODELS:
        r = d["results"].get(key(m))
        if r:
            rows[m] = dict(auc=r["auc"], accuracy=r["accuracy"], fakes=f"{r['tp']}/{r['tp'] + r['fn']}",
                           reals=f"{r['tn']}/{r['tn'] + r['fp']}", fake_rate=r["tp"] / max(r["tp"] + r["fn"], 1),
                           real_rate=r["tn"] / max(r["tn"] + r["fp"], 1), ci=r.get("auc_95ci"))
    if not rows:
        return None
    n = d.get("videos_scored")
    rows["_n"] = f"{n} videos" if n else ""
    return rows


def collect():
    """[(dataset title, note, {version: rows})] in display order."""
    out = []
    out.append(("Celeb-DF test (people never seen in training)", "Same-dataset test: 3 held-out celebrities + YouTube reals.",
                {"v2": _from_video_csvs("kaggle_v2/{m}/{m}_test_videos.csv", "v2"),
                 "v3": _from_video_csvs("kaggle_p1v3/results/{m}_v3_celebdf_test_videos.csv", "v3")}))
    out.append(("DFDC part 5 (paired real + fake)", "Cross-dataset test. v2 never saw DFDC; v3 trained on parts 4/6/7 with "
                "part-5 people removed.",
                {"v2": _from_summary("evaluation/kaggle_dfdc_result/dfdc_summary.json"),
                 "v3": _from_summary("evaluation/kaggle_dfdc_result_v3/dfdc_summary.json")}))
    out.append(("FaceForensics++ C23 (paired, 5 methods)", "Never used for training by any version.",
                {v: _from_summary("evaluation/kaggle_ffpp_result/ffpp_summary.json", key=lambda m, v=v: f"{m}_{v}") for v in ("v2", "v3")}))
    return [(t, n, {v: r for v, r in rows.items() if r}) for t, n, rows in out]


def phone_check():
    f = _p("kaggle_v2", "whatsapp_real_check.csv")
    if not os.path.exists(f):
        return None
    d = pd.read_csv(f)
    return dict(n=len(d), passed=int((d.verdict == "Real").sum()), max_score=float(d.ensemble.max()))


if __name__ == "__main__":
    for t, n, rows in collect():
        print(t)
        for v, r in rows.items():
            print(" ", v, r.get("_n"), {m: (round(x["auc"], 3), x["fakes"], x["reals"]) for m, x in r.items() if not m.startswith("_")})
    print(phone_check())
