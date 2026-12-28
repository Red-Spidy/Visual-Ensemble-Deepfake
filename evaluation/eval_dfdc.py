"""Cross-dataset test of the v2 models on DFDC (a dataset never used to train them).

Data: dfdc_train_part_5/ (DFDC face-cropped clips, 300 frames each) and its newmeta.json, which maps
each of the 328 real videos to the fakes made from it (1,600 fakes).

Design: paired. Every real video plus ONE fake made from it (chosen with a fixed seed), so both
classes contain the same people and backgrounds: 328 real + 328 fake = 656 videos.
Each video goes through the app's own pipeline (ml_pipeline.py): same face crop, 100 frames,
same preprocessing, mean frame score per model, ensemble weights and threshold of the model version (ensemble_config.py).

Usage (from the project folder, with /opt/anaconda3/bin/python):
    python evaluation/eval_dfdc.py                          # one process only (see MAX_RSS_GB); resumable
    python evaluation/eval_dfdc.py --summary                # metrics once all shards finished
Outputs in evaluation/: dfdc_videos_shard*.csv, dfdc_frames_shard*.csv, dfdc_summary.json
"""
import argparse, glob, json, os, random, sys, time

import numpy as np
import pandas as pd

# Folders can be set from outside (the Kaggle notebook kaggle_dfdc/ sets all three).
PROJ = os.environ.get("PROJ_DIR") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # has ml_pipeline.py
DFDC = os.environ.get("DFDC_DIR") or os.path.join(PROJ, "dfdc_train_part_5")
OUT = os.environ.get("EVAL_OUT") or os.path.join(PROJ, "evaluation")
SEED = 0
MODELS = ("mesonet", "xception", "capsnet")
# Run ONE shard at a time on the 24 GB Mac. On 2026-12-19 three parallel shards grew to ~85 GB and
# froze it: onnxruntime 1.24.4 (InsightFace's detector) leaked ~25 MB per new frame. 1.22.1 does not.
MAX_RSS_GB = 8


def rss_gb():
    import psutil
    return psutil.Process().memory_info().rss / 2**30


def selection():
    meta = json.load(open(os.path.join(DFDC, "newmeta.json")))
    rng = random.Random(SEED)
    rows = []
    for real in sorted(meta):
        fake = rng.choice(sorted(meta[real]))
        rows.append(dict(video=real, label=0, source=real))
        rows.append(dict(video=fake, label=1, source=real))
    return pd.DataFrame(rows)


_live = {"y": [], "s": []}


def live_line(i, n, r, row, mp):
    """One line per video: ensemble score, verdict, right/wrong, and the running totals of this run."""
    name, truth = r.video, ("FAKE" if r.label else "REAL")
    if not row["frames"]:
        print(f"[{i:3d}/{n}] {name:24s} {truth}  no face found (skipped)", flush=True)
        return
    s = float(mp.ensemble_score({m: row[m] for m in MODELS}))
    _live["y"].append(r.label); _live["s"].append(s)
    y, sc = np.array(_live["y"]), np.array(_live["s"])
    pred = sc >= mp.CLASSIFICATION_THRESHOLD
    ok = "right" if (s >= mp.CLASSIFICATION_THRESHOLD) == bool(r.label) else "WRONG"
    run_auc = f"{auc(y, sc):.3f}" if len(set(y)) == 2 else "  –  "
    print(f"[{i:3d}/{n}] {name:24s} {truth}  score {s:.3f} -> {'Fake' if s >= mp.CLASSIFICATION_THRESHOLD else 'Real'} {ok}"
          f" | so far: acc {np.mean(pred == y):6.1%}  fakes caught {int(pred[y == 1].sum())}/{int((y == 1).sum())}"
          f"  reals passed {int((~pred[y == 0]).sum())}/{int((y == 0).sum())}  AUC {run_auc}", flush=True)


def run(shard, shards):
    sys.path.insert(0, PROJ)
    import ml_pipeline as mp

    sel = selection()
    sel = sel[np.arange(len(sel)) % shards == shard]
    vid_csv = os.path.join(OUT, f"dfdc_videos_shard{shard}.csv")
    frm_csv = os.path.join(OUT, f"dfdc_frames_shard{shard}.csv")
    # videos finished in ANY shard file count as done (earlier runs used 3 shards)
    done = set().union(*[set(pd.read_csv(p).video) for p in glob.glob(os.path.join(OUT, "dfdc_videos_shard*.csv"))])
    done &= set(sel.video)
    todo = sel[~sel.video.isin(done)]
    print(f"shard {shard}/{shards}: {len(sel)} videos, {len(done)} already done, {len(todo)} to go", flush=True)

    t0 = time.time()
    for i, r in enumerate(todo.itertuples(), 1):
        gb = rss_gb()
        if gb > MAX_RSS_GB:   # results so far are saved; rerunning resumes from here
            print(f"shard {shard}: stopping, process uses {gb:.1f} GB > {MAX_RSS_GB} GB", flush=True)
            sys.exit(3)
        faces = mp.sample_video_faces(os.path.join(DFDC, r.video)) or []
        row = dict(video=r.video, label=r.label, source=r.source, frames=len(faces))
        if faces:
            s = mp.predict_faces(faces)
            for m in MODELS:
                row[m] = float(np.mean(s[m]))
            pd.DataFrame({"video": r.video, "label": r.label, "frame": range(len(faces)),
                          **{m: s[m] for m in MODELS}}).to_csv(
                frm_csv, mode="a", header=not os.path.exists(frm_csv), index=False)
        pd.DataFrame([row]).to_csv(vid_csv, mode="a", header=not os.path.exists(vid_csv), index=False)
        live_line(i, len(todo), r, row, mp)
        if i % 10 == 0 or i == len(todo):
            el = time.time() - t0
            print(f"shard {shard}: {i}/{len(todo)} done, {el / i:.1f} s/video, ~{el / i * (len(todo) - i) / 60:.0f} min left, RAM {rss_gb():.2f} GB",
                  flush=True)


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def at_threshold(y, s, thr):
    y, p = np.asarray(y), np.asarray(s) >= thr
    tpr, tnr = p[y == 1].mean(), (~p[y == 0]).mean()
    return dict(threshold=thr, accuracy=float((p == y).mean()), balanced_accuracy=float((tpr + tnr) / 2),
                fakes_caught=float(tpr), reals_passed=float(tnr),
                tp=int(p[y == 1].sum()), fn=int((~p[y == 1]).sum()), tn=int((~p[y == 0]).sum()), fp=int(p[y == 0].sum()))


def boot_ci(df, col, n=2000, seed=SEED):
    """95 % CI of the AUC, resampling whole real/fake pairs (cluster bootstrap by source video)."""
    rng = np.random.default_rng(seed)
    groups = {k: g for k, g in df.groupby("source")}
    keys = np.array(list(groups))
    vals = []
    for _ in range(n):
        b = pd.concat([groups[k] for k in rng.choice(keys, len(keys))])
        if b.label.nunique() == 2:
            vals.append(auc(b.label, b[col]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def summary():
    sys.path.insert(0, PROJ)
    parts = sorted(glob.glob(os.path.join(OUT, "dfdc_videos_shard*.csv")))
    df = pd.concat([pd.read_csv(p) for p in parts]).drop_duplicates("video")
    sel = selection()
    missing = set(sel.video) - set(df.video)
    no_face = df[df.frames == 0]
    ok = df[df.frames > 0].copy()
    from ensemble_config import ENSEMBLE, DEFAULT_VERSION, ensemble
    ver = os.environ.get("DEEPFAKE_MODEL_VERSION", DEFAULT_VERSION)   # same rule as ml_pipeline.MODEL_VERSION
    thr_of = {"ensemble": ENSEMBLE[ver]["threshold"]}
    ok["ensemble"] = ensemble(ok, ver)
    if ver == "v2":   # the minor-project paper's weights, kept for comparison
        ok["ensemble_old_weights"] = 0.45 * ok.xception + 0.30 * ok.capsnet + 0.20 * ok.mesonet   # sums to 0.95
        thr_of["ensemble_old_weights"] = 0.46

    res = {"dataset": "DFDC part 5 (face-cropped clips), paired: each real video + one fake made from it",
           "model_version": ver, "ensemble": ENSEMBLE[ver],
           "videos_selected": len(sel), "videos_scored": len(ok), "not_run_yet": len(missing),
           "no_face_found": no_face.video.tolist(),
           "real": int((ok.label == 0).sum()), "fake": int((ok.label == 1).sum()), "results": {}}
    for col in MODELS + tuple(thr_of):
        thr = thr_of.get(col, 0.5)
        res["results"][col] = dict(auc=auc(ok.label, ok[col]), auc_95ci=boot_ci(ok, col),
                                   **at_threshold(ok.label, ok[col], thr),
                                   mean_score_real=float(ok[ok.label == 0][col].mean()),
                                   mean_score_fake=float(ok[ok.label == 1][col].mean()))
    json.dump(res, open(os.path.join(OUT, "dfdc_summary.json"), "w"), indent=1)

    print(f"DFDC paired test: {len(ok)} videos scored ({res['real']} real, {res['fake']} fake); "
          f"no face: {len(no_face)}; not run yet: {len(missing)}")
    print(f"{'model':22s} {'AUC':>6s} {'95% CI':>15s} {'acc':>6s} {'bal acc':>8s} {'fakes caught':>13s} {'reals passed':>13s}  mean P(fake) real/fake")
    for col, r in res["results"].items():
        print(f"{col:22s} {r['auc']:6.3f} [{r['auc_95ci'][0]:.3f}, {r['auc_95ci'][1]:.3f}] {r['accuracy']:6.3f} "
              f"{r['balanced_accuracy']:8.3f} {r['tp']:5d}/{r['tp'] + r['fn']:<4d}    {r['tn']:5d}/{r['tn'] + r['fp']:<4d}"
              f"    {r['mean_score_real']:.3f} / {r['mean_score_fake']:.3f}")
    print(f"(model version {ver}; single models at 0.5; ensemble {ENSEMBLE[ver]['weights']} at {ENSEMBLE[ver]['threshold']}"
          + ("; old weights 0.45/0.30/0.20 at 0.46 as in the minor-project paper)" if ver == "v2" else ")"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    summary() if a.summary else run(a.shard, a.shards)
