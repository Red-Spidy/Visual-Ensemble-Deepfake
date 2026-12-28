"""Cross-dataset test on FaceForensics++ C23 (never used to train any model), with the app's own pipeline.

Data: FaceForensics++_C23/ (original/000.mp4 ... ; <method>/<target>_<source>.mp4). On Kaggle: xdxd003/ff-c23.
Design: paired. 200 seeded original videos; for each one, the fake made on the same target video by one
of the 5 FF++ methods (round-robin: 40 each of Deepfakes, Face2Face, FaceSwap, NeuralTextures,
FaceShifter) -> 400 videos. DeepFakeDetection is left out (different actors, no pairing).
Faces are found once per video (ml_pipeline.py: same crop, 100 frames) and scored by every model version
in MODEL_VERSIONS (e.g. "v2,v3"), so versions are compared on identical faces.

    python evaluation/eval_ffpp.py              # resumable, one process (see eval_dfdc.MAX_RSS_GB)
    python evaluation/eval_ffpp.py --summary
Outputs in EVAL_OUT: ffpp_videos.csv, ffpp_summary.json
"""
import argparse, glob, json, os, random, sys, time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_dfdc import PROJ, MODELS, MAX_RSS_GB, rss_gb, auc, at_threshold, boot_ci   # noqa: E402

FFPP = os.environ.get("FFPP_DIR") or os.path.join(PROJ, "FaceForensics++_C23")
OUT = os.environ.get("EVAL_OUT") or os.path.join(PROJ, "evaluation")
VERSIONS = [v for v in os.environ.get("MODEL_VERSIONS", "v2").split(",") if v]
METHODS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FaceShifter")
N_ORIGINAL, SEED = 200, 0
sys.path.insert(0, PROJ)
from ensemble_config import ENSEMBLE, ensemble as _ensemble   # noqa: E402  weights + threshold per version


def selection():
    originals = sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{FFPP}/original/*.mp4"))
    rng = random.Random(SEED)
    rows = []
    for k, o in enumerate(sorted(rng.sample(originals, min(N_ORIGINAL, len(originals))))):
        m = METHODS[k % len(METHODS)]
        fakes = sorted(glob.glob(f"{FFPP}/{m}/{o}_*.mp4"))
        if not fakes:
            continue
        rows.append(dict(video=f"original/{o}.mp4", method="original", label=0, source=o))
        rows.append(dict(video=f"{m}/{os.path.basename(fakes[0])}", method=m, label=1, source=o))
    return pd.DataFrame(rows)


def ensemble(row, v):
    return _ensemble({m: row[f"{m}_{v}"] for m in MODELS}, v)


def thr(v):
    return ENSEMBLE[v]["threshold"]


def run():
    sys.path.insert(0, PROJ)
    import tensorflow as tf
    import ml_pipeline as mp
    models = {v: {m: tf.keras.models.load_model(os.path.join(mp.MODEL_DIR, f"{m}_{v}.keras"), compile=False) for m in MODELS}
              for v in VERSIONS}
    sel = selection()
    csv = os.path.join(OUT, "ffpp_videos.csv")
    done = set(pd.read_csv(csv).video) if os.path.exists(csv) else set()
    todo = sel[~sel.video.isin(done)]
    print(f"FF++: {len(sel)} videos ({(sel.label == 0).sum()} real, {(sel.label == 1).sum()} fake), "
          f"{len(done)} already done, {len(todo)} to go; versions {VERSIONS}", flush=True)
    live = {v: ([], []) for v in VERSIONS}
    t0 = time.time()
    for i, r in enumerate(todo.itertuples(), 1):
        if rss_gb() > MAX_RSS_GB:
            print(f"stopping, process uses {rss_gb():.1f} GB > {MAX_RSS_GB} GB", flush=True)
            sys.exit(3)
        faces = mp.sample_video_faces(os.path.join(FFPP, r.video)) or []
        row = dict(video=r.video, method=r.method, label=r.label, source=r.source, frames=len(faces))
        if faces:
            x = np.stack(faces).astype("float32")
            x224 = tf.image.resize(x, (mp.MODEL_SIZE, mp.MODEL_SIZE)).numpy()
            x128 = tf.image.resize(x, (mp.CAPS_SIZE, mp.CAPS_SIZE)).numpy()
            for v, ms in models.items():
                row[f"mesonet_{v}"] = float(np.mean(mp.run_model(ms["mesonet"], x224 / 255.0)))
                row[f"xception_{v}"] = float(np.mean(mp.run_model(ms["xception"], x224 / 127.5 - 1.0)))
                row[f"capsnet_{v}"] = float(np.mean(mp.run_model(ms["capsnet"], x128 / 255.0)))
        pd.DataFrame([row]).to_csv(csv, mode="a", header=not os.path.exists(csv), index=False)
        parts = []
        for v in VERSIONS:
            if not faces:
                parts.append(f"{v}: no face"); continue
            s = ensemble(row, v); live[v][0].append(r.label); live[v][1].append(s)
            y, sc = np.array(live[v][0]), np.array(live[v][1]); p = sc >= thr(v)
            a = f"{auc(y, sc):.3f}" if len(set(y)) == 2 else "  -  "
            parts.append(f"{v}: {s:.3f} {'right' if (s >= thr(v)) == bool(r.label) else 'WRONG'} "
                         f"(acc {np.mean(p == y):5.1%}, fakes {int(p[y == 1].sum())}/{int((y == 1).sum())}, AUC {a})")
        print(f"[{i:3d}/{len(todo)}] {r.video:34s} {'FAKE' if r.label else 'REAL'} | " + " | ".join(parts), flush=True)
        if i % 20 == 0 or i == len(todo):
            el = time.time() - t0
            print(f"  {i}/{len(todo)} done, {el / i:.1f} s/video, ~{el / i * (len(todo) - i) / 60:.0f} min left, RAM {rss_gb():.2f} GB", flush=True)


def summary():
    df = pd.read_csv(os.path.join(OUT, "ffpp_videos.csv")).drop_duplicates("video")
    ok = df[df.frames > 0].copy()
    res = {"dataset": "FaceForensics++ C23, paired (original + one fake on the same target video)",
           "videos_scored": len(ok), "no_face_found": df[df.frames == 0].video.tolist(), "results": {}}
    vers = [v for v in VERSIONS if f"xception_{v}" in ok]
    print(f"FF++ paired test: {len(ok)} videos ({(ok.label == 0).sum()} real, {(ok.label == 1).sum()} fake); "
          f"single models at 0.5, ensembles at {', '.join(f'{v} {thr(v)}' for v in vers)}")
    res["ensemble"] = {v: ENSEMBLE[v] for v in vers}
    for v in vers:
        ok[f"ensemble_{v}"] = ensemble(ok, v)
        for col in [f"{m}_{v}" for m in MODELS] + [f"ensemble_{v}"]:
            t = thr(v) if col.startswith("ensemble") else 0.5
            r = dict(auc=auc(ok.label, ok[col]), auc_95ci=boot_ci(ok, col), **at_threshold(ok.label, ok[col], t))
            r["fakes_caught_by_method"] = {m: f"{int((g[col] >= t).sum())}/{len(g)}" for m, g in ok[ok.label == 1].groupby("method")}
            res["results"][col] = r
            print(f"{col:14s} AUC {r['auc']:.3f} [{r['auc_95ci'][0]:.3f}, {r['auc_95ci'][1]:.3f}] | acc {r['accuracy']:.3f} "
                  f"| fakes {r['tp']}/{r['tp'] + r['fn']} | reals {r['tn']}/{r['tn'] + r['fp']} | by method {r['fakes_caught_by_method']}")
    json.dump(res, open(os.path.join(OUT, "ffpp_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--summary", action="store_true")
    summary() if ap.parse_args().summary else run()
