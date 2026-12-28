# %% [markdown]
# # Deepfake v3-01 – DFDC face frames for multi-dataset training (people overlap removed)
#
# Phase 1 v2 was trained on Celeb-DF only and does not transfer to DFDC: on DFDC part 5 its ensemble
# has AUC 0.681 and catches 0 of 328 fakes at 0.5. v3 adds DFDC to the training data. This notebook
# makes the DFDC face frames.
#
# | Use | DFDC part | Videos |
# |---|---|---|
# | train | 4, 6, 7 | every real clip + 2 fakes made from it (seeded) |
# | validation (early stopping, thresholds) | 8 | every real clip + 1 fake made from it |
# | **test (untouched)** | **5** | the same 656 paired videos as the v2 test (run separately with the app pipeline) |
#
# - **People overlap:** DFDC actors can appear in more than one part. Each selected train/val clip,
#   real or fake, gets an ArcFace embedding (mean of 3 frames). A real clip and all fakes made from it
#   are dropped together if any of them matches a part-5 real clip at cosine > 0.4.
# - **Face crop:** identical to the web app (`ml_pipeline.py`), and so to the Celeb-DF training frames:
#   InsightFace buffalo_l, largest face, tight box, retry on a 25 % black border, 256x256 JPEG q95.
# - **Frames:** evenly spaced. Train: 32 per real clip and 16 per fake (2 fakes per real, so both
#   classes have the same frame count). Validation: 16 per clip.
#
# Output: `dfdc_faces_train.tar`, `dfdc_faces_val.tar` (JPEGs), `dfdc_faces_index.csv`, `identity_check.json`.

# %%
import os, sys, glob, json, random, subprocess, tarfile, io, time
import numpy as np
import pandas as pd

subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "onnxruntime", "onnxruntime-gpu"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime-gpu==1.22.0", "insightface"], check=False)
import cv2, onnxruntime, psutil
from insightface.app import FaceAnalysis
print("onnxruntime", onnxruntime.__version__, "| providers:", onnxruntime.get_available_providers())

SMOKE = False   # build.py --smoke sets this to True: 3 real clips per part
SEED = 42
TRAIN_PARTS, VAL_PART, TEST_PART = (4, 6, 7), 8, 5
FAKES_PER_REAL = {"train": 2, "val": 1}
FRAMES = {("train", 0): 32, ("train", 1): 16, ("val", 0): 16, ("val", 1): 16}
STORED_SIZE, JPEG_QUALITY, FALLBACK_PAD = 256, 95, 0.25
ID_THRESHOLD = 0.4
OUT = "/kaggle/working"

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    sorted(glob.glob("/kaggle/input/**/part5/dfdc_train_part_5/newmeta.json", recursive=True))[0])))
part_dir = lambda p: f"{ROOT}/part{p}/dfdc_train_part_{p}"
meta = {p: json.load(open(f"{part_dir(p)}/newmeta.json")) for p in (*TRAIN_PARTS, VAL_PART, TEST_PART)}
for p, m in meta.items():
    print(f"part {p}: {len(m)} real clips, {sum(len(v) for v in m.values())} fakes")
rss = lambda: psutil.Process().memory_info().rss / 2**30

# %%
# ----------------------------------------------------------------------------- selection
rng = random.Random(SEED)
rows = []
for split, parts in (("train", TRAIN_PARTS), ("val", (VAL_PART,))):
    for p in parts:
        reals = sorted(meta[p])
        if SMOKE:
            reals = reals[:3]
        for real in reals:
            rows.append(dict(split=split, part=p, video=real, label=0, source=real))
            for fake in rng.sample(sorted(meta[p][real]), min(FAKES_PER_REAL[split], len(meta[p][real]))):
                rows.append(dict(split=split, part=p, video=fake, label=1, source=real))
sel = pd.DataFrame(rows)
sel["path"] = [f"{part_dir(p)}/{v}" for p, v in zip(sel.part, sel.video)]
test_reals = sorted(meta[TEST_PART])[:10] if SMOKE else sorted(meta[TEST_PART])
print(sel.groupby(["split", "label"]).size().rename({0: "real", 1: "fake"}, level=1))

# %%
# ----------------------------------------------------------------------------- face crop (= ml_pipeline.py) and ArcFace
det = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"]); det.prepare(ctx_id=0, det_size=(640, 640))
rec = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"]); rec.prepare(ctx_id=0, det_size=(640, 640))


def largest_face(app, frame):
    faces, pad = app.get(frame), 0
    if len(faces) == 0:
        h, w = frame.shape[:2]
        pad = int(FALLBACK_PAD * max(h, w))
        faces = app.get(cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0))
        if len(faces) == 0:
            return None, None
    f = max(faces, key=lambda f: f.bbox[2] - f.bbox[0])
    return [int(v) - pad for v in f.bbox], f


def crop_jpeg(frame, box):
    x1, y1, x2, y2 = box
    x1, y1 = max(0, x1), max(0, y1)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    ok, buf = cv2.imencode(".jpg", cv2.resize(crop, (STORED_SIZE, STORED_SIZE)), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return buf.tobytes() if ok else None


def read_frames(path, idx):
    """The frames at the given indices (sorted), read in one pass."""
    want, out, cap, i = set(int(j) for j in idx), {}, cv2.VideoCapture(path), 0
    while len(out) < len(want):
        ok, fr = cap.read()
        if not ok:
            break
        if i in want:
            out[i] = fr
        i += 1
    cap.release()
    return [out[j] for j in sorted(out)]


def n_frames(path):
    cap = cv2.VideoCapture(path); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    return n


def clip_embedding(path):
    """Mean L2-normalised ArcFace embedding of the largest face at 25 / 50 / 75 % of the clip."""
    n = n_frames(path)
    embs = []
    for fr in read_frames(path, [int(n * q) for q in (0.25, 0.5, 0.75)]):
        _, f = largest_face(rec, fr)
        if f is not None:
            embs.append(f.normed_embedding)
    if not embs:
        return None
    e = np.mean(embs, 0)
    return (e / np.linalg.norm(e)).astype(np.float32)

# %%
# ----------------------------------------------------------------------------- people overlap with the test part
t0 = time.time()
E_test = [clip_embedding(f"{part_dir(TEST_PART)}/{v}") for v in test_reals]
E_test = np.stack([e for e in E_test if e is not None])
E_sel, ok = np.zeros((len(sel), 512), np.float32), np.zeros(len(sel), bool)
for i, p in enumerate(sel.path):
    e = clip_embedding(p)
    if e is not None:
        E_sel[i], ok[i] = e, True
    if (i + 1) % 500 == 0:
        print(f"embeddings {i + 1}/{len(sel)} | {(time.time() - t0) / 60:.1f} min | RAM {rss():.1f} GB", flush=True)
sel["max_cos_to_test"] = np.where(ok, (E_sel @ E_test.T).max(1), np.nan)
grp_max = sel.groupby("source").max_cos_to_test.max()
report = {"test_real_clips_embedded": int(len(E_test)), "selected_clips_without_face": int((~ok).sum()),
          "threshold": ID_THRESHOLD,
          "source_groups": {s: int(sel[sel.split == s].source.nunique()) for s in ("train", "val")},
          "groups_dropped_at": {str(t): {s: int((grp_max[sel[sel.split == s].source.unique()] > t).sum())
                                         for s in ("train", "val")} for t in (0.3, 0.4, 0.5, 0.6)},
          # reference values: same clip at different frames vs a real clip and a fake made from it
          "median_cos_real_vs_own_fakes": float(np.nanmedian([
              E_sel[i] @ E_sel[j] for s, g in sel.groupby("source") for i in g.index[g.label == 0] for j in g.index[g.label == 1]
              if ok[i] and ok[j]])),
          "median_max_cos_selected_to_test": float(np.nanmedian(sel.max_cos_to_test))}
drop = set(grp_max[grp_max > ID_THRESHOLD].index)
sel["dropped_same_person_as_test"] = sel.source.isin(drop)
print("Identity check:", json.dumps(report, indent=1))
json.dump(report, open(f"{OUT}/identity_check.json", "w"), indent=1)
np.save(f"{OUT}/arcface_test_part5_reals.npy", E_test)
keep = sel[~sel.dropped_same_person_as_test].reset_index(drop=True)
print(keep.groupby(["split", "label"]).size().rename({0: "real", 1: "fake"}, level=1))

# %%
# ----------------------------------------------------------------------------- face frames -> tar
index, t0 = [], time.time()
tars = {s: tarfile.open(f"{OUT}/dfdc_faces_{s}.tar", "w") for s in ("train", "val")}
for i, v in enumerate(keep.itertuples()):
    n = n_frames(v.path); k = FRAMES[(v.split, v.label)]
    idx = np.unique(np.linspace(0, max(n - 1, 0), k).round().astype(int))
    for j, fr in zip(idx, read_frames(v.path, idx)):
        box, _ = largest_face(det, fr)
        if box is None:
            continue
        jpg = crop_jpeg(fr, box)
        if jpg is None:
            continue
        name = f"{v.split}/{v.video[:-4]}_p{v.part}_f{j:03d}.jpg"
        ti = tarfile.TarInfo(name); ti.size = len(jpg)
        tars[v.split].addfile(ti, io.BytesIO(jpg))
        index.append(dict(file=name, video=f"p{v.part}_{v.video[:-4]}", label=v.label, part=v.part,
                          source=f"p{v.part}_{v.source[:-4]}", split=v.split, frame=int(j)))
    if (i + 1) % 200 == 0 or i + 1 == len(keep):
        el = time.time() - t0
        print(f"clips {i + 1}/{len(keep)} | {len(index)} faces | {el / (i + 1):.2f} s/clip | "
              f"~{el / (i + 1) * (len(keep) - i - 1) / 60:.0f} min left | RAM {rss():.1f} GB", flush=True)
for t in tars.values():
    t.close()
idx_df = pd.DataFrame(index)
idx_df.to_csv(f"{OUT}/dfdc_faces_index.csv", index=False)
print(idx_df.groupby(["split", "label"]).agg(clips=("video", "nunique"), frames=("file", "size")))
print("Saved:", {f: f"{os.path.getsize(f'{OUT}/{f}') / 2**20:.0f} MB" for f in sorted(os.listdir(OUT)) if not f.startswith("__")})
