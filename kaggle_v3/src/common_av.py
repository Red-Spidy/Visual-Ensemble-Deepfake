# %% [markdown]
# ## Shared setup (identical in every AV notebook)
#
# - **Data:** LAV-DF official splits (people never shared between train, dev and test). The trial is
#   a seeded, class-balanced subset: 300 / 100 / 100 videos per class for train / dev / test. The
#   classes are real, face fake only, voice fake only, and both fake.
# - **Windows:** 0.32 s long, every 0.16 s (8 video frames at 25 fps, 16 Wav2Vec2 steps). A window
#   is labelled fake for a modality when that modality was modified and the window overlaps a fake
#   period by at least half of min(window, fake period). It is labelled real when it doesn't touch
#   any fake period. Anything in between is ignored in training (label -1).
# - **Face crop:** the same as the web app (`ml_pipeline.py`). InsightFace buffalo_l, largest face,
#   tight box, with a retry on a 25 % black border if nothing is found. Stored as 256x256 JPEG q95
#   and read back with `tf.io.decode_jpeg`, exactly like the Celeb-DF training frames.

# %%
import os, re, sys, glob, json, math, time, random, subprocess
import numpy as np
import pandas as pd

SMOKE = False   # build.py --smoke sets this to True: 3 videos per class and split, 1 epoch
SMOKE = SMOKE or os.environ.get("SMOKE") == "1"
SEED = 42
random.seed(SEED); np.random.seed(SEED)
ON_KAGGLE = os.path.exists("/kaggle/input")
OUT_DIR = "/kaggle/working" if ON_KAGGLE else os.environ.get("OUT_DIR", "out")
TMP_DIR = "/kaggle/temp" if ON_KAGGLE else os.path.join(OUT_DIR, "tmp")
os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(TMP_DIR, exist_ok=True)


def first_existing(*cands):
    for c in cands:
        if c and os.path.exists(c):
            return c
    return cands[0]


LAVDF_DIR = first_existing("/kaggle/input/datasets/elin75/localized-audio-visual-deepfake-dataset-lav-df/LAV-DF",
                           "/kaggle/input/localized-audio-visual-deepfake-dataset-lav-df/LAV-DF",
                           os.environ.get("LAVDF_DIR", ""))
FAV_DIR = first_existing("/kaggle/input/datasets/shreyaty08/fakeavceleb/FakeAVCeleb_v1.2/FakeAVCeleb_v1.2",
                         "/kaggle/input/fakeavceleb/FakeAVCeleb_v1.2/FakeAVCeleb_v1.2",
                         os.environ.get("FAV_DIR", ""))
BIG_DIRS = {"LAV-DF", "FakeAVCeleb_v1.2", "train", "dev", "test", "real_vs_fake"}


def find_input(name):
    """Path of a file from an attached notebook's output (walks /kaggle/input, skipping video folders)."""
    roots = ["/kaggle/input"] + [p for p in os.environ.get("INPUT_DIRS", "").split(":") if p]
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in BIG_DIRS]
            if name in filenames:
                return os.path.join(dirpath, name)
    raise FileNotFoundError(f"{name} not found in attached inputs")


def pip_install(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=False)


def setup_insightface():
    """InsightFace on onnxruntime-gpu 1.22. Kaggle ships the CPU-only onnxruntime, which wins over an
    onnxruntime-gpu installed next to it (AV-02 trial ran on CPU), so both are removed first.
    1.22 also avoids onnxruntime 1.24.4, which leaked memory on every new frame on macOS."""
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "onnxruntime", "onnxruntime-gpu"], check=False)
    pip_install("onnxruntime-gpu==1.22.0", "insightface")
    import onnxruntime
    print("onnxruntime", onnxruntime.__version__, "| providers:", onnxruntime.get_available_providers())


def rss_gb():
    import psutil
    return psutil.Process().memory_info().rss / 2**30


print("LAV-DF:", LAVDF_DIR, "| FakeAVCeleb:", FAV_DIR, "| out:", OUT_DIR, "| smoke:", SMOKE)

# %%
# ----------------------------------------------------------------------------- trial set and windows
FPS, SR = 25, 16000
WIN, STEP = 0.32, 0.16
FRAMES_PER_WIN = int(round(WIN * FPS))          # 8
CLASSES = ["real", "face", "voice", "both"]
N_PER_CLASS = {"train": 300, "dev": 100, "test": 100}
FACE_FAKE = {"real": 0, "face": 1, "voice": 0, "both": 1}
VOICE_FAKE = {"real": 0, "face": 0, "voice": 1, "both": 1}


def video_class(modify_video, modify_audio):
    return {(False, False): "real", (True, False): "face", (False, True): "voice", (True, True): "both"}[
        (bool(modify_video), bool(modify_audio))]


def load_metadata():
    meta = pd.DataFrame(json.load(open(f"{LAVDF_DIR}/metadata.min.json")))
    meta["cls"] = [video_class(v, a) for v, a in zip(meta.modify_video, meta.modify_audio)]
    # usable length = where both streams exist (audio is often a little shorter than `duration`)
    meta["length"] = np.minimum(meta.video_frames / FPS, meta.audio_frames / SR)
    return meta


def select_trial(meta):
    n = {s: (3 if SMOKE else k) for s, k in N_PER_CLASS.items()}
    parts = [meta[(meta.split == s) & (meta.cls == c)].sample(n[s], random_state=SEED)
             for s in ("train", "dev", "test") for c in CLASSES]
    return pd.concat(parts).sort_values("file").reset_index(drop=True)


def window_starts(length):
    if length < WIN:
        return np.zeros(0)
    return np.round(np.arange(int(math.floor((length - WIN) / STEP + 1e-6)) + 1) * STEP, 3)


def label_windows(t0, periods, modified):
    """1 = fake, 0 = real, -1 = partly overlapping (ignored in training)."""
    if not modified or len(t0) == 0:
        return np.zeros(len(t0), int)
    t1 = t0 + WIN
    pos = np.zeros(len(t0), bool); touch = np.zeros(len(t0), bool)
    for a, b in periods:
        ov = np.clip(np.minimum(t1, b) - np.maximum(t0, a), 0, None)
        pos |= ov >= 0.5 * min(WIN, b - a) - 1e-9
        touch |= ov > 1e-9
    return np.where(pos, 1, np.where(touch, -1, 0))


def build_windows(videos):
    rows = []
    for v in videos.itertuples():
        t0 = window_starts(v.length)
        yf = label_windows(t0, v.fake_periods, v.modify_video)
        yv = label_windows(t0, v.fake_periods, v.modify_audio)
        for i in range(len(t0)):
            rows.append((v.file, v.split, v.cls, i, t0[i], yf[i], yv[i]))
    return pd.DataFrame(rows, columns=["file", "split", "cls", "w", "t0", "y_face", "y_voice"])


# %%
# ----------------------------------------------------------------------------- decoding
def load_frames(path):
    import cv2
    cap = cv2.VideoCapture(path); frames = []
    fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    return frames, fps


def load_audio(path, sr=SR):
    out = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(sr),
                          "-f", "f32le", "-"], capture_output=True).stdout
    return np.frombuffer(out, np.float32).copy()


def speech_onset(audio, sr=SR, rel_db=35.0):
    """Seconds of leading silence: first 20 ms frame within rel_db of the loudest frame."""
    hop = int(0.02 * sr)
    if len(audio) < hop:
        return 0.0
    rms = np.sqrt(np.mean(audio[: len(audio) // hop * hop].reshape(-1, hop) ** 2, axis=1)) + 1e-9
    db = 20 * np.log10(rms)
    return float(np.argmax(db > db.max() - rel_db) * 0.02)


# %%
# ----------------------------------------------------------------------------- face crop (= ml_pipeline.py)
STORED_SIZE, MODEL_SIZE, JPEG_QUALITY, FALLBACK_PAD = 256, 224, 95, 0.25
DETECT_EVERY = FRAMES_PER_WIN      # one detection per 0.32 s, box reused for the frames in between
_apps = {}


def face_app(recognition=False):
    key = "rec" if recognition else "det"
    if key not in _apps:
        from insightface.app import FaceAnalysis
        mods = ["detection", "recognition"] if recognition else ["detection"]
        app = FaceAnalysis(name="buffalo_l", allowed_modules=mods,
                           providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        app.prepare(ctx_id=0, det_size=(640, 640))
        _apps[key] = app
    return _apps[key]


def detect_faces(frame, recognition=False):
    import cv2
    app = face_app(recognition)
    faces = app.get(frame); pad = 0
    if len(faces) == 0:
        h, w = frame.shape[:2]
        pad = int(FALLBACK_PAD * max(h, w))
        faces = app.get(cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0))
    return faces, pad


def largest_face_box(frame):
    faces, pad = detect_faces(frame)
    if len(faces) == 0:
        return None
    face = max(faces, key=lambda f: f.bbox[2] - f.bbox[0])
    return [int(v) - pad for v in face.bbox]


def face_boxes(frames, every=DETECT_EVERY):
    """Box for every frame: detected on every `every`-th frame and reused until the next detection.
    Frames before the first successful detection use the first box found. None if no face at all."""
    boxes, last = [None] * len(frames), None
    for i in range(0, len(frames), every):
        b = largest_face_box(frames[i])
        last = b if b is not None else last
        for j in range(i, min(i + every, len(frames))):
            boxes[j] = last
    first = next((b for b in boxes if b is not None), None)
    if first is None:
        return None
    return np.array([b if b is not None else first for b in boxes], dtype=np.int32)


def crop_face(frame, box):
    """256x256 RGB uint8, written like the training frames and read back with tf.io.decode_jpeg."""
    import cv2, tensorflow as tf
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    crop = frame[y1:y2, x1:x2] if (x2 > x1 and y2 > y1) else frame
    crop = cv2.resize(crop, (STORED_SIZE, STORED_SIZE))
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return tf.io.decode_jpeg(buf.tobytes(), channels=3).numpy()


def arcface_embedding(frame):
    """L2-normalised ArcFace (w600k_r50) embedding of the largest face, or None."""
    faces, _ = detect_faces(frame, recognition=True)
    if len(faces) == 0:
        return None
    f = max(faces, key=lambda f: f.bbox[2] - f.bbox[0])
    e = f.normed_embedding if getattr(f, "normed_embedding", None) is not None else f.embedding / np.linalg.norm(f.embedding)
    return e.astype(np.float32)


def xception_feature_model(path):
    """Xception model -> (2048-d GlobalAveragePooling features, P(fake))."""
    import tensorflow as tf
    m = tf.keras.models.load_model(path, compile=False)
    gap = next(l for l in m.layers if isinstance(l, tf.keras.layers.GlobalAveragePooling2D))
    return tf.keras.Model(m.input, [gap.output, m.output])


def xception_frames(model, faces_rgb, batch=64):
    import tensorflow as tf
    feats, probs = [], []
    for i in range(0, len(faces_rgb), batch):
        x = tf.image.resize(np.stack(faces_rgb[i:i + batch]).astype("float32"), (MODEL_SIZE, MODEL_SIZE))
        f, p = model(x / 127.5 - 1.0, training=False)
        feats.append(f.numpy()); probs.append(p.numpy().ravel())
    return np.concatenate(feats), np.concatenate(probs)


def window_frame_slices(t0, n_frames, fps=FPS):
    """Frame index range [a, b) of every window (always at least one frame)."""
    out = []
    for t in t0:
        a = min(int(round(t * fps)), max(n_frames - 1, 0))
        b = min(int(round((t + WIN) * fps)), n_frames)
        out.append((a, max(b, a + 1)))
    return out


def window_means(per_frame, t0, fps=FPS):
    """Mean of per-frame values (n_frames, ...) over each window -> (n_windows, ...)."""
    sl = window_frame_slices(t0, len(per_frame), fps)
    return np.stack([per_frame[a:b].mean(0) for a, b in sl]) if sl else np.zeros((0,) + per_frame.shape[1:])


def face_frame_features(model, frames, boxes=None):
    """Per-frame Xception features and P(fake) for a list of BGR frames (boxes detected if not given)."""
    if boxes is None:
        boxes = face_boxes(frames)
        if boxes is None:
            h, w = frames[0].shape[:2]
            boxes = np.tile(np.array([0, 0, w, h], np.int32), (len(frames), 1))
    f, p = xception_frames(model, [crop_face(fr, b) for fr, b in zip(frames, boxes)])
    return boxes, f, p


# ----------------------------------------------------------------------------- voice (frozen Wav2Vec2-base)
W2V_NAME = "facebook/wav2vec2-base"
W2V_HOP = 0.02                                   # seconds per Wav2Vec2 step
STEPS_PER_WIN = int(round(WIN / W2V_HOP))        # 16
_w2v = {}


def wav2vec2_hidden(audio):
    """(13, T, 768) hidden states of one clip; input normalised exactly like the HF feature extractor."""
    import torch
    if not _w2v:
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _w2v.update(fe=Wav2Vec2FeatureExtractor.from_pretrained(W2V_NAME), dev=dev,
                    model=Wav2Vec2Model.from_pretrained(W2V_NAME).to(dev).eval())
    if len(audio) < int(WIN * SR):
        audio = np.pad(audio, (0, int(WIN * SR) - len(audio)))
    with torch.inference_mode():
        x = _w2v["fe"](audio, sampling_rate=SR, return_tensors="pt").input_values.to(_w2v["dev"])
        out = _w2v["model"](x, output_hidden_states=True)
    return torch.stack(out.hidden_states)[:, 0].float().cpu().numpy()


def voice_window_means(hidden, t0):
    """(n_windows, layers, 768): mean of each window's 16 steps (clipped at the end of the clip)."""
    T = hidden.shape[1]
    out = np.zeros((len(t0), hidden.shape[0], hidden.shape[2]), np.float32)
    for k, t in enumerate(t0):
        a = min(int(round(t / W2V_HOP)), T - 1); b = min(a + STEPS_PER_WIN, T)
        out[k] = hidden[:, a:max(b, a + 1)].mean(1)
    return out


# %%
# ----------------------------------------------------------------------------- scores, timeline, metrics
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix, f1_score

PROPOSAL_THRESHOLDS = np.round(np.arange(0.1, 1.0, 0.1), 2)


def smooth(p, k=3):
    """Median filter over k windows (edges padded)."""
    p = np.asarray(p, float)
    if k <= 1 or len(p) < 2:
        return p
    r = k // 2
    q = np.pad(p, r, mode="edge")
    return np.median(np.stack([q[i:i + len(p)] for i in range(k)]), axis=0)


def segments_from_windows(t0, p, thr):
    """Runs of windows with p >= thr -> [(start, end, mean p)]; a window stands for its centre +- STEP/2."""
    c = np.asarray(t0) + WIN / 2
    on = np.asarray(p) >= thr; segs = []; i = 0
    while i < len(on):
        if on[i]:
            j = i
            while j + 1 < len(on) and on[j + 1]:
                j += 1
            segs.append((float(max(c[i] - STEP / 2, 0)), float(c[j] + STEP / 2), float(np.mean(p[i:j + 1]))))
            i = j + 1
        else:
            i += 1
    return segs


def proposals(t0, p):
    """Candidate fake segments at several thresholds (for AP/AR), de-duplicated."""
    best = {}
    for thr in PROPOSAL_THRESHOLDS:
        for s, e, sc in segments_from_windows(t0, p, thr):
            k = (round(s, 3), round(e, 3)); best[k] = max(best.get(k, 0.0), sc)
    return [(s, e, sc) for (s, e), sc in best.items()]


def tiou(seg, segs):
    segs = np.asarray(segs, float).reshape(-1, 2)
    inter = np.clip(np.minimum(seg[1], segs[:, 1]) - np.maximum(seg[0], segs[:, 0]), 0, None)
    union = (seg[1] - seg[0]) + (segs[:, 1] - segs[:, 0]) - inter
    return inter / np.maximum(union, 1e-9)


def average_precision(props, gts, iou):
    """props: [(video, start, end, score)]; gts: {video: [[start, end], ...]} (real videos: []).
    ActivityNet-style AP: proposals ranked by score over all videos, greedy one-to-one matching."""
    n_gt = sum(len(g) for g in gts.values())
    if n_gt == 0:
        return float("nan")
    props = sorted(props, key=lambda x: -x[3])
    used = {v: np.zeros(len(g), bool) for v, g in gts.items()}
    tp = np.zeros(len(props)); fp = np.zeros(len(props))
    for i, (v, s, e, _) in enumerate(props):
        g = gts.get(v, [])
        if len(g):
            o = tiou((s, e), g); o[used[v]] = -1
            j = int(np.argmax(o))
            if o[j] >= iou:
                tp[i] = 1; used[v][j] = True; continue
        fp[i] = 1
    tp, fp = np.cumsum(tp), np.cumsum(fp)
    rec = np.concatenate([[0], tp / n_gt, [1]])
    prec = np.concatenate([[0], tp / np.maximum(tp + fp, 1e-9), [0]])
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    idx = np.where(rec[1:] != rec[:-1])[0] + 1
    return float(np.sum((rec[idx] - rec[idx - 1]) * prec[idx]))


def average_recall(props, gts, n, ious=np.round(np.arange(0.5, 1.0, 0.05), 2)):
    """Recall of ground-truth segments by each video's top-n proposals, averaged over IoU 0.5:0.05:0.95."""
    byv = {}
    for v, s, e, sc in props:
        byv.setdefault(v, []).append((sc, s, e))
    top = {v: np.array([[s, e] for _, s, e in sorted(x, reverse=True)[:n]]) for v, x in byv.items()}
    best = [tiou(g, top[v]).max() if v in top else 0.0 for v, gs in gts.items() for g in gs]
    if not best:
        return float("nan")
    best = np.array(best)
    return float(np.mean([(best >= t).mean() for t in ious]))


def safe_auc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def best_threshold(labels, scores):
    """Threshold with the best balanced accuracy (chosen on dev only)."""
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2:
        return 0.5
    cands = np.unique(np.round(scores, 3))
    accs = [balanced_accuracy_score(labels, scores >= t) for t in cands]
    return float(cands[int(np.argmax(accs))])


# unit checks (hand-made examples with known answers)
_g = {"a": [[1.0, 2.0]], "b": []}
assert abs(average_precision([("a", 1.0, 2.0, .9), ("a", 5, 6, .8), ("b", 0, 1, .7)], _g, .5) - 1.0) < 1e-9
assert abs(average_precision([("a", 5, 6, .9), ("a", 1.0, 2.0, .8)], _g, .5) - 0.5) < 1e-9
assert average_recall([("a", 5, 6, .9), ("a", 1.0, 2.0, .8)], _g, 1) == 0.0
assert average_recall([("a", 5, 6, .9), ("a", 1.0, 2.0, .8)], _g, 2) == 1.0
assert list(label_windows(np.array([0.0, 0.16, 0.32, 0.48]), [[0.30, 0.58]], True)) == [-1, 1, 1, -1]
assert list(label_windows(np.array([0.0, 0.16]), [[0.30, 0.58]], False)) == [0, 0]
assert len(window_starts(4.2)) == 25 and window_starts(4.2)[-1] == 3.84
print("unit checks passed")
