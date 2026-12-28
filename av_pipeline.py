"""Phase 2 audio-visual inference for the Flask app: is the face fake, is the voice fake, and when.

Same computation as the Kaggle notebooks in kaggle_v3/ (functions below are copies of
kaggle_v3/src/common_av.py; tests compare the outputs with the Kaggle per-window predictions):
  - the video is cut into 0.32 s windows every 0.16 s
  - face: InsightFace box every 8 frames (reused in between), crop as in ml_pipeline.py, the
    LAV-DF fine-tuned XceptionNet -> 2,048 features per frame, averaged per window
  - voice: frozen facebook/wav2vec2-base, one hidden layer (chosen on LAV-DF dev), averaged per window
  - one small MLP on [face | voice] gives P(face fake) and P(voice fake) per window
  - video verdict: max of the 3-window median-smoothed scores vs the dev thresholds
  - timeline: runs of windows above the window threshold
"""
import json
import os
import subprocess

import cv2
import numpy as np
import tensorflow as tf

import ml_pipeline   # same face detector (and its 25 % border retry) as the Phase 1 pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")
CFG = json.load(open(os.path.join(MODEL_DIR, "av_config.json")))
WIN, STEP, SR = CFG["window"], CFG["step"], CFG["sample_rate"]
STORED_SIZE, MODEL_SIZE, JPEG_QUALITY = CFG["stored_size"], 224, CFG["jpeg_quality"]
DETECT_EVERY, SMOOTH = CFG["detect_every"], CFG["smoothing_windows"]
LAYER = CFG["wav2vec2_layer"]
MAX_SECONDS = 60          # longer uploads are analysed for their first minute
W2V_HOP, STEPS_PER_WIN = 0.02, int(round(WIN / 0.02))

_m = tf.keras.models.load_model(os.path.join(MODEL_DIR, CFG["face_model"]), compile=False)
_gap = next(l for l in _m.layers if isinstance(l, tf.keras.layers.GlobalAveragePooling2D))
face_model = tf.keras.Model(_m.input, [_gap.output, _m.output])
fusion_model = tf.keras.models.load_model(os.path.join(MODEL_DIR, CFG["fusion_model"]), compile=False)
face_only_model = tf.keras.models.load_model(os.path.join(MODEL_DIR, "face_only_trial.keras"), compile=False)
_w2v = {}


# ------------------------------------------------------------------------------ decoding
def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def load_audio(path):
    out = subprocess.run([ffmpeg_exe(), "-nostdin", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR),
                          "-f", "f32le", "-"], capture_output=True).stdout
    return np.frombuffer(out, np.float32).copy()


def load_frames(path, max_seconds=MAX_SECONDS):
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0; frames = []
    while len(frames) < int(max_seconds * fps):
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    return frames, fps


# ------------------------------------------------------------------------------ windows (= common_av.py)
def window_starts(length):
    if length < WIN:
        return np.zeros(0)
    return np.round(np.arange(int(np.floor((length - WIN) / STEP + 1e-6)) + 1) * STEP, 3)


def window_frame_slices(t0, n_frames, fps):
    out = []
    for t in t0:
        a = min(int(round(t * fps)), max(n_frames - 1, 0))
        b = min(int(round((t + WIN) * fps)), n_frames)
        out.append((a, max(b, a + 1)))
    return out


def window_means(per_frame, t0, fps):
    return np.stack([per_frame[a:b].mean(0) for a, b in window_frame_slices(t0, len(per_frame), fps)])


def smooth(p, k=SMOOTH):
    p = np.asarray(p, float)
    if k <= 1 or len(p) < 2:
        return p
    r = k // 2; q = np.pad(p, r, mode="edge")
    return np.median(np.stack([q[i:i + len(p)] for i in range(k)]), axis=0)


def segments_from_windows(t0, p, thr):
    c = np.asarray(t0) + WIN / 2; on = np.asarray(p) >= thr; segs = []; i = 0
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


# ------------------------------------------------------------------------------ face (= common_av.py)
def face_boxes(frames, every=DETECT_EVERY):
    boxes, last = [None] * len(frames), None
    for i in range(0, len(frames), every):
        b = ml_pipeline.largest_face_box(frames[i])
        last = b if b is not None else last
        for j in range(i, min(i + every, len(frames))):
            boxes[j] = last
    first = next((b for b in boxes if b is not None), None)
    if first is None:
        return None
    return np.array([b if b is not None else first for b in boxes], dtype=np.int32)


def crop_face(frame, box):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    crop = frame[y1:y2, x1:x2] if (x2 > x1 and y2 > y1) else frame
    crop = cv2.resize(crop, (STORED_SIZE, STORED_SIZE))
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return tf.io.decode_jpeg(buf.tobytes(), channels=3).numpy()


def face_frame_features(frames, boxes, batch=64):
    faces = [crop_face(fr, b) for fr, b in zip(frames, boxes)]
    feats, probs = [], []
    for i in range(0, len(faces), batch):
        x = tf.image.resize(np.stack(faces[i:i + batch]).astype("float32"), (MODEL_SIZE, MODEL_SIZE))
        f, p = face_model(x / 127.5 - 1.0, training=False)
        feats.append(f.numpy()); probs.append(p.numpy().ravel())
    return np.concatenate(feats), np.concatenate(probs), faces


# ------------------------------------------------------------------------------ voice (= common_av.py)
def wav2vec2_hidden(audio):
    import torch
    if not _w2v:
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
        local = os.path.join(MODEL_DIR, "wav2vec2-base")
        src = local if os.path.isdir(local) else CFG["wav2vec2"]
        dev = os.environ.get("AV_TORCH_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")
        _w2v.update(fe=Wav2Vec2FeatureExtractor.from_pretrained(src), dev=dev,
                    model=Wav2Vec2Model.from_pretrained(src).to(dev).eval())
        if not os.path.isdir(local):                  # keep an offline copy next to the other models
            _w2v["fe"].save_pretrained(local); _w2v["model"].save_pretrained(local)
    if len(audio) < int(WIN * SR):
        audio = np.pad(audio, (0, int(WIN * SR) - len(audio)))
    with torch.inference_mode():
        x = _w2v["fe"](audio, sampling_rate=SR, return_tensors="pt").input_values.to(_w2v["dev"])
        out = _w2v["model"](x, output_hidden_states=True)
    return out.hidden_states[LAYER][0].float().cpu().numpy()          # (T, 768)


def voice_window_means(hidden, t0):
    T = hidden.shape[0]; out = np.zeros((len(t0), hidden.shape[1]), np.float32)
    for k, t in enumerate(t0):
        a = min(int(round(t / W2V_HOP)), T - 1); b = min(a + STEPS_PER_WIN, T)
        out[k] = hidden[a:max(b, a + 1)].mean(0)
    return out


# ------------------------------------------------------------------------------ main entry
def window_predictions(path):
    """Per-window P(face fake), P(voice fake) and the window start times. Used by analyse_video and the tests."""
    frames, fps = load_frames(path)
    if not frames:
        return {"error": "Unreadable video."}
    audio = load_audio(path)[: int(MAX_SECONDS * SR)]
    has_audio = len(audio) >= int(WIN * SR) and float(np.abs(audio).max()) > 1e-4
    length = min(len(frames) / fps, len(audio) / SR) if has_audio else len(frames) / fps
    t0 = window_starts(length)
    if len(t0) == 0:
        return {"error": "Video is shorter than one 0.32 s window."}
    boxes = face_boxes(frames)
    if boxes is None:
        return {"error": "Could not find a face in the video."}
    f, _, faces = face_frame_features(frames, boxes)
    Xf = window_means(f, t0, fps)
    if has_audio:
        Xv = voice_window_means(wav2vec2_hidden(audio), t0)
        pf, pv = [np.asarray(q).ravel() for q in fusion_model.predict(np.concatenate([Xf, Xv], 1), verbose=0)]
    else:
        pf, pv = face_only_model.predict(Xf, verbose=0).ravel(), None
    return {"t0": t0, "p_face": pf, "p_voice": pv, "has_audio": has_audio, "fps": fps, "faces": faces,
            "length": float(length), "analysed_seconds_cap": MAX_SECONDS}


def analyse_video(path):
    w = window_predictions(path)
    if "error" in w:
        return w
    vt, wt = CFG["video_threshold"], CFG["window_threshold"]
    sf = smooth(w["p_face"]); face_score = float(sf.max())
    face_fake = face_score >= vt["face"]
    timeline = [dict(start=s, end=e, modality="face", score=sc) for s, e, sc in segments_from_windows(w["t0"], sf, wt["face"])]
    voice_score, voice_fake = None, False
    if w["p_voice"] is not None:
        sv = smooth(w["p_voice"]); voice_score = float(sv.max())
        voice_fake = voice_score >= vt["voice"]
        timeline += [dict(start=s, end=e, modality="voice", score=sc) for s, e, sc in segments_from_windows(w["t0"], sv, wt["voice"])]
    kind = {(False, False): "Real", (True, False): "Fake face", (False, True): "Fake voice", (True, True): "Fake face and voice"}[
        (bool(face_fake), bool(voice_fake))]
    return {"verdict": kind, "face_score": face_score, "voice_score": voice_score,
            "face_threshold": vt["face"], "voice_threshold": vt["voice"],
            "timeline": sorted(timeline, key=lambda x: x["start"]), "duration": w["length"],
            "has_audio": w["has_audio"], "windows": int(len(w["t0"])),
            "note": "trial model (2,000 LAV-DF videos); scores are probabilities of fake"}
