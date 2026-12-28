"""Inference pipeline used by the Flask app (app 2.py).

Uses the v2 models retrained on an identity-independent Celeb-DF split (see kaggle_v2/).
Every score is the probability that the face is FAKE (real = 0, fake = 1), exactly as in training.

Preprocessing reproduces the training frames of the Kaggle dataset redspidy/celeb-df-balanced
(checked 2026-12-12 by re-cropping Celeb-DF videos and matching them to the stored frames to
within 0.75 grey levels) and how the v2 notebooks read them (kaggle_v2/src/common.py):
  InsightFace buffalo_l, largest face, tight box crop (no margin), no blur filter,
  resize to 256x256, stored as JPEG quality 95, then tf.image.resize to the model size:
    MesoNet   224x224, pixels / 255          -> [0, 1]
    Xception  224x224, pixels / 127.5 - 1    -> [-1, 1]
    CapsNet   128x128, pixels / 255          -> [0, 1]
A video score is the mean of its frame scores, as in the v2 evaluation.
"""
import os
import base64

import cv2
import numpy as np
import tensorflow as tf
from insightface.app import FaceAnalysis
from ensemble_config import ENSEMBLE, DEFAULT_VERSION

# ==========================================
# 1. CONFIGURATION
# ==========================================

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")

# v2 = Celeb-DF only (identity split); v3 = Celeb-DF + DFDC (kaggle_p1v3/). Default v3; set DEEPFAKE_MODEL_VERSION=v2 for the old models.
MODEL_VERSION = os.environ.get("DEEPFAKE_MODEL_VERSION", DEFAULT_VERSION)
# Weights and threshold per version, and how they were chosen: ensemble_config.py.
ENSEMBLE_WEIGHTS = ENSEMBLE[MODEL_VERSION]["weights"]
CLASSIFICATION_THRESHOLD = ENSEMBLE[MODEL_VERSION]["threshold"]

FRAMES_PER_VIDEO = 100   # every real training video has exactly 100 frames
STORED_SIZE = 256        # training frames were saved at 256x256 ...
JPEG_QUALITY = 95        # ... as JPEG with OpenCV's default quality
MODEL_SIZE = 224         # MesoNet and Xception input
CAPS_SIZE = 128          # CapsNet input
# The training frames had no blur filter: e.g. id4_id9_0003 has 48 training frames although only
# 5 of its faces have Laplacian variance >= 30. Raise this only to reject very blurry uploads.
BLUR_THRESHOLD = 0
FALLBACK_PAD = 0.25      # border added only when no face is found (see largest_face_box)
BATCH_SIZE = 32

# Only the detector is needed for the face box; the other buffalo_l models don't change it.
face_app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"])
face_app.prepare(ctx_id=0, det_size=(640, 640))

# ==========================================
# 2. MODEL LOADING
# ==========================================

# Same definitions (and registration names) as kaggle_v2/src/capsnet.py, so the saved
# capsnet_v2.keras deserialises without custom_objects.
@tf.keras.utils.register_keras_serializable(package="deepfake")
def squash(vectors, axis=-1):
    s2 = tf.reduce_sum(tf.square(vectors), axis, keepdims=True)
    return (s2 / (1 + s2)) * vectors / tf.sqrt(s2 + 1e-7)


@tf.keras.utils.register_keras_serializable(package="deepfake")
class CapsuleLayer(tf.keras.layers.Layer):
    """Projects every input vector to num_capsules capsules of dim_capsules and squashes them."""

    def __init__(self, num_capsules, dim_capsules, **kwargs):
        super().__init__(**kwargs)
        self.num_capsules, self.dim_capsules = num_capsules, dim_capsules

    def build(self, input_shape):
        self.W = self.add_weight(shape=(input_shape[-1], self.num_capsules * self.dim_capsules),
                                 initializer="glorot_uniform", trainable=True, name="W")

    def call(self, inputs):
        u_hat = tf.matmul(inputs, self.W)
        u_hat = tf.reshape(u_hat, (-1, tf.shape(inputs)[1], self.num_capsules, self.dim_capsules))
        return squash(u_hat)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[1], self.num_capsules, self.dim_capsules)

    def get_config(self):
        cfg = super().get_config()
        cfg.update(num_capsules=self.num_capsules, dim_capsules=self.dim_capsules)
        return cfg


mesonet = tf.keras.models.load_model(os.path.join(MODEL_DIR, f"mesonet_{MODEL_VERSION}.keras"), compile=False)
xception = tf.keras.models.load_model(os.path.join(MODEL_DIR, f"xception_{MODEL_VERSION}.keras"), compile=False)
capsnet = tf.keras.models.load_model(os.path.join(MODEL_DIR, f"capsnet_{MODEL_VERSION}.keras"), compile=False)

# ==========================================
# 3. PREPROCESSING
# ==========================================

def is_blurry(img, threshold=BLUR_THRESHOLD):
    if threshold <= 0:
        return False
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() < threshold


def largest_face_box(frame):
    """Box (x1, y1, x2, y2) of the largest face, or None.

    The detector misses faces that fill the whole picture (already-cropped clips such as the DFDC
    face videos: 10 of 25 found). Only when nothing is found, it retries on the frame with a 25 %
    black border (25 of 25 found). Full frames like the training videos never reach the retry.
    """
    faces = face_app.get(frame)
    pad = 0
    if len(faces) == 0:
        h, w = frame.shape[:2]
        pad = int(FALLBACK_PAD * max(h, w))
        faces = face_app.get(cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0))
        if len(faces) == 0:
            return None
    face = max(faces, key=lambda f: f.bbox[2] - f.bbox[0])
    return [int(v) - pad for v in face.bbox]


def extract_primary_face(frame):
    """Returns the largest face as a 256x256 RGB array made like a training frame, or None."""
    if frame is None:
        return None
    box = largest_face_box(frame)
    if box is None:
        return None

    x1, y1, x2, y2 = box
    x1, y1 = max(0, x1), max(0, y1)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0 or is_blurry(crop):
        return None

    crop = cv2.resize(crop, (STORED_SIZE, STORED_SIZE))
    # Written like the training frames (OpenCV JPEG) and read back like the training pipeline
    # (tf.io.decode_jpeg). OpenCV's decoder differs by ~1 grey level on 2/3 of the pixels, which
    # moved single-frame Xception scores by up to 0.2 on borderline faces.
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return tf.io.decode_jpeg(buf.tobytes(), channels=3).numpy()


def predict_faces(faces_rgb):
    """Scores a list of 256x256 RGB faces. Returns per-model arrays of P(fake), one value per face."""
    x = np.stack(faces_rgb).astype("float32")
    # tf.image.resize (bilinear) exactly as in the training input pipeline
    x_224 = tf.image.resize(x, (MODEL_SIZE, MODEL_SIZE)).numpy()
    x_128 = tf.image.resize(x, (CAPS_SIZE, CAPS_SIZE)).numpy()

    scores = {
        "mesonet": run_model(mesonet, x_224 / 255.0),
        "xception": run_model(xception, x_224 / 127.5 - 1.0),
        "capsnet": run_model(capsnet, x_128 / 255.0),
    }
    return scores


def run_model(model, x):
    # Direct calls in fixed-size batches (model.predict re-traces for every new input length).
    out = [model(x[i:i + BATCH_SIZE], training=False).numpy().ravel() for i in range(0, len(x), BATCH_SIZE)]
    return np.concatenate(out)


def ensemble_score(model_scores):
    total = sum(ENSEMBLE_WEIGHTS.values())
    return sum(model_scores[m] * w for m, w in ENSEMBLE_WEIGHTS.items()) / total


def encode_jpeg(img_rgb):
    _, buffer = cv2.imencode(".jpg", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buffer).decode("utf-8")

# ==========================================
# 4. EXECUTION PIPELINE
# ==========================================

def sample_video_faces(file_path):
    """Same frame sampling as the training data: every `step`-th frame until 100 faces are kept."""
    cap = cv2.VideoCapture(file_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return None

    step = max(1, total // (FRAMES_PER_VIDEO * 2))
    faces, idx = [], 0
    while cap.isOpened() and len(faces) < FRAMES_PER_VIDEO:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            face = extract_primary_face(frame)
            if face is not None:
                faces.append(face)
        idx += 1
    cap.release()
    return faces


def process_media(file_path, is_video=False):
    if is_video:
        faces = sample_video_faces(file_path)
        if faces is None:
            return {"error": "Unreadable video."}
        if not faces:
            return {"error": "Could not extract valid faces from the video."}
    else:
        face = extract_primary_face(cv2.imread(file_path))
        if face is None:
            return {"error": "No clear/valid face detected in image."}
        faces = [face]

    frame_scores = predict_faces(faces)
    # Video score = mean frame score per model, then the weighted ensemble (as in kaggle_v2).
    results = {m: float(np.mean(s)) for m, s in frame_scores.items()}
    results["ensemble"] = float(ensemble_score(results))
    results["label"] = "Fake" if results["ensemble"] >= CLASSIFICATION_THRESHOLD else "Real"
    results["score_means"] = "probability of fake"
    results["threshold"] = CLASSIFICATION_THRESHOLD
    results["weights"] = ENSEMBLE_WEIGHTS
    results["frames_analyzed"] = len(faces)
    results["frame_scores"] = [round(float(x), 4) for x in ensemble_score(frame_scores)]   # per frame, for the chart
    results["model_version"] = MODEL_VERSION

    # Up to 6 evenly spaced faces for the UI
    sample_rate = max(1, len(faces) // 6)
    results["frames_base64"] = [encode_jpeg(cv2.resize(f, (150, 150))) for f in faces[::sample_rate][:6]]
    return results
