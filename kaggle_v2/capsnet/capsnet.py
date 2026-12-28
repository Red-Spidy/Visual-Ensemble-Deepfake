# %% [markdown]
# # Deepfake v2 – Capsule Network on an identity-independent Celeb-DF split
#
# Fixed version of the minor-project CapsuleNet notebook. Same architecture (three convolution
# blocks, a capsule layer with squash, dense head) at 128×128, trained from scratch with a short
# 140K warm-up, then on Celeb-DF frames of people that never appear in validation or test. Output:
# `capsnet_v2.keras` plus per-frame and per-video score CSVs for the ensemble notebook.

# %% [markdown]
# ## Shared setup (identical in every v2 notebook)
#
# **What changed from the minor-project notebooks**
# - The Celeb-DF frames are re-split **by person**: no video and no person appears in two splits.
#   The old `celeb-df-balanced` train/val/test folders were made by shuffling *frames*, so the same
#   videos were in train and test.
# - Labels are explicit: **real = 0, fake = 1**, and every score is the probability of FAKE.
#   (`flow_from_directory` used alphabetical order, so fake was 0 and real was 1.)
# - Results are reported **per video** (mean of frame scores) as well as per frame.
# - Each notebook saves its scores as CSV so the ensemble notebook can combine them without
#   re-running the models.

# %%
import os, re, glob, json, random, time
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score, confusion_matrix

SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

ON_KAGGLE = os.path.exists("/kaggle/input")
SMOKE = os.environ.get("SMOKE") == "1"          # tiny local run that only checks the code works


def first_existing(*cands):
    for c in cands:
        if c and os.path.isdir(c):
            return c
    return cands[0]


CELEB_DIR = first_existing("/kaggle/input/datasets/redspidy/celeb-df-balanced",
                           "/kaggle/input/celeb-df-balanced",
                           os.environ.get("CELEB_DIR", ""))
K140_DIR = first_existing("/kaggle/input/datasets/xhlulu/140k-real-and-fake-faces/real_vs_fake/real-vs-fake",
                          "/kaggle/input/140k-real-and-fake-faces/real_vs_fake/real-vs-fake",
                          os.environ.get("K140_DIR", ""))
OUT_DIR = "/kaggle/working" if ON_KAGGLE else os.environ.get("OUT_DIR", "out")
os.makedirs(OUT_DIR, exist_ok=True)

LABEL = {"real": 0, "fake": 1}      # score = probability of FAKE
print("TensorFlow", tf.__version__, "| GPUs:", tf.config.list_physical_devices("GPU"))
print("Celeb-DF frames:", CELEB_DIR, "| 140K:", K140_DIR, "| output:", OUT_DIR, "| smoke:", SMOKE)

# %%
# ----------------------------------------------------------------------------- data index and split
SPLIT_FRACTIONS = (0.65, 0.15, 0.20)     # share of people in train / val / test
MAX_TRAIN_FRAMES_PER_VIDEO = {0: 60, 1: 32}   # real videos have ~100 frames, fake ~51: caps give ~16k frames each


def parse_video(video):
    """Celeb-DF names: 'id9_0003' = real video of person id9; 'id9_id16_0003' = id16's face swapped
    onto id9's video 0003; '00012' = a YouTube-real video whose person is not labelled.
    Returns (person, source_face): the person whose video it is, and the face identity swapped in."""
    m = re.fullmatch(r"(id\d+)_(id\d+)_\d+", video)
    if m:
        return m.group(1), m.group(2)
    m = re.fullmatch(r"(id\d+)_\d+", video)
    if m:
        return m.group(1), m.group(1)
    if re.fullmatch(r"\d+", video):
        return "yt" + video, "yt" + video
    raise ValueError(f"unexpected video name {video}")


def build_index(root):
    """One row per frame."""
    rows = []
    for split in ("train", "val", "test"):           # the old folders; ignored except as a file source
        for cls in ("real", "fake"):
            for p in sorted(glob.glob(f"{root}/{split}/{cls}/*.jpg")):
                video = re.sub(r"_frame_\d+\.jpg$", "", os.path.basename(p))
                person, source = parse_video(video)
                rows.append(dict(path=p, label=LABEL[cls], video=video, person=person, source_face=source))
    df = pd.DataFrame(rows)
    assert len(df), f"no frames found under {root}"
    return df


def identity_split(df, fractions=SPLIT_FRACTIONS, seed=SEED):
    """Every person goes to exactly one split, and every video goes with its person.
    Celebrity ids and YouTube-real videos are shuffled separately so each split gets the same mix."""
    assign = {}
    rng = random.Random(seed)
    celeb = sorted(p for p in set(df.person) if p.startswith("id"))
    yt = sorted(p for p in set(df.person) if p.startswith("yt"))
    for group in (celeb, yt):
        rng.shuffle(group)
        n_tr = round(fractions[0] * len(group)); n_va = round(fractions[1] * len(group))
        assign.update({p: "train" for p in group[:n_tr]})
        assign.update({p: "val" for p in group[n_tr:n_tr + n_va]})
        assign.update({p: "test" for p in group[n_tr + n_va:]})
    df = df.copy()
    df["split"] = df.person.map(assign)
    # transparency: how many fake test/val videos carry a swapped-in face of a person who is in train
    df["source_face_split"] = df.source_face.map(assign)
    return df, assign


def cap_frames(df, per_video, seed=SEED):
    """Keep at most per_video[label] randomly chosen frames of every video."""
    parts = [df[df.label == lab].sample(frac=1, random_state=seed).groupby("video").head(n)
             for lab, n in per_video.items()]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def split_summary(df):
    t = df.groupby(["split", "label"]).agg(videos=("video", "nunique"), frames=("path", "size"))
    t = t.rename(index={0: "real", 1: "fake"}, level="label")
    return t.reindex(["train", "val", "test"], level="split")


# ----------------------------------------------------------------------------- what changed and why
# The old celeb-df-balanced folders hold 408 real videos (158 Celeb-real + 250 YouTube-real, ~100
# frames each) and 795 fake videos (~51 frames each), split *by frame*, so every video was in train
# and test at once. Here the frames are pooled and re-split by person: the real video idX_000N and
# every fake made on it (idX_idY_000N) go wherever person idX goes. YouTube-real videos have no
# person label, so each is treated as its own person.


frames = build_index(CELEB_DIR)
frames, id_assign = identity_split(frames)
if SMOKE:   # keep a handful of videos per split so the whole notebook runs in a minute
    keep = frames.groupby(["split", "label"]).video.unique().explode().groupby(level=[0, 1]).head(6)
    frames = frames[frames.video.isin(set(keep))].groupby("video", group_keys=False).head(4).reset_index(drop=True)

train_df = cap_frames(frames[frames.split == "train"], MAX_TRAIN_FRAMES_PER_VIDEO)
val_df = frames[frames.split == "val"].reset_index(drop=True)
test_df = frames[frames.split == "test"].reset_index(drop=True)

for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
    assert not set(frames[frames.split == a].video) & set(frames[frames.split == b].video), f"video overlap {a}/{b}"
    assert not set(frames[frames.split == a].person) & set(frames[frames.split == b].person), f"person overlap {a}/{b}"
people = {s: sorted(k for k, v in id_assign.items() if v == s) for s in ("train", "val", "test")}
print("People per split (celebrity ids + unlabelled YouTube-real videos):",
      {s: f"{sum(p.startswith('id') for p in v)} ids + {sum(p.startswith('yt') for p in v)} yt" for s, v in people.items()})
print(split_summary(frames))
fk = frames[frames.label == 1].drop_duplicates("video")
leak = fk[(fk.split != "train") & (fk.source_face_split == "train")]
print(f"\nNote: {len(leak)} of {int((fk.split != 'train').sum())} val/test fake videos carry a swapped-in face of a "
      "person who also appears in train (the video itself and its person are still unseen).")
print(f"\nTraining frames after the per-video cap: {len(train_df)} "
      f"(real {int((train_df.label == 0).sum())}, fake {int((train_df.label == 1).sum())})")
json.dump({"seed": SEED, "fractions": SPLIT_FRACTIONS, "people": people,
           "videos": {s: sorted(frames[frames.split == s].video.unique()) for s in ("train", "val", "test")}},
          open(f"{OUT_DIR}/split_identity.json", "w"), indent=1)

# %%
# ----------------------------------------------------------------------------- tf.data pipelines
AUTOTUNE = tf.data.AUTOTUNE


def preprocess_01(img):            # MesoNet and CapsNet were trained on [0, 1]
    return img / 255.0


def preprocess_xception(img):      # same as keras.applications.xception.preprocess_input: [-1, 1]
    return img / 127.5 - 1.0


def make_dataset(paths, labels, size, preprocess, training, batch=32):
    paths = np.asarray(paths); labels = np.asarray(labels, dtype=np.float32)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)

    def load(p, y):
        img = tf.io.decode_jpeg(tf.io.read_file(p), channels=3)
        img = tf.image.resize(img, (size, size))
        if training:
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_brightness(img, 0.15 * 255)
            img = tf.image.random_contrast(img, 0.85, 1.15)
            c = int(size * 0.9)                                  # random 90 % crop = small shift + zoom
            img = tf.image.random_crop(img, (c, c, 3))
            img = tf.image.resize(img, (size, size))
            img = tf.clip_by_value(img, 0.0, 255.0)
        return preprocess(img), y

    return ds.map(load, num_parallel_calls=AUTOTUNE).batch(batch).prefetch(AUTOTUNE)


def k140_dataset(size, preprocess, batch=32):
    """The 140K Real and Fake Faces train folder, used only as a short warm-up."""
    paths, labels = [], []
    for cls in ("real", "fake"):
        ps = sorted(glob.glob(f"{K140_DIR}/train/{cls}/*.jpg"))
        paths += ps; labels += [LABEL[cls]] * len(ps)
    if not paths:
        print("140K dataset not found, skipping the warm-up"); return None
    return make_dataset(paths, labels, size, preprocess, training=True, batch=batch)


def class_weights(df):
    n = df.label.value_counts()
    tot = len(df)
    return {0: tot / (2 * n[0]), 1: tot / (2 * n[1])}

# %%
# ----------------------------------------------------------------------------- evaluation helpers
def score_frames(model, df, size, preprocess, batch=64):
    ds = make_dataset(df.path, df.label, size, preprocess, training=False, batch=batch)
    out = df[["path", "video", "label"]].copy()
    out["score"] = model.predict(ds, verbose=0).ravel()
    return out


def video_table(frame_scores):
    return (frame_scores.groupby("video")
            .agg(label=("label", "first"), score=("score", "mean"), frames=("score", "size"))
            .reset_index())


def best_threshold(labels, scores):
    """Threshold with the best balanced accuracy (chosen on validation only)."""
    cands = np.unique(np.round(scores, 3))
    accs = [balanced_accuracy_score(labels, scores >= t) for t in cands]
    return float(cands[int(np.argmax(accs))])


def metrics(labels, scores, thr):
    pred = (scores >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    return dict(auc=float(roc_auc_score(labels, scores)) if len(set(labels)) > 1 else float("nan"),
                accuracy=float(accuracy_score(labels, pred)),
                balanced_accuracy=float(balanced_accuracy_score(labels, pred)),
                threshold=float(thr), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def evaluate_and_save(model, name, size, preprocess):
    """Scores val and test, picks the threshold on val, saves CSVs + metrics, returns the metrics dict."""
    results = {"model": name, "score_means": "probability of FAKE"}
    val_frames = score_frames(model, val_df, size, preprocess)
    test_frames = score_frames(model, test_df, size, preprocess)
    val_videos, test_videos = video_table(val_frames), video_table(test_frames)
    thr = best_threshold(val_videos.label, val_videos.score)
    for split, fr, vd in (("val", val_frames, val_videos), ("test", test_frames, test_videos)):
        fr.to_csv(f"{OUT_DIR}/{name}_{split}_frames.csv", index=False)
        vd.to_csv(f"{OUT_DIR}/{name}_{split}_videos.csv", index=False)
        results[f"{split}_frame"] = metrics(fr.label, fr.score, 0.5)
        results[f"{split}_video@0.5"] = metrics(vd.label, vd.score, 0.5)
        results[f"{split}_video@val_threshold"] = metrics(vd.label, vd.score, thr)
    json.dump(results, open(f"{OUT_DIR}/{name}_metrics.json", "w"), indent=1)
    print(f"\n===== {name}: results on people never seen in training =====")
    for k in ("val_video@0.5", "test_video@0.5", "test_video@val_threshold", "test_frame"):
        r = results[k]
        print(f"{k:24s} AUC {r['auc']:.3f} | acc {r['accuracy']:.3f} | balanced acc {r['balanced_accuracy']:.3f} "
              f"| thr {r['threshold']:.3f} | TN {r['tn']} FP {r['fp']} FN {r['fn']} TP {r['tp']}")
    return results


def plot_history(histories, title):
    import matplotlib.pyplot as plt
    keys = ("loss", "val_loss", "auc", "val_auc")
    h = {k: sum([list(x.history.get(k, [])) for x in histories], []) for k in keys}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(h["loss"], label="train"); ax[0].plot(h["val_loss"], label="val"); ax[0].set_title(f"{title} loss"); ax[0].legend()
    ax[1].plot(h["auc"], label="train"); ax[1].plot(h["val_auc"], label="val"); ax[1].set_title(f"{title} frame AUC"); ax[1].legend()
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/{title}_training.png", dpi=120); plt.show()


def callbacks(name):
    return [tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=3, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.3, patience=2, min_lr=1e-6),
            tf.keras.callbacks.ModelCheckpoint(f"{OUT_DIR}/{name}_best.keras", monitor="val_auc", mode="max",
                                               save_best_only=True)]


METRICS = [tf.keras.metrics.AUC(name="auc"), tf.keras.metrics.BinaryAccuracy(name="acc")]

# %%
MODEL_NAME = "capsnet"
IMG_SIZE = 128
BATCH = 32
WARMUP_140K_STEPS = 0 if os.environ.get("SMOKE") == "1" else 800
EPOCHS = 1 if os.environ.get("SMOKE") == "1" else 12

# %%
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


def build_capsnet():
    inp = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = tf.keras.layers.Conv2D(64, 3, activation="relu")(inp)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(128, 3, activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(256, 3, activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Reshape((-1, 256))(x)
    x = CapsuleLayer(4, 8)(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(inp, out, name="capsnet")


model = build_capsnet()
model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss="binary_crossentropy", metrics=METRICS)
model.summary()

# %%
train_ds = make_dataset(train_df.path, train_df.label, IMG_SIZE, preprocess_01, training=True, batch=BATCH)
val_ds = make_dataset(val_df.path, val_df.label, IMG_SIZE, preprocess_01, training=False, batch=64)
histories = []

if WARMUP_140K_STEPS:
    warm = k140_dataset(IMG_SIZE, preprocess_01, batch=BATCH)
    if warm is not None:
        print(f"Warm-up on 140K Real and Fake Faces: {WARMUP_140K_STEPS} steps")
        histories.append(model.fit(warm.take(WARMUP_140K_STEPS), epochs=1, verbose=1))

# %%
print("Training on Celeb-DF (identity-independent split)")
histories.append(model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS,
                           class_weight=class_weights(train_df), callbacks=callbacks(MODEL_NAME), verbose=1))
plot_history(histories, MODEL_NAME)

# %%
model.save(f"{OUT_DIR}/{MODEL_NAME}_v2.keras")
reloaded = tf.keras.models.load_model(f"{OUT_DIR}/{MODEL_NAME}_v2.keras")   # custom layer is registered, no custom_objects needed
results = evaluate_and_save(reloaded, MODEL_NAME, IMG_SIZE, preprocess_01)
print("\nSaved:", sorted(f for f in os.listdir(OUT_DIR) if f.startswith(MODEL_NAME)))
