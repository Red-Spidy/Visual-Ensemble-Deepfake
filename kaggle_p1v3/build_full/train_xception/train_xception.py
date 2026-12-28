# %% [markdown]
# # Deepfake v3-02 – XceptionNet: multi-dataset fine-tune (Celeb-DF + DFDC)
#
# Continues training the v2 model (Celeb-DF only, identity split) on **Celeb-DF + DFDC**.
# - **Celeb-DF:** the same person split as v2 (same code and seed; checked against v2's `split_identity.json`).
# - **DFDC:** face frames from notebook v3-01. Train = parts 4, 6, 7; validation = part 8; people who
#   appear in the test part 5 were removed. Part 5 is tested separately with the web-app pipeline.
# - **Labels:** real = 0, fake = 1; every score is P(fake). Videos are scored by their mean frame score.
#
# Reported before (v2) and after (v3), on people never used in training:
# Celeb-DF test, Celeb-DF val and DFDC part 8 (val), at 0.5 and at the threshold chosen on validation.

# %%
import os, re, glob, json, random, tarfile, time
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score, confusion_matrix

MODEL_NAME = "xception"   # build.py writes the model name here
SMOKE = False             # build.py --smoke: a few hundred frames, 1 epoch
SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.keras.utils.set_random_seed(SEED)
for g in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(g, True)
CFG = {"xception": dict(size=224, pre="m11", lr=3e-5, epochs=6),
       "capsnet": dict(size=128, pre="01", lr=1e-4, epochs=8),
       "mesonet": dict(size=224, pre="01", lr=2e-4, epochs=10)}[MODEL_NAME]
IMG_SIZE, BATCH = CFG["size"], 32
def preprocess(x):   # Xception [-1, 1]; MesoNet and CapsNet [0, 1] (as in v2 and ml_pipeline.py)
    return x / 127.5 - 1.0 if CFG["pre"] == "m11" else x / 255.0


OUT_DIR, TMP = "/kaggle/working", "/kaggle/temp"
print("TensorFlow", tf.__version__, "| GPUs:", tf.config.list_physical_devices("GPU"), "| model:", MODEL_NAME, "| smoke:", SMOKE)


def find_input(name):
    hits = [os.path.join(d, name) for d, _, fs in os.walk("/kaggle/input") if name in fs]
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


# CapsNet's custom layer, registered exactly as in v2 and ml_pipeline.py so its .keras file loads
@tf.keras.utils.register_keras_serializable(package="deepfake")
def squash(vectors, axis=-1):
    s2 = tf.reduce_sum(tf.square(vectors), axis, keepdims=True)
    return (s2 / (1 + s2)) * vectors / tf.sqrt(s2 + 1e-7)


@tf.keras.utils.register_keras_serializable(package="deepfake")
class CapsuleLayer(tf.keras.layers.Layer):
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

# %%
# ----------------------------------------------------------------------------- Celeb-DF: same person split as v2
CELEB_DIR = next(d for d in ("/kaggle/input/datasets/redspidy/celeb-df-balanced", "/kaggle/input/celeb-df-balanced") if os.path.isdir(d))
SPLIT_FRACTIONS = (0.65, 0.15, 0.20)
MAX_TRAIN_FRAMES_PER_VIDEO = {0: 60, 1: 32}


def parse_video(video):
    m = re.fullmatch(r"(id\d+)_(id\d+)_\d+", video)
    if m:
        return m.group(1), m.group(2)
    m = re.fullmatch(r"(id\d+)_\d+", video)
    if m:
        return m.group(1), m.group(1)
    if re.fullmatch(r"\d+", video):
        return "yt" + video, "yt" + video
    raise ValueError(video)


rows = []
for split in ("train", "val", "test"):
    for cls, lab in (("real", 0), ("fake", 1)):
        for p in sorted(glob.glob(f"{CELEB_DIR}/{split}/{cls}/*.jpg")):
            video = re.sub(r"_frame_\d+\.jpg$", "", os.path.basename(p))
            person, _ = parse_video(video)
            rows.append(dict(path=p, label=lab, video=video, person=person))
celeb = pd.DataFrame(rows)
assign, rng = {}, random.Random(SEED)
for group in (sorted(p for p in set(celeb.person) if p.startswith("id")), sorted(p for p in set(celeb.person) if p.startswith("yt"))):
    rng.shuffle(group)
    n_tr, n_va = round(SPLIT_FRACTIONS[0] * len(group)), round(SPLIT_FRACTIONS[1] * len(group))
    assign.update({p: "train" for p in group[:n_tr]}); assign.update({p: "val" for p in group[n_tr:n_tr + n_va]})
    assign.update({p: "test" for p in group[n_tr + n_va:]})
celeb["split"] = celeb.person.map(assign)
try:   # must be exactly v2's split, otherwise the before/after comparison is meaningless
    v2_split = json.load(open(find_input("split_identity.json")))
    for s in ("train", "val", "test"):
        assert sorted(celeb[celeb.split == s].video.unique()) == sorted(v2_split["videos"][s]), s
    print("Celeb-DF split identical to v2: yes")
except FileNotFoundError:
    print("v2 split_identity.json not attached; split rebuilt with the same code and seed")
celeb["domain"] = "celebdf"

# %%
# ----------------------------------------------------------------------------- DFDC frames from v3-01
dfdc_dir = f"{TMP}/dfdc"
for s in ("train", "val"):
    with tarfile.open(find_input(f"dfdc_faces_{s}.tar")) as t:
        t.extractall(dfdc_dir, filter="data")
dfdc = pd.read_csv(find_input("dfdc_faces_index.csv"))
dfdc["path"] = dfdc_dir + "/" + dfdc.file
dfdc["domain"] = "dfdc"
print(json.load(open(find_input("identity_check.json")))["groups_dropped_at"])

c_tr = celeb[celeb.split == "train"]
c_tr = pd.concat([c_tr[c_tr.label == lab].sample(frac=1, random_state=SEED).groupby("video").head(n)
                  for lab, n in MAX_TRAIN_FRAMES_PER_VIDEO.items()])
cols = ["path", "label", "video", "domain"]
train_df = pd.concat([c_tr[cols], dfdc[dfdc.split == "train"][cols]]).sample(frac=1, random_state=SEED).reset_index(drop=True)
val_df = pd.concat([celeb[celeb.split == "val"][cols], dfdc[dfdc.split == "val"][cols]]).reset_index(drop=True)
test_df = celeb[celeb.split == "test"][cols].reset_index(drop=True)
if SMOKE:
    train_df = train_df.groupby(["domain", "label"]).head(150).reset_index(drop=True)
    val_df = val_df.groupby("video").head(2).groupby(["domain", "label"]).head(60).reset_index(drop=True)
    test_df = test_df.groupby("video").head(2).groupby("label").head(40).reset_index(drop=True)
for n, d in (("train", train_df), ("val", val_df), ("celeb test", test_df)):
    print(n, d.groupby(["domain", "label"]).agg(videos=("video", "nunique"), frames=("path", "size")).to_dict("index"))

# %%
# ----------------------------------------------------------------------------- tf.data (same as v2)
AUTOTUNE = tf.data.AUTOTUNE


def make_dataset(df, training, batch=BATCH):
    ds = tf.data.Dataset.from_tensor_slices((df.path.values, df.label.values.astype(np.float32)))
    if training:
        ds = ds.shuffle(len(df), seed=SEED, reshuffle_each_iteration=True)

    def load(p, y):
        img = tf.image.resize(tf.io.decode_jpeg(tf.io.read_file(p), channels=3), (IMG_SIZE, IMG_SIZE))
        if training:
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_brightness(img, 0.15 * 255)
            img = tf.image.random_contrast(img, 0.85, 1.15)
            c = int(IMG_SIZE * 0.9)
            img = tf.image.resize(tf.image.random_crop(img, (c, c, 3)), (IMG_SIZE, IMG_SIZE))
            img = tf.clip_by_value(img, 0.0, 255.0)
        return preprocess(img), y

    return ds.map(load, num_parallel_calls=AUTOTUNE).batch(batch).prefetch(AUTOTUNE)


def video_scores(model, df):
    out = df[["video", "label", "domain"]].copy()
    out["score"] = model.predict(make_dataset(df, False, 128), verbose=0).ravel()
    return out.groupby("video").agg(label=("label", "first"), domain=("domain", "first"), score=("score", "mean")).reset_index()


def best_threshold(y, s):
    c = np.unique(np.round(s, 3))
    return float(c[int(np.argmax([balanced_accuracy_score(y, s >= t) for t in c]))])


def metrics(y, s, thr):
    p = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return dict(auc=float(roc_auc_score(y, s)) if len(set(y)) > 1 else float("nan"), accuracy=float(accuracy_score(y, p)),
                balanced_accuracy=float(balanced_accuracy_score(y, p)), threshold=float(thr),
                fakes_caught=f"{tp}/{tp + fn}", reals_passed=f"{tn}/{tn + fp}")


def report(model, tag):
    v, t = video_scores(model, val_df), video_scores(model, test_df)
    thr = best_threshold(v.label.values, v.score.values)          # chosen on validation videos only
    sets = {"celebdf_test": t, "celebdf_val": v[v.domain == "celebdf"], "dfdc_part8_val": v[v.domain == "dfdc"]}
    r = {name: {"@0.5": metrics(d.label.values, d.score.values, 0.5), "@val_thr": metrics(d.label.values, d.score.values, thr)}
         for name, d in sets.items()}
    print(f"\n===== {tag} (video level; val threshold {thr:.3f}) =====")
    for name, x in r.items():
        a, b = x["@0.5"], x["@val_thr"]
        print(f"{name:16s} AUC {a['auc']:.3f} | @0.5 acc {a['accuracy']:.3f} fakes {a['fakes_caught']:>8s} reals {a['reals_passed']:>8s}"
              f" | @val_thr acc {b['accuracy']:.3f} fakes {b['fakes_caught']:>8s} reals {b['reals_passed']:>8s}", flush=True)
    return r, v, t

# %%
# ----------------------------------------------------------------------------- before: v2
model = tf.keras.models.load_model(find_input(f"{MODEL_NAME}_v2.keras"), compile=False)
before, _, _ = report(model, f"{MODEL_NAME} v2 (before, Celeb-DF only)")

# %%
# ----------------------------------------------------------------------------- multi-dataset fine-tune
n = train_df.label.value_counts()
cw = {0: len(train_df) / (2 * n[0]), 1: len(train_df) / (2 * n[1])}
model.compile(optimizer=tf.keras.optimizers.Adam(CFG["lr"]), loss="binary_crossentropy",
              metrics=[tf.keras.metrics.AUC(name="auc"), tf.keras.metrics.BinaryAccuracy(name="acc")])
cbs = [tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=2, restore_best_weights=True),
       tf.keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.3, patience=1, min_lr=1e-6)]
t0 = time.time()
hist = model.fit(make_dataset(train_df, True), validation_data=make_dataset(val_df, False, 128),
                 epochs=1 if SMOKE else CFG["epochs"], class_weight=cw, callbacks=cbs, verbose=2)
print(f"training: {(time.time() - t0) / 60:.1f} min")
model.save(f"{OUT_DIR}/{MODEL_NAME}_v3.keras")

# %%
# ----------------------------------------------------------------------------- after: v3
model = tf.keras.models.load_model(f"{OUT_DIR}/{MODEL_NAME}_v3.keras", compile=False)   # what the app will load
after, v, t = report(model, f"{MODEL_NAME} v3 (after, Celeb-DF + DFDC)")
v.to_csv(f"{OUT_DIR}/{MODEL_NAME}_v3_val_videos.csv", index=False)
t.to_csv(f"{OUT_DIR}/{MODEL_NAME}_v3_celebdf_test_videos.csv", index=False)
json.dump({"model": MODEL_NAME, "before_v2": before, "after_v3": after, "config": CFG,
           "train_frames": {f"{d}_{l}": int(k) for (d, l), k in train_df.groupby(["domain", "label"]).size().items()},
           "history": {k: [float(x) for x in vals] for k, vals in hist.history.items()}},
          open(f"{OUT_DIR}/{MODEL_NAME}_v3_metrics.json", "w"), indent=1)
print("Saved:", sorted(f for f in os.listdir(OUT_DIR) if f.startswith(MODEL_NAME)))
