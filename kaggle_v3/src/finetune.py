# %% [markdown]
# # Deepfake AV-04 – Fine-tune XceptionNet on LAV-DF face fakes (trial train split only)
#
# LAV-DF face fakes are Wav2Lip lip edits of a few words, not the face swaps the Phase 1 model learned
# on Celeb-DF. This notebook fine-tunes the v2 XceptionNet on single face frames of the **trial train
# split** only. Dev frames are used only for early stopping, and test videos are never touched.
# - **Fake frames:** frames inside a fake period of a face-fake video.
# - **Real frames:** the same number of frames, half from real and voice-only videos and half from
#   face-fake videos at least 0.2 s away from any fake period.
#
# It then recomputes the window face features for all 2,000 trial videos with the fine-tuned model,
# using the face boxes saved by AV-02, so the crops are identical.

# %%
import cv2
import tensorflow as tf
for g in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(g, True)
print("TensorFlow", tf.__version__, "| GPUs:", tf.config.list_physical_devices("GPU"))

trial = pd.read_csv(find_input("trial_videos.csv"))
trial["fake_periods"] = trial.fake_periods.apply(lambda s: json.loads(s) if isinstance(s, str) else s)
windows = pd.read_csv(find_input("windows.csv"))
boxes_all = np.load(find_input("face_boxes.npy")).astype(np.int32)
V2_PATH = find_input("xception_v2.keras")
EPOCHS = 1 if SMOKE else 4
BATCH = 32
MARGIN = 0.2

# %%
# ----------------------------------------------------------------------------- frame table
rng = np.random.default_rng(SEED)


def frame_table(split):
    fake, real_other, real_same = [], [], []
    for v in trial[trial.split == split].itertuples():
        tc = (np.arange(v.n_frames) + 0.5) / FPS
        if FACE_FAKE[v.cls]:
            inside = np.zeros(v.n_frames, bool); near = np.zeros(v.n_frames, bool)
            for a, b in v.fake_periods:
                inside |= (tc >= a) & (tc <= b)
                near |= (tc >= a - MARGIN) & (tc <= b + MARGIN)
            fake += [(v.file, j) for j in np.where(inside)[0]]
            real_same += [(v.file, j) for j in np.where(~near)[0]]
        else:
            real_other += [(v.file, j) for j in range(v.n_frames)]
    n = len(fake)
    pick = lambda xs, k: [xs[i] for i in rng.choice(len(xs), min(k, len(xs)), replace=False)]
    real = pick(real_other, n - n // 2) + pick(real_same, n // 2)
    return pd.DataFrame([(f, j, 1) for f, j in fake] + [(f, j, 0) for f, j in real], columns=["file", "frame", "label"])


tables = {s: frame_table(s) for s in ("train", "dev")}
for s, t in tables.items():
    print(f"{s}: {int(t.label.sum())} fake frames, {int((t.label == 0).sum())} real frames, {t.file.nunique()} videos")

# %%
# ----------------------------------------------------------------------------- write face crops (same crop as everywhere else)
start = dict(zip(trial.file, trial.frame_start))


def write_crops(split, table):
    paths = []
    for f, g in table.groupby("file"):
        frames, _ = load_frames(f"{LAVDF_DIR}/{f}")
        bx = boxes_all[start[f]:start[f] + len(frames)]
        for j, lab in zip(g.frame, g.label):
            j = min(j, len(frames) - 1)
            h, w = frames[j].shape[:2]; x1, y1, x2, y2 = bx[j]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            crop = cv2.resize(frames[j][y1:y2, x1:x2] if (x2 > x1 and y2 > y1) else frames[j], (STORED_SIZE, STORED_SIZE))
            p = f"{TMP_DIR}/ft/{split}/{f.replace('/', '_')[:-4]}_{j:04d}.jpg"
            os.makedirs(os.path.dirname(p), exist_ok=True)
            cv2.imwrite(p, crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            paths.append((p, lab))
    return pd.DataFrame(paths, columns=["path", "label"])


crops = {s: write_crops(s, t) for s, t in tables.items()}

# %%
# ----------------------------------------------------------------------------- training (same input pipeline as v2)
AUTOTUNE = tf.data.AUTOTUNE


def make_dataset(df, training, batch=BATCH):
    ds = tf.data.Dataset.from_tensor_slices((df.path.values, df.label.values.astype(np.float32)))
    if training:
        ds = ds.shuffle(len(df), seed=SEED, reshuffle_each_iteration=True)

    def load(p, y):
        img = tf.image.resize(tf.io.decode_jpeg(tf.io.read_file(p), channels=3), (MODEL_SIZE, MODEL_SIZE))
        if training:
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_brightness(img, 0.15 * 255)
            img = tf.image.random_contrast(img, 0.85, 1.15)
            c = int(MODEL_SIZE * 0.9)
            img = tf.image.resize(tf.image.random_crop(img, (c, c, 3)), (MODEL_SIZE, MODEL_SIZE))
            img = tf.clip_by_value(img, 0.0, 255.0)
        return img / 127.5 - 1.0, y

    return ds.map(load, num_parallel_calls=AUTOTUNE).batch(batch).prefetch(AUTOTUNE)


train_ds, dev_ds = make_dataset(crops["train"], True), make_dataset(crops["dev"], False, 64)
model = tf.keras.models.load_model(V2_PATH, compile=False)
gap_i = next(i for i, l in enumerate(model.layers) if isinstance(l, tf.keras.layers.GlobalAveragePooling2D))
METRICS = [tf.keras.metrics.AUC(name="auc"), tf.keras.metrics.BinaryAccuracy(name="acc")]


def dev_auc(m):
    p = m.predict(dev_ds, verbose=0).ravel()
    return safe_auc(crops["dev"].label.values, p)


auc_before = dev_auc(model)
print(f"v2 XceptionNet (Celeb-DF only) on LAV-DF dev face frames: AUC {auc_before:.3f}")

for i, l in enumerate(model.layers):
    l.trainable = i > gap_i
model.compile(optimizer=tf.keras.optimizers.Adam(3e-4), loss="binary_crossentropy", metrics=METRICS)
h1 = model.fit(train_ds, validation_data=dev_ds, epochs=1, verbose=2)

for l in model.layers:
    l.trainable = True
model.compile(optimizer=tf.keras.optimizers.Adam(3e-5), loss="binary_crossentropy", metrics=METRICS)
h2 = model.fit(train_ds, validation_data=dev_ds, epochs=EPOCHS, verbose=2,
               callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=1,
                                                           restore_best_weights=True)])
auc_after = dev_auc(model)
print(f"fine-tuned on LAV-DF trial train: dev face-frame AUC {auc_after:.3f} (before {auc_before:.3f})")
model.save(f"{OUT_DIR}/xception_lavdf_trial.keras")
json.dump({"dev_frame_auc_before": auc_before, "dev_frame_auc_after": auc_after,
           "train_frames": int(len(crops["train"])), "dev_frames": int(len(crops["dev"])),
           "history": {k: [float(x) for x in v] for k, v in {**h1.history, **{f"ft_{k}": v for k, v in h2.history.items()}}.items()}},
          open(f"{OUT_DIR}/finetune_metrics.json", "w"), indent=1)

# %%
# ----------------------------------------------------------------------------- window features with the fine-tuned model
xcep = xception_feature_model(f"{OUT_DIR}/xception_lavdf_trial.keras")
N = len(windows)
feats = np.zeros((N, 2048), np.float16); pfake = np.zeros(N, np.float32); video_pfake = np.zeros(len(trial), np.float32)
row0 = 0; t_start = time.time()
for i, v in enumerate(trial.itertuples()):
    frames, _ = load_frames(f"{LAVDF_DIR}/{v.file}")
    t0 = windows.t0.values[row0:row0 + len(window_starts(v.length))]
    bx = boxes_all[v.frame_start:v.frame_start + len(frames)]
    f, p = xception_frames(xcep, [crop_face(fr, b) for fr, b in zip(frames, bx)])
    for k, (a, b) in enumerate(window_frame_slices(t0, len(frames))):
        feats[row0 + k] = f[a:b].mean(0); pfake[row0 + k] = p[a:b].mean()
    video_pfake[i] = p.mean(); row0 += len(t0)
    if (i + 1) % 200 == 0 or i + 1 == len(trial):
        print(f"{i + 1}/{len(trial)} videos | {(time.time() - t_start) / (i + 1):.2f} s/video", flush=True)
assert row0 == N
np.save(f"{OUT_DIR}/face_ft_windows.npy", feats)
np.save(f"{OUT_DIR}/face_ft_window_pfake.npy", pfake)
np.save(f"{OUT_DIR}/face_ft_video_pfake.npy", video_pfake)

m = (windows.split.values == "dev") & (windows.y_face.values >= 0)
print(f"dev face-fake window AUC, fine-tuned Xception score alone: {safe_auc(windows.y_face.values[m], pfake[m]):.3f}")
print("Saved:", sorted(os.listdir(OUT_DIR)))
