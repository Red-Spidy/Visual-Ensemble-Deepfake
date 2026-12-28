# %% [markdown]
# # Deepfake AV-02 – Face features for the LAV-DF trial (v2 XceptionNet)
#
# For every 0.32 s window of the 2,000 trial videos this notebook stores:
# - the **2,048 face features** of the Phase 1 v2 XceptionNet (GlobalAveragePooling output),
#   averaged over the window's 8 frames;
# - the window's mean **P(fake)** from the same model (the Phase 1 baseline, no LAV-DF training);
# - the face box of every frame (so later notebooks crop the same faces without detecting again);
# - one ArcFace embedding per video (to check that test people never appear in training).
#
# Inputs: LAV-DF, plus the output of `deepfake-v2-xceptionnet-identity-split` (`xception_v2.keras`).

# %%
setup_insightface()
import cv2
import tensorflow as tf
for g in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(g, True)
print("TensorFlow", tf.__version__, "| GPUs:", tf.config.list_physical_devices("GPU"))

# %%
# ----------------------------------------------------------------------------- trial set + format check
meta = load_metadata()
trial = select_trial(meta)
windows = build_windows(trial)
print(trial.groupby(["split", "cls"]).size().unstack(), "\n")
print("windows:", len(windows), "| per video:", round(len(windows) / len(trial), 1))
print(windows.groupby("split")[["y_face", "y_voice"]].agg(lambda s: f"{(s == 1).sum()} fake / {(s == 0).sum()} real / {(s == -1).sum()} ignored"))

for f in trial.file[:3]:
    fr, fps = load_frames(f"{LAVDF_DIR}/{f}"); au = load_audio(f"{LAVDF_DIR}/{f}")
    m = trial[trial.file == f].iloc[0]
    print(f"{f}: {len(fr)} frames {fr[0].shape} at {fps} fps (meta {m.video_frames}) | audio {len(au)} samples "
          f"(meta {m.audio_frames}) | windows use {m.length:.2f} s of {m.duration:.2f} s")

trial.to_csv(f"{OUT_DIR}/trial_videos.csv", index=False)
windows.to_csv(f"{OUT_DIR}/windows.csv", index=False)

# %%
# ----------------------------------------------------------------------------- features
xcep = xception_feature_model(find_input("xception_v2.keras"))
N = len(windows)
feats = np.zeros((N, 2048), np.float16)
pfake = np.zeros(N, np.float32)
video_pfake = np.zeros(len(trial), np.float32)
all_boxes, frame_start, n_frames, no_face = [], [], [], []
arc = np.zeros((len(trial), 512), np.float32); arc_ok = np.zeros(len(trial), bool)
row0 = 0; t_start = time.time()

for i, v in enumerate(trial.itertuples()):
    frames, _ = load_frames(f"{LAVDF_DIR}/{v.file}")
    t0 = windows.t0.values[row0:row0 + len(window_starts(v.length))]
    nw = len(t0)
    boxes = face_boxes(frames)
    if boxes is None:                      # no face anywhere: whole frame (counted and reported)
        no_face.append(v.file)
        h, w = frames[0].shape[:2]
        boxes = np.tile(np.array([0, 0, w, h], np.int32), (len(frames), 1))
    faces = [crop_face(fr, b) for fr, b in zip(frames, boxes)]
    f, p = xception_frames(xcep, faces)
    for k, (a, b) in enumerate(window_frame_slices(t0, len(frames))):
        feats[row0 + k] = f[a:b].mean(0); pfake[row0 + k] = p[a:b].mean()
    video_pfake[i] = p.mean()
    e = arcface_embedding(frames[len(frames) // 2])
    if e is not None:
        arc[i], arc_ok[i] = e, True
    frame_start.append(sum(n_frames)); n_frames.append(len(frames)); all_boxes.append(boxes.astype(np.int16))
    row0 += nw
    if (i + 1) % 100 == 0 or i + 1 == len(trial):
        el = time.time() - t_start
        print(f"{i + 1}/{len(trial)} videos | {el / (i + 1):.2f} s/video | ~{el / (i + 1) * (len(trial) - i - 1) / 60:.0f} min left | RAM {rss_gb():.1f} GB", flush=True)
assert row0 == N, (row0, N)

trial["frame_start"], trial["n_frames"] = frame_start, n_frames
trial["video_pfake_v2"], trial["arcface_ok"] = video_pfake, arc_ok
trial.to_csv(f"{OUT_DIR}/trial_videos.csv", index=False)
np.save(f"{OUT_DIR}/face_v2_windows.npy", feats)
np.save(f"{OUT_DIR}/face_v2_window_pfake.npy", pfake)
np.save(f"{OUT_DIR}/face_boxes.npy", np.concatenate(all_boxes))
np.save(f"{OUT_DIR}/arcface.npy", arc)
print(f"\nVideos without any detected face: {len(no_face)} {no_face[:10]}")
print(f"ArcFace embeddings: {arc_ok.sum()} / {len(trial)}")

# %%
# ----------------------------------------------------------------------------- first look (dev only)
d = windows.split.values == "dev"
m = d & (windows.y_face.values >= 0)
print(f"Phase 1 v2 Xception on LAV-DF dev windows, face-fake AUC: {safe_auc(windows.y_face.values[m], pfake[m]):.3f}")
dv = trial.split.values == "dev"
print(f"Phase 1 v2 Xception on LAV-DF dev videos, face-fake AUC (mean frame score): "
      f"{safe_auc(trial.cls[dv].map(FACE_FAKE), video_pfake[dv]):.3f}")
print("Saved:", sorted(os.listdir(OUT_DIR)))
