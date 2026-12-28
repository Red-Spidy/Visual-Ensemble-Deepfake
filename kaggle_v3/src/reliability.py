# %% [markdown]
# # Deepfake AV-06 – Reliability: video and audio quality changed one at a time (LAV-DF trial test)
#
# The 400 trial test videos are degraded **one modality at a time**. The features of that modality
# are recomputed, and the models trained in AV-05 are applied unchanged, with thresholds from the
# clean dev set.
# - **Video:** H.264 at CRF 23 / 32 / 40, and half resolution (112x112).
# - **Audio:** AAC at 64 kb/s and 24 kb/s, and white noise at SNR 20 dB and 10 dB.
#
# The "clean" row recomputes nothing and must equal AV-05's test numbers (a consistency check).

# %%
setup_insightface()
import cv2
import tensorflow as tf
for g in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(g, True)
import torch
print("TensorFlow", tf.__version__, "| torch", torch.__version__, "| CUDA:", torch.cuda.is_available())

trial = pd.read_csv(find_input("trial_videos.csv"))
trial["fake_periods"] = trial.fake_periods.apply(lambda s: json.loads(s) if isinstance(s, str) else s)
win = pd.read_csv(find_input("windows.csv"))
cfg = json.load(open(find_input("av_config.json")))
LAYER = cfg["wav2vec2_layer"]
X_face = np.load(find_input("face_ft_windows.npy")).astype(np.float32)
X_voice = np.asarray(np.load(find_input("voice_windows.npy"), mmap_mode="r")[:, LAYER], np.float32)
m_fus = tf.keras.models.load_model(find_input("av_fusion_trial.keras"), compile=False)
m_face = tf.keras.models.load_model(find_input("face_only_trial.keras"), compile=False)
m_voice = tf.keras.models.load_model(find_input("voice_only_trial.keras"), compile=False)
xcep = xception_feature_model(find_input("xception_lavdf_trial.keras"))
split = win.split.values
vid_rows = {f: np.where(win.file.values == f)[0] for f in trial.file}
TEST = trial[trial.split == "test"].reset_index(drop=True)
print("test videos:", len(TEST), "| Wav2Vec2 layer:", LAYER)

# %%
# ----------------------------------------------------------------------------- systems and metrics
def predict(Xf, Xv):
    pf, pv = [np.asarray(q).ravel() for q in m_fus.predict(np.concatenate([Xf, Xv], 1), batch_size=4096, verbose=0)]
    return {"feature_fusion_ours": (pf, pv),
            "late_fusion": (m_face.predict(Xf, batch_size=4096, verbose=0).ravel(), m_voice.predict(Xv, batch_size=4096, verbose=0).ravel()),
            "face_only_mlp": (m_face.predict(Xf, batch_size=4096, verbose=0).ravel(), None),
            "voice_only_mlp": (None, m_voice.predict(Xv, batch_size=4096, verbose=0).ravel())}


def video_scores(p, files):
    return None if p is None else pd.Series({f: smooth(p[vid_rows[f]], cfg["smoothing_windows"]).max() for f in files})


t = trial.set_index("file")
dev_files, test_files = t.index[t.split == "dev"], t.index[t.split == "test"]
clean = predict(X_face, X_voice)
THR = {}
for name, (pf, pv) in clean.items():               # video thresholds from the clean dev set
    THR[name] = {h: best_threshold(t.cls[dev_files].map(M).values, video_scores(p, dev_files).values)
                 for h, p, M in (("face", pf, FACE_FAKE), ("voice", pv, VOICE_FAKE)) if p is not None}


def metrics(preds):
    out = {}
    for name, (pf, pv) in preds.items():
        vf, vv = video_scores(pf, test_files), video_scores(pv, test_files)
        r = {}
        if vf is not None:
            r["video_auc_face"] = safe_auc(t.cls[test_files].map(FACE_FAKE).values, vf.values)
        if vv is not None:
            r["video_auc_voice"] = safe_auc(t.cls[test_files].map(VOICE_FAKE).values, vv.values)
        anys = pd.concat([s for s in (vf, vv) if s is not None], axis=1).max(axis=1)
        r["video_auc_any"] = safe_auc((t.cls[test_files] != "real").astype(int).values, anys.values)
        a = (vf >= THR[name]["face"]).astype(int) if vf is not None else pd.Series(0, test_files)
        b = (vv >= THR[name]["voice"]).astype(int) if vv is not None else pd.Series(0, test_files)
        r["four_class_accuracy"] = float(np.mean([video_class(x, y) for x, y in zip(a, b)] == t.cls[test_files].values))
        sm_any = {f: np.max(np.stack([smooth(p[vid_rows[f]], cfg["smoothing_windows"]) for p in (pf, pv) if p is not None]), 0)
                  for f in test_files}
        props = [(f, s, e, sc) for f in test_files for s, e, sc in proposals(win.t0.values[vid_rows[f]], sm_any[f])]
        gts = {f: (t.fake_periods[f] if t.cls[f] != "real" else []) for f in test_files}
        r["AP@0.5"], r["AR@20"] = average_precision(props, gts, 0.5), average_recall(props, gts, 20)
        out[name] = r
    return out

# %%
# ----------------------------------------------------------------------------- degradations
def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *args], check=True)


VIDEO_CONDITIONS = {"video_h264_crf23": ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"],
                    "video_h264_crf32": ["-c:v", "libx264", "-preset", "veryfast", "-crf", "32"],
                    "video_h264_crf40": ["-c:v", "libx264", "-preset", "veryfast", "-crf", "40"],
                    "video_half_resolution": ["-vf", "scale=112:112", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23"]}
AUDIO_CONDITIONS = {"audio_aac_64k": "64k", "audio_aac_24k": "24k", "audio_noise_snr20": 20, "audio_noise_snr10": 10}
tmp = f"{TMP_DIR}/degraded"; os.makedirs(tmp, exist_ok=True)
noise_rng = np.random.default_rng(SEED)
table = {"clean": metrics({k: (pf, pv) for k, (pf, pv) in clean.items()})}

for cond, args in VIDEO_CONDITIONS.items():
    Xf = X_face.copy(); t_start = time.time()
    for v in TEST.itertuples():
        out = f"{tmp}/{cond}.mp4"
        ffmpeg("-i", f"{LAVDF_DIR}/{v.file}", "-an", *args, out)
        frames, fps = load_frames(out)
        _, f, _ = face_frame_features(xcep, frames)
        r = vid_rows[v.file]
        Xf[r] = window_means(f, win.t0.values[r], fps)
    table[cond] = metrics(predict(Xf, X_voice))
    print(f"{cond}: done in {(time.time() - t_start) / 60:.1f} min ->", {k: round(x['video_auc_any'], 3) for k, x in table[cond].items()}, flush=True)

for cond, arg in AUDIO_CONDITIONS.items():
    Xv = X_voice.copy(); t_start = time.time()
    for v in TEST.itertuples():
        if isinstance(arg, str):                      # AAC re-encode at a low bit rate
            out = f"{tmp}/{cond}.m4a"
            ffmpeg("-i", f"{LAVDF_DIR}/{v.file}", "-vn", "-ac", "1", "-ar", str(SR), "-c:a", "aac", "-b:a", arg, out)
            audio = load_audio(out)
        else:                                         # white noise at the given SNR
            audio = load_audio(f"{LAVDF_DIR}/{v.file}")
            p_sig = np.mean(audio ** 2) + 1e-12
            audio = (audio + noise_rng.normal(0, np.sqrt(p_sig / 10 ** (arg / 10)), len(audio))).astype(np.float32)
        r = vid_rows[v.file]
        Xv[r] = voice_window_means(wav2vec2_hidden(audio), win.t0.values[r])[:, LAYER]
    table[cond] = metrics(predict(X_face, Xv))
    print(f"{cond}: done in {(time.time() - t_start) / 60:.1f} min ->", {k: round(x['video_auc_any'], 3) for k, x in table[cond].items()}, flush=True)

# %%
rows = [dict(condition=c, system=s, **r) for c, d in table.items() for s, r in d.items()]
df = pd.DataFrame(rows)
df.to_csv(f"{OUT_DIR}/reliability_results.csv", index=False)
json.dump(table, open(f"{OUT_DIR}/reliability_results.json", "w"), indent=1, default=float)
pd.set_option("display.width", 200)
print(df[df.system == "feature_fusion_ours"].drop(columns="system").round(3).to_string(index=False))
print("\nAll systems, video AUC (any fake):")
print(df.pivot(index="condition", columns="system", values="video_auc_any").round(3).to_string())
